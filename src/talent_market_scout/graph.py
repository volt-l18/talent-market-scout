"""Explicit LangGraph StateGraph for the Talent Market Scout Agent.

Graph shape:
    intake -> assess_clarity
        |-- (ambiguous) --> clarify [interrupt() / Command(resume=...)] --> plan_search
        |-- (clear)     --------------------------------------------------> plan_search
    plan_search -> fetch_postings
        |-- (too few & retries < max) --> broaden_search --> fetch_postings
        |-- (enough OR retries used)  --> analyse_batches --> write_brief --> END
"""

from __future__ import annotations

import json
from typing import Any, Callable, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from talent_market_scout.analytics import (
    aggregate_skills,
    compute_compensation,
    compute_demand,
    confidence_for_count,
    deduplicate_postings,
)
from talent_market_scout.config import Settings
from talent_market_scout.models import (
    BatchExtraction,
    ClarificationAssessment,
    HiringRequest,
    JobPosting,
    MarketBrief,
    MarketBriefDraft,
    RunNotes,
    SearchPlan,
)
from talent_market_scout.prompts import (
    BATCH_EXTRACT_SYSTEM,
    BRIEF_SYSTEM,
    CLARIFY_SYSTEM,
    PLAN_SYSTEM,
)
from talent_market_scout.render import render_brief_markdown
from talent_market_scout.state import GraphState
from talent_market_scout.tools import COUNTRY_TO_CURRENCY, make_adzuna_search_tool


def _append_trace(state: GraphState, node: str, detail: dict[str, Any]) -> list[dict[str, Any]]:
    trace = list(state.get("trace") or [])
    trace.append({"node": node, **detail})
    return trace


def build_graph(
    llm: BaseChatModel,
    settings: Settings,
    search_tool: Callable[..., dict[str, Any]] | None = None,
    checkpointer: MemorySaver | None = None,
):
    """Compile the Talent Market Scout StateGraph.

    Accepts optional injected `llm`, `search_tool`, and `checkpointer` so the
    entire graph (including interrupt/resume and retry caps) is deterministically
    testable without burning live API credits.
    """
    job_tool = search_tool or make_adzuna_search_tool(
        app_id=settings.adzuna_app_id or "",
        app_key=settings.adzuna_app_key or "",
        timeout_seconds=settings.request_timeout_seconds,
    )
    tool_bound_llm = llm.bind_tools([job_tool])

    # ---- Step 1: Intake ----
    def intake_node(state: GraphState) -> dict[str, Any]:
        req = state.get("hiring_request")
        raw = state.get("raw_query", "").strip()
        if req is None:
            parts = [p.strip() for p in raw.split(",", maxsplit=1)]
            role = parts[0] if parts and parts[0] else raw or "Unknown Role"
            location = parts[1] if len(parts) > 1 and parts[1] else "Unknown"
            req = HiringRequest(role=role, location=location, raw_query=raw)
        return {
            "hiring_request": req,
            "search_retries": state.get("search_retries", 0),
            "postings": state.get("postings", []),
            "api_warnings": state.get("api_warnings", []),
            "trace": _append_trace(state, "intake", {"role": req.role, "location": req.location}),
        }

    # ---- Step 2a: Assess clarity ----
    def assess_clarity_node(state: GraphState) -> dict[str, Any]:
        req = state["hiring_request"]
        checker = llm.with_structured_output(ClarificationAssessment)
        result: ClarificationAssessment = checker.invoke(
            [
                SystemMessage(content=CLARIFY_SYSTEM),
                HumanMessage(content=f"Hiring request:\n{req.model_dump_json(indent=2)}"),
            ]
        )
        questions = result.questions[:3] if not result.is_clear else []
        is_clear = result.is_clear or len(questions) == 0
        return {
            "is_clear": is_clear,
            "clarification_reasoning": result.reasoning,
            "clarifying_questions": questions,
            "clarification_skipped": is_clear,
            "trace": _append_trace(
                state,
                "assess_clarity",
                {"is_clear": is_clear, "question_count": len(questions)},
            ),
        }

    def route_after_clarity(state: GraphState) -> Literal["clarify", "plan_search"]:
        return "plan_search" if state.get("is_clear", True) else "clarify"

    # ---- Step 2b: Human-in-the-loop pause via interrupt() ----
    def clarify_node(state: GraphState) -> dict[str, Any]:
        questions = state.get("clarifying_questions") or []
        resume_payload = interrupt(
            {
                "type": "clarification_needed",
                "reasoning": state.get("clarification_reasoning", ""),
                "questions": questions,
            }
        )
        # Accept either a list of strings, a dict, or a single free-text string.
        if isinstance(resume_payload, list):
            answers = [str(a).strip() for a in resume_payload]
        elif isinstance(resume_payload, dict) and "answers" in resume_payload:
            answers = [str(a).strip() for a in resume_payload["answers"]]
        else:
            answers = [str(resume_payload).strip()]

        return {
            "clarification_answers": answers,
            "clarification_skipped": False,
            "trace": _append_trace(state, "clarify", {"answers_received": len(answers)}),
        }

    # ---- Step 3a: Plan the search ----
    def plan_search_node(state: GraphState) -> dict[str, Any]:
        req = state["hiring_request"]
        qa_pairs = ""
        if state.get("clarifying_questions"):
            qs = state["clarifying_questions"]
            ans = state.get("clarification_answers") or []
            qa_pairs = "\n".join(
                f"Q: {q}\nA: {ans[i] if i < len(ans) else '(unanswered)'}"
                for i, q in enumerate(qs)
            )
        planner = llm.with_structured_output(SearchPlan)
        plan: SearchPlan = planner.invoke(
            [
                SystemMessage(content=PLAN_SYSTEM),
                HumanMessage(
                    content=(
                        f"Request: {req.model_dump_json(indent=2)}\n"
                        f"Clarifications:\n{qa_pairs or 'None (request was clear).'}\n"
                        f"Default country code if unspecified: {settings.adzuna_default_country}"
                    )
                ),
            ]
        )
        return {
            "search_plan": plan,
            "trace": _append_trace(state, "plan_search", plan.model_dump()),
        }

    # ---- Step 3b: Fetch postings via tool-bound LLM + dedupe ----
    def fetch_postings_node(state: GraphState) -> dict[str, Any]:
        plan = state["search_plan"]
        existing = list(state.get("postings") or [])
        warnings = list(state.get("api_warnings") or [])
        new_postings: list[JobPosting] = []

        # Let the model decide tool call arguments against our bound @tool.
        ai_msg = tool_bound_llm.invoke(
            [
                SystemMessage(
                    content=(
                        "Call `search_jobs_adzuna` to fetch job postings for the given search plan. "
                        "Use the title variants and location carefully."
                    )
                ),
                HumanMessage(content=plan.model_dump_json(indent=2)),
            ]
        )

        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if tool_calls:
            for call in tool_calls:
                args = dict(call.get("args") or {})
                try:
                    out = job_tool.invoke(args)
                    if isinstance(out, dict):
                        if out.get("warning"):
                            warnings.append(str(out["warning"]))
                        for item in out.get("postings") or []:
                            new_postings.append(JobPosting.model_validate(item))
                except Exception as exc:  # pragma: no cover - defensive runtime guard
                    warnings.append(f"Tool execution failed: {exc}")
        else:
            # Fallback if the model replied with text instead of emitting tool_calls.
            for variant in plan.title_variants[:2]:
                out = job_tool.invoke(
                    {
                        "query": variant,
                        "location": plan.location,
                        "country_code": plan.country_code,
                        "max_days_old": plan.max_days_old,
                        "results_per_page": min(plan.target_postings, 50),
                    }
                )
                if isinstance(out, dict):
                    if out.get("warning"):
                        warnings.append(str(out["warning"]))
                    for item in out.get("postings") or []:
                        new_postings.append(JobPosting.model_validate(item))

        merged = deduplicate_postings(existing + new_postings)
        return {
            "postings": merged,
            "api_warnings": warnings,
            "trace": _append_trace(
                state,
                "fetch_postings",
                {"fetched": len(new_postings), "unique_total": len(merged), "warnings": len(warnings)},
            ),
        }

    # ---- Step 3c: Conditional edge — enough postings or broaden? ----
    def route_after_fetch(state: GraphState) -> Literal["broaden_search", "analyse_batches"]:
        count = len(state.get("postings") or [])
        retries = state.get("search_retries", 0)
        if count < settings.min_postings_threshold and retries < settings.max_search_retries:
            return "broaden_search"
        return "analyse_batches"

    def broaden_search_node(state: GraphState) -> dict[str, Any]:
        plan = state["search_plan"]
        retry_num = state.get("search_retries", 0) + 1
        notes = list(plan.broadening_notes)
        if retry_num == 1:
            new_days = min(plan.max_days_old * 2, 90)
            updated = plan.model_copy(
                update={
                    "max_days_old": new_days,
                    "broadening_notes": notes + [f"Retry 1: expanded date window to {new_days} days."],
                }
            )
        else:
            # Second retry: drop city specificity to search country-wide and keep first words of role.
            short_title = " ".join(plan.title_variants[0].split()[:2])
            updated = plan.model_copy(
                update={
                    "title_variants": [short_title] + plan.title_variants[:2],
                    "location": "",
                    "max_days_old": 90,
                    "broadening_notes": notes + [f"Retry 2: broadened to '{short_title}' across country ({plan.country_code})."],
                }
            )
        return {
            "search_plan": updated,
            "search_retries": retry_num,
            "broaden_exhausted": retry_num >= settings.max_search_retries,
            "trace": _append_trace(
                state,
                "broaden_search",
                {"retry": retry_num, "location": updated.location, "max_days_old": updated.max_days_old},
            ),
        }

    # ---- Step 4: Batched analysis (safe for >200 postings) ----
    def analyse_batches_node(state: GraphState) -> dict[str, Any]:
        postings = state.get("postings") or []
        req = state["hiring_request"]
        plan = state["search_plan"]
        target_currency = (
            req.currency
            or COUNTRY_TO_CURRENCY.get(plan.country_code.lower(), "USD")
        ).upper()

        demand_stats = compute_demand(postings)
        comp_stats = compute_compensation(postings, target_currency=target_currency)

        batch_size = settings.analysis_batch_size
        extractor = llm.with_structured_output(BatchExtraction)
        batch_results: list[BatchExtraction] = []
        all_skills_per_posting: list[list[str]] = []

        for start in range(0, len(postings), batch_size):
            chunk = postings[start : start + batch_size]
            compact_payload = [
                {
                    "idx": i,
                    "title": p.title,
                    "description": p.description[:600],
                }
                for i, p in enumerate(chunk)
            ]
            batch_out: BatchExtraction = extractor.invoke(
                [
                    SystemMessage(content=BATCH_EXTRACT_SYSTEM),
                    HumanMessage(
                        content=(
                            f"Extract skills for these {len(chunk)} postings:\n"
                            f"{json.dumps(compact_payload, ensure_ascii=False)}"
                        )
                    ),
                ]
            )
            batch_results.append(batch_out)
            # Pad or trim defensively so counts always align with chunk size.
            aligned = list(batch_out.skills_per_posting[: len(chunk)])
            while len(aligned) < len(chunk):
                aligned.append([])
            all_skills_per_posting.extend(aligned)

        top_skills = aggregate_skills(all_skills_per_posting, total_postings=len(postings))
        return {
            "batch_extractions": batch_results,
            "demand_stats": demand_stats,
            "compensation_stats": comp_stats,
            "top_skills": top_skills,
            "trace": _append_trace(
                state,
                "analyse_batches",
                {"batches": len(batch_results), "postings": len(postings), "top_skills": len(top_skills)},
            ),
        }

    # ---- Step 5: Generate structured MarketBrief ----
    def write_brief_node(state: GraphState) -> dict[str, Any]:
        req = state["hiring_request"]
        demand = state["demand_stats"]
        comp = state["compensation_stats"]
        skills = state["top_skills"]
        warnings = list(state.get("api_warnings") or [])
        plan = state["search_plan"]

        stats_bundle = {
            "role": req.role,
            "location": req.location,
            "demand": demand.model_dump(),
            "compensation": comp.model_dump(),
            "top_skills": [s.model_dump() for s in skills],
            "search_retries_used": state.get("search_retries", 0),
            "broadening_notes": plan.broadening_notes,
            "api_warnings": warnings,
        }

        writer = llm.with_structured_output(MarketBriefDraft)
        draft: MarketBriefDraft = writer.invoke(
            [
                SystemMessage(content=BRIEF_SYSTEM),
                HumanMessage(
                    content=(
                        "Write the MarketBriefDraft from these verified stats ONLY:\n"
                        f"{json.dumps(stats_bundle, indent=2, ensure_ascii=False)}"
                    )
                ),
            ]
        )

        # Enforce confidence thresholds deterministically in code as a safety net.
        enforced_insights = [
            ins.model_copy(update={"confidence": confidence_for_count(ins.evidence_count)})
            for ins in draft.insights
        ]

        assumptions = list(draft.assumptions) + list(plan.broadening_notes)
        if state.get("postings") and len(state["postings"]) < settings.min_postings_threshold:
            assumptions.append(
                f"Low sample size ({len(state['postings'])} postings after "
                f"{state.get('search_retries', 0)} retries); treat insights as directional."
            )

        run_notes = RunNotes(
            questions_asked=list(state.get("clarifying_questions") or []),
            answers_given=list(state.get("clarification_answers") or []),
            postings_analysed=demand.total_postings,
            search_retries_used=state.get("search_retries", 0),
            api_warnings=warnings,
            assumptions=assumptions,
        )

        brief = MarketBrief(
            role=req.role,
            location=req.location,
            summary=draft.summary,
            demand=demand,
            compensation=comp,
            top_skills=skills,
            insights=enforced_insights,
            recommendations=draft.recommendations,
            hiring_outlook=draft.hiring_outlook,
            run_notes=run_notes,
        )
        markdown = render_brief_markdown(brief)
        return {
            "market_brief": brief,
            "markdown_brief": markdown,
            "trace": _append_trace(state, "write_brief", {"outlook": brief.hiring_outlook.label}),
        }

    # ---- Assemble graph ----
    builder = StateGraph(GraphState)
    builder.add_node("intake", intake_node)
    builder.add_node("assess_clarity", assess_clarity_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("analyse_batches", analyse_batches_node)
    builder.add_node("write_brief", write_brief_node)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "assess_clarity")
    builder.add_conditional_edges(
        "assess_clarity",
        route_after_clarity,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify", "plan_search")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {"broaden_search": "broaden_search", "analyse_batches": "analyse_batches"},
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyse_batches", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())
