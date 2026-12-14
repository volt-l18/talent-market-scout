"""End-to-end LangGraph tests using fake LLM & fake jobs tool (no API keys needed)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from langgraph.types import Command

from talent_market_scout.config import Settings
from talent_market_scout.graph import build_graph
from talent_market_scout.models import (
    BatchExtraction,
    ClarificationAssessment,
    HiringOutlook,
    Insight,
    JobPosting,
    MarketBriefDraft,
    Recommendations,
    SearchPlan,
)


class _FakeRunnable:
    def __init__(self, fn):
        self._fn = fn

    def invoke(self, messages):
        return self._fn(messages)


class FakeLLM:
    """Minimal stand-in implementing bind_tools() and with_structured_output()."""

    def __init__(self, clear: bool = True, tool_query: str = "Data Analyst"):
        self.clear = clear
        self.tool_query = tool_query

    def bind_tools(self, tools):
        def _call(_messages):
            return SimpleNamespace(
                tool_calls=[
                    {
                        "name": "search_jobs_adzuna",
                        "args": {
                            "query": self.tool_query,
                            "location": "Bangalore",
                            "country_code": "in",
                            "max_days_old": 30,
                            "results_per_page": 50,
                        },
                    }
                ]
            )

        return _FakeRunnable(_call)

    def with_structured_output(self, schema):
        if schema is ClarificationAssessment:
            if self.clear:
                return _FakeRunnable(
                    lambda _m: ClarificationAssessment(
                        is_clear=True,
                        reasoning="Role and city are specific.",
                        questions=[],
                    )
                )
            return _FakeRunnable(
                lambda _m: ClarificationAssessment(
                    is_clear=False,
                    reasoning="Role 'Engineer' and state 'Texas' are too broad.",
                    questions=[
                        "Which engineering discipline (software, civil, mechanical)?",
                        "Which city in Texas or statewide?",
                    ],
                )
            )
        if schema is SearchPlan:
            return _FakeRunnable(
                lambda _m: SearchPlan(
                    title_variants=[self.tool_query],
                    location="Bangalore",
                    country_code="in",
                    max_days_old=30,
                    target_postings=50,
                )
            )
        if schema is BatchExtraction:
            return _FakeRunnable(
                lambda _m: BatchExtraction(
                    skills_per_posting=[["SQL", "postgres"], ["Python", "PostgreSQL"]],
                    notable_patterns=["Strong SQL demand"],
                )
            )
        if schema is MarketBriefDraft:
            return _FakeRunnable(
                lambda _m: MarketBriefDraft(
                    summary="Active market with steady demand.",
                    insights=[
                        Insight(claim="SQL is frequently requested.", evidence_count=2, confidence="High", rationale="Observed in test batch."),
                        Insight(claim="PostgreSQL appears across postings.", evidence_count=2, confidence="Medium", rationale="Aliases merged."),
                        Insight(claim="Salary disclosure is partial.", evidence_count=2, confidence="Low", rationale="Small sample."),
                    ],
                    recommendations=Recommendations(
                        suggested_job_title="Data Analyst",
                        salary_band="INR 1,100,000 - 1,400,000",
                        top_skills_to_lead_with=["SQL", "PostgreSQL", "Python"],
                    ),
                    hiring_outlook=HiringOutlook(
                        label="Competitive",
                        reason="Moderate sample with strong competition for SQL talent.",
                    ),
                    assumptions=["Test fixture dataset."],
                )
            )
        raise ValueError(f"Unexpected schema: {schema}")


class FakeTool:
    def __init__(self, postings: list[JobPosting]):
        self.postings = postings
        self.calls = 0

    def invoke(self, _args: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        return {
            "count": len(self.postings),
            "warning": None,
            "postings": [p.model_dump() for p in self.postings],
        }


def _sample_postings(n: int = 2) -> list[JobPosting]:
    return [
        JobPosting(
            id=str(i),
            title="Data Analyst",
            company=f"Company {i}",
            location="Bangalore",
            description="SQL and Postgres experience required.",
            salary_min=1_000_000,
            salary_max=1_400_000,
            salary_currency="INR",
            salary_period="annual",
        )
        for i in range(n)
    ]


def test_clear_request_skips_interrupt_and_generates_brief() -> None:
    settings = Settings(MIN_POSTINGS_THRESHOLD=2, MAX_SEARCH_RETRIES=2)
    tool = FakeTool(_sample_postings(2))
    graph = build_graph(llm=FakeLLM(clear=True), settings=settings, search_tool=tool)

    result = graph.invoke(
        {"raw_query": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "t-clear"}},
    )
    assert "__interrupt__" not in result
    assert result["clarification_skipped"] is True
    assert result["search_retries"] == 0
    assert result["market_brief"].demand.total_postings == 2
    # Confidence tags must be enforced by code thresholds (<8 -> Low).
    assert all(ins.confidence == "Low" for ins in result["market_brief"].insights)
    assert "Talent Market Brief" in result["markdown_brief"]


def test_ambiguous_request_pauses_and_resumes_with_answers() -> None:
    settings = Settings(MIN_POSTINGS_THRESHOLD=2, MAX_SEARCH_RETRIES=2)
    tool = FakeTool(_sample_postings(2))
    graph = build_graph(llm=FakeLLM(clear=False, tool_query="Software Engineer"), settings=settings, search_tool=tool)
    cfg = {"configurable": {"thread_id": "t-ambig"}}

    paused = graph.invoke({"raw_query": "Engineer, Texas"}, config=cfg)
    assert "__interrupt__" in paused
    payload = paused["__interrupt__"][0].value
    assert len(payload["questions"]) == 2

    resumed = graph.invoke(
        Command(resume=["Software Engineer", "Austin, TX"]),
        config=cfg,
    )
    assert "__interrupt__" not in resumed
    assert resumed["clarification_skipped"] is False
    assert resumed["market_brief"].run_notes.answers_given == ["Software Engineer", "Austin, TX"]


def test_broaden_retry_stops_at_max_retries() -> None:
    settings = Settings(MIN_POSTINGS_THRESHOLD=20, MAX_SEARCH_RETRIES=2)
    tool = FakeTool(_sample_postings(2))  # Always fewer than threshold (20)
    graph = build_graph(llm=FakeLLM(clear=True), settings=settings, search_tool=tool)

    result = graph.invoke(
        {"raw_query": "Niche Quantum Role, Mysore"},
        config={"configurable": {"thread_id": "t-retry"}},
    )
    assert result["search_retries"] == 2
    assert tool.calls == 3  # initial fetch + 2 retries
    assert result["market_brief"].run_notes.search_retries_used == 2
