"""Typed LangGraph state schema.

Every field is explicitly documented so the graph routing and state transitions
can be inspected and explained field by field.
"""

from __future__ import annotations

from typing import Any, TypedDict

from talent_market_scout.models import (
    BatchExtraction,
    CompensationStats,
    DemandStats,
    HiringRequest,
    JobPosting,
    MarketBrief,
    SearchPlan,
    SkillCount,
)


class GraphState(TypedDict, total=False):
    # Step 1: Intake
    raw_query: str
    hiring_request: HiringRequest

    # Step 2: Human-in-the-loop clarification
    is_clear: bool
    clarification_reasoning: str
    clarifying_questions: list[str]
    clarification_answers: list[str]
    clarification_skipped: bool

    # Step 3: Planning, fetching, deduplication, and bounded retry loop
    search_plan: SearchPlan
    postings: list[JobPosting]
    search_retries: int
    api_warnings: list[str]
    broaden_exhausted: bool

    # Step 4: Batched analysis (LLM skill extraction + deterministic stats)
    batch_extractions: list[BatchExtraction]
    demand_stats: DemandStats
    compensation_stats: CompensationStats
    top_skills: list[SkillCount]

    # Step 5: Final structured brief
    market_brief: MarketBrief
    markdown_brief: str

    # Diagnostics / trace log for debugging and write-up
    trace: list[dict[str, Any]]
