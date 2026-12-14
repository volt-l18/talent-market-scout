"""Pydantic schemas for inputs, intermediate artifacts, and the final MarketBrief."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ConfidenceTag = Literal["High", "Medium", "Low"]
HiringOutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]


class HiringRequest(BaseModel):
    """Structured representation of a client's hiring request."""

    role: str = Field(..., min_length=1, description="Target job title or function.")
    location: str = Field(..., min_length=1, description="City, region, or country.")
    seniority: str | None = Field(default=None, description="Optional level, e.g. Junior/Senior.")
    work_mode: str | None = Field(default=None, description="Remote, hybrid, or on-site.")
    currency: str | None = Field(default=None, description="Preferred reporting currency (e.g. INR, USD).")
    raw_query: str = Field(default="", description="Original free-text user request.")


class ClarificationAssessment(BaseModel):
    """Output of the ambiguity check node."""

    is_clear: bool = Field(..., description="True when role and location are specific enough to search.")
    reasoning: str = Field(..., description="Short rationale for why the request is clear or ambiguous.")
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1–3 targeted clarifying questions if is_clear is False.",
    )


class SearchPlan(BaseModel):
    """Concrete plan executed against the jobs API."""

    title_variants: list[str] = Field(..., min_length=1, max_length=5)
    location: str = Field(..., min_length=1)
    country_code: str = Field(
        default="in",
        min_length=2,
        max_length=2,
        description="Two-letter Adzuna country code (in, us, gb, ca, au, de, etc.).",
    )
    max_days_old: int = Field(default=30, ge=7, le=180)
    target_postings: int = Field(default=50, ge=10, le=300)
    broadening_notes: list[str] = Field(default_factory=list)


class JobPosting(BaseModel):
    """Normalized posting returned by the jobs API tool."""

    id: str
    title: str
    company: str = "Unknown"
    location: str = "Unknown"
    description: str = ""
    url: str = ""
    created_at: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_period: Literal["annual", "monthly", "hourly", "unknown"] = "annual"


class BatchExtraction(BaseModel):
    """LLM-extracted signals for a single batch of job postings."""

    skills_per_posting: list[list[str]] = Field(
        default_factory=list,
        description="For each posting in the batch, the list of normalized skills mentioned.",
    )
    notable_patterns: list[str] = Field(
        default_factory=list,
        description="2–4 concise observations noticed in this batch (roles, seniority, perks).",
    )


class CompensationStats(BaseModel):
    """Deterministic compensation statistics computed from real postings."""

    currency: str
    period: Literal["annual"] = "annual"
    sample_size: int = 0
    total_postings: int = 0
    disclosure_share_pct: float = 0.0
    min_salary: float | None = None
    p25_salary: float | None = None
    median_salary: float | None = None
    p75_salary: float | None = None
    max_salary: float | None = None


class SkillCount(BaseModel):
    """Skill demand counted once per posting after canonicalization."""

    skill: str
    posting_count: int
    share_pct: float


class DemandStats(BaseModel):
    """Deterministic demand & volume summary."""

    total_postings: int
    recent_7d_count: int = 0
    recent_30d_count: int = 0
    top_employers: list[tuple[str, int]] = Field(default_factory=list)


class Insight(BaseModel):
    """Evidence-backed finding with an explicit confidence tag."""

    claim: str
    evidence_count: int = Field(..., ge=0, description="Number of postings backing this insight.")
    confidence: ConfidenceTag
    rationale: str = Field(..., description="Short note on evidence strength or caveats.")


class Recommendations(BaseModel):
    """Actionable client-facing hiring recommendations."""

    suggested_job_title: str
    salary_band: str
    top_skills_to_lead_with: list[str] = Field(..., min_length=1, max_length=8)


class HiringOutlook(BaseModel):
    """Exactly one outlook label per brief plus a one-line reason."""

    label: HiringOutlookLabel
    reason: str


class RunNotes(BaseModel):
    """Traceability metadata for the CSM and reviewers."""

    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    postings_analysed: int = 0
    search_retries_used: int = 0
    api_warnings: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class MarketBriefDraft(BaseModel):
    """LLM-generated narrative portion merged with deterministic stats."""

    summary: str = Field(..., description="2–3 sentences summarizing the market.")
    insights: list[Insight] = Field(..., min_length=3, max_length=7)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    assumptions: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured talent market brief (exported as JSON and Markdown)."""

    role: str
    location: str
    summary: str
    demand: DemandStats
    compensation: CompensationStats
    top_skills: list[SkillCount]
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
