"""Deterministic analytics helpers: dedupe, salary normalization, IQR, skills, confidence."""

from __future__ import annotations

import re
from collections import Counter
from datetime import UTC, datetime, timedelta
from statistics import quantiles

from talent_market_scout.models import (
    CompensationStats,
    ConfidenceTag,
    DemandStats,
    JobPosting,
    SkillCount,
)

# Canonical skill aliases so variants like "Postgres" / "PostgreSQL" merge cleanly.
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "py": "Python",
    "python3": "Python",
    "python 3": "Python",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "node": "Node.js",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "gcp": "Google Cloud (GCP)",
    "google cloud": "Google Cloud (GCP)",
    "google cloud platform": "Google Cloud (GCP)",
    "aws": "AWS",
    "amazon web services": "AWS",
    "ms sql": "SQL Server",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "bi": "Business Intelligence",
    "scikit-learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "tf": "TensorFlow",
    "tensorflow": "TensorFlow",
    "golang": "Go",
    "c#": "C#",
    "csharp": "C#",
    ".net": ".NET",
    "dotnet": ".NET",
}

HOURS_PER_YEAR = 2080.0
MONTHS_PER_YEAR = 12.0


def canonicalize_skill(raw: str) -> str:
    """Normalize whitespace, casing, and common aliases for a skill name."""
    cleaned = re.sub(r"\s+", " ", raw.strip())
    if not cleaned:
        return ""
    lower = cleaned.lower()
    if lower in SKILL_ALIASES:
        return SKILL_ALIASES[lower]
    return cleaned if any(ch.isupper() for ch in cleaned[1:]) else cleaned.title()


def deduplicate_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Remove duplicate postings by ID or normalized (title, company, location)."""
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    unique: list[JobPosting] = []

    for p in postings:
        pid = p.id.strip()
        key = (
            re.sub(r"\W+", " ", p.title.lower()).strip(),
            re.sub(r"\W+", " ", p.company.lower()).strip(),
            re.sub(r"\W+", " ", p.location.lower()).strip(),
        )
        if pid and pid in seen_ids:
            continue
        if key in seen_keys:
            continue
        if pid:
            seen_ids.add(pid)
        seen_keys.add(key)
        unique.append(p)

    return unique


def _annualize(value: float, period: str) -> float | None:
    if value <= 0:
        return None
    if period == "hourly":
        return value * HOURS_PER_YEAR
    if period == "monthly":
        return value * MONTHS_PER_YEAR
    if period == "annual":
        return value
    # Heuristic for unknown period: very low numbers (<200) are likely hourly.
    if value < 200:
        return value * HOURS_PER_YEAR
    return value


def compute_compensation(
    postings: list[JobPosting],
    target_currency: str = "INR",
) -> CompensationStats:
    """Compute min, P25, median, P75, max annual pay and disclosure share."""
    total = len(postings)
    if total == 0:
        return CompensationStats(currency=target_currency.upper(), total_postings=0)

    midpoints: list[float] = []
    for p in postings:
        if p.salary_currency and p.salary_currency.upper() != target_currency.upper():
            continue
        lo = _annualize(p.salary_min, p.salary_period) if p.salary_min is not None else None
        hi = _annualize(p.salary_max, p.salary_period) if p.salary_max is not None else None
        if lo is not None and hi is not None:
            midpoints.append((lo + hi) / 2.0)
        elif lo is not None:
            midpoints.append(lo)
        elif hi is not None:
            midpoints.append(hi)

    sample = len(midpoints)
    disclosure_pct = round((sample / total) * 100.0, 1)
    if sample == 0:
        return CompensationStats(
            currency=target_currency.upper(),
            sample_size=0,
            total_postings=total,
            disclosure_share_pct=0.0,
        )

    midpoints.sort()
    if sample >= 4:
        q1, q2, q3 = quantiles(midpoints, n=4, method="inclusive")
    elif sample == 1:
        q1 = q2 = q3 = midpoints[0]
    else:
        q1 = midpoints[0]
        q3 = midpoints[-1]
        q2 = sum(midpoints) / sample

    return CompensationStats(
        currency=target_currency.upper(),
        sample_size=sample,
        total_postings=total,
        disclosure_share_pct=disclosure_pct,
        min_salary=round(midpoints[0], 0),
        p25_salary=round(q1, 0),
        median_salary=round(q2, 0),
        p75_salary=round(q3, 0),
        max_salary=round(midpoints[-1], 0),
    )


def compute_demand(postings: list[JobPosting], now: datetime | None = None) -> DemandStats:
    """Summarize volume, recency (7d / 30d), and top hiring employers."""
    ref = now or datetime.now(UTC)
    c7 = 0
    c30 = 0
    employers: Counter[str] = Counter()

    for p in postings:
        company = p.company.strip() or "Unknown"
        if company.lower() != "unknown":
            employers[company] += 1
        if p.created_at:
            try:
                ts = datetime.fromisoformat(p.created_at.replace("Z", "+00:00"))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=UTC)
                age = ref - ts
                if age <= timedelta(days=7):
                    c7 += 1
                if age <= timedelta(days=30):
                    c30 += 1
            except ValueError:
                pass

    return DemandStats(
        total_postings=len(postings),
        recent_7d_count=c7,
        recent_30d_count=c30,
        top_employers=employers.most_common(5),
    )


def aggregate_skills(
    skills_per_posting: list[list[str]],
    total_postings: int,
    top_n: int = 12,
) -> list[SkillCount]:
    """Count each canonicalized skill at most once per posting."""
    counts: Counter[str] = Counter()
    for raw_list in skills_per_posting:
        unique_for_posting = {
            canonical for s in raw_list if (canonical := canonicalize_skill(s))
        }
        for skill in unique_for_posting:
            counts[skill] += 1

    denom = max(total_postings, 1)
    return [
        SkillCount(
            skill=skill,
            posting_count=count,
            share_pct=round((count / denom) * 100.0, 1),
        )
        for skill, count in counts.most_common(top_n)
    ]


def confidence_for_count(evidence_count: int) -> ConfidenceTag:
    """Explicit, defensible confidence thresholds for every insight.

    - High:   >= 20 postings (strong, consistent sample)
    - Medium: 8–19 postings (partial evidence; share with a caveat)
    - Low:    < 8 postings (thin evidence; directional only)
    """
    if evidence_count >= 20:
        return "High"
    if evidence_count >= 8:
        return "Medium"
    return "Low"
