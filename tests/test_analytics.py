"""Unit tests for deterministic analytics helpers."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from talent_market_scout.analytics import (
    aggregate_skills,
    canonicalize_skill,
    compute_compensation,
    compute_demand,
    confidence_for_count,
    deduplicate_postings,
)
from talent_market_scout.models import JobPosting


def test_canonicalize_skill_merges_aliases() -> None:
    assert canonicalize_skill("postgres") == "PostgreSQL"
    assert canonicalize_skill("PostgreSQL") == "PostgreSQL"
    assert canonicalize_skill("reactjs") == "React"
    assert canonicalize_skill("k8s") == "Kubernetes"
    assert canonicalize_skill("py") == "Python"


def test_deduplicate_postings_removes_id_and_title_company_dupes() -> None:
    p1 = JobPosting(id="1", title="Data Analyst", company="Acme", location="Bangalore")
    p2 = JobPosting(id="1", title="Data Analyst", company="Acme", location="Bangalore")
    p3 = JobPosting(id="2", title="data analyst ", company="ACME", location="bangalore")
    p4 = JobPosting(id="3", title="Senior Data Analyst", company="Acme", location="Bangalore")

    out = deduplicate_postings([p1, p2, p3, p4])
    assert [p.id for p in out] == ["1", "3"]


def test_compute_compensation_annualizes_and_computes_quartiles() -> None:
    postings = [
        JobPosting(id="1", title="A", salary_min=1_000_000, salary_max=1_200_000, salary_currency="INR", salary_period="annual"),
        JobPosting(id="2", title="B", salary_min=100_000, salary_max=100_000, salary_currency="INR", salary_period="monthly"),
        JobPosting(id="3", title="C", salary_min=1_400_000, salary_max=1_600_000, salary_currency="INR", salary_period="annual"),
        JobPosting(id="4", title="D", salary_min=2_000_000, salary_max=2_000_000, salary_currency="INR", salary_period="annual"),
        JobPosting(id="5", title="E", salary_currency="INR"),  # undisclosed
        JobPosting(id="6", title="F", salary_min=120_000, salary_currency="USD", salary_period="annual"),  # wrong currency
    ]
    stats = compute_compensation(postings, target_currency="INR")
    assert stats.sample_size == 4
    assert stats.total_postings == 6
    assert stats.disclosure_share_pct == 66.7
    assert stats.min_salary == 1_100_000
    assert stats.max_salary == 2_000_000
    assert stats.p25_salary is not None and stats.p75_salary is not None
    assert stats.p25_salary <= stats.median_salary <= stats.p75_salary


def test_compute_demand_counts_recency_and_employers() -> None:
    now = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)
    postings = [
        JobPosting(id="1", title="A", company="Acme", created_at=(now - timedelta(days=2)).isoformat()),
        JobPosting(id="2", title="B", company="Acme", created_at=(now - timedelta(days=15)).isoformat()),
        JobPosting(id="3", title="C", company="Beta", created_at=(now - timedelta(days=45)).isoformat()),
    ]
    stats = compute_demand(postings, now=now)
    assert stats.total_postings == 3
    assert stats.recent_7d_count == 1
    assert stats.recent_30d_count == 2
    assert stats.top_employers[0] == ("Acme", 2)


def test_aggregate_skills_counts_once_per_posting() -> None:
    skills = aggregate_skills(
        [["postgres", "PostgreSQL", "SQL"], ["psql", "Python"]],
        total_postings=2,
    )
    as_map = {s.skill: s for s in skills}
    assert as_map["PostgreSQL"].posting_count == 2
    assert as_map["PostgreSQL"].share_pct == 100.0
    assert as_map["Python"].posting_count == 1


def test_confidence_thresholds() -> None:
    assert confidence_for_count(25) == "High"
    assert confidence_for_count(12) == "Medium"
    assert confidence_for_count(3) == "Low"
