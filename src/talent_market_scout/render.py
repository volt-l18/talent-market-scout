"""Markdown renderer for a structured MarketBrief."""

from __future__ import annotations

from talent_market_scout.models import MarketBrief


def _fmt_money(val: float | None, currency: str) -> str:
    if val is None:
        return "N/A"
    return f"{currency} {val:,.0f}"


def render_brief_markdown(brief: MarketBrief) -> str:
    """Render a MarketBrief into a concise, client-ready Markdown document."""
    c = brief.compensation
    d = brief.demand
    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        f"**Hiring Outlook:** `{brief.hiring_outlook.label}` — {brief.hiring_outlook.reason}",
        "",
        "## Summary",
        brief.summary,
        "",
        "## Demand & Volume",
        f"- **Relevant postings analysed:** {d.total_postings}",
        f"- **Posted in last 7 days:** {d.recent_7d_count}",
        f"- **Posted in last 30 days:** {d.recent_30d_count}",
    ]
    if d.top_employers:
        top_str = ", ".join(f"{name} ({cnt})" for name, cnt in d.top_employers)
        lines.append(f"- **Top hiring employers:** {top_str}")

    lines.extend(
        [
            "",
            f"## Compensation ({c.currency}, annual)",
            f"- **Pay disclosure share:** {c.disclosure_share_pct}% ({c.sample_size} of {c.total_postings} postings)",
        ]
    )
    if c.sample_size > 0:
        lines.extend(
            [
                f"- **Median:** {_fmt_money(c.median_salary, c.currency)}",
                f"- **Middle 50% (P25–P75):** {_fmt_money(c.p25_salary, c.currency)} – {_fmt_money(c.p75_salary, c.currency)}",
                f"- **Observed range:** {_fmt_money(c.min_salary, c.currency)} – {_fmt_money(c.max_salary, c.currency)}",
            ]
        )
    else:
        lines.append("- *No salary data disclosed in matching currency across analysed postings.*")

    lines.extend(["", "## Top Requested Skills"])
    if brief.top_skills:
        lines.append("| Skill | Postings | Share |")
        lines.append("| :--- | ---: | ---: |")
        for s in brief.top_skills:
            lines.append(f"| {s.skill} | {s.posting_count} | {s.share_pct}% |")
    else:
        lines.append("- *No skills extracted from current postings.*")

    lines.extend(["", "## Key Insights"])
    for ins in brief.insights:
        lines.append(
            f"- **[{ins.confidence}]** ({ins.evidence_count} postings) {ins.claim} — *{ins.rationale}*"
        )

    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested job title:** {brief.recommendations.suggested_job_title}",
            f"- **Suggested salary band:** {brief.recommendations.salary_band}",
            f"- **Top skills to lead with:** {', '.join(brief.recommendations.top_skills_to_lead_with)}",
            "",
            "## Run Notes",
            f"- **Postings analysed:** {brief.run_notes.postings_analysed}",
            f"- **Search retries used:** {brief.run_notes.search_retries_used}",
        ]
    )
    if brief.run_notes.questions_asked:
        lines.append("- **Clarifying Q&A:**")
        for i, q in enumerate(brief.run_notes.questions_asked):
            ans = brief.run_notes.answers_given[i] if i < len(brief.run_notes.answers_given) else "(no answer)"
            lines.append(f"  - Q: {q}")
            lines.append(f"  - A: {ans}")
    if brief.run_notes.api_warnings:
        lines.append("- **API warnings:**")
        for w in brief.run_notes.api_warnings:
            lines.append(f"  - {w}")
    if brief.run_notes.assumptions:
        lines.append("- **Assumptions:**")
        for a in brief.run_notes.assumptions:
            lines.append(f"  - {a}")

    return "\n".join(lines) + "\n"
