"""LangChain @tool wrapper around the Adzuna Jobs API with retry & graceful error handling."""

from __future__ import annotations

import time
from typing import Any

import httpx
from langchain_core.tools import tool

from talent_market_scout.models import JobPosting

COUNTRY_TO_CURRENCY: dict[str, str] = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "nl": "EUR",
    "fr": "EUR",
    "sg": "SGD",
    "za": "ZAR",
    "br": "BRL",
    "nz": "NZD",
}

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"


def _normalize_adzuna_item(item: dict[str, Any], country_code: str) -> JobPosting:
    """Convert one raw Adzuna JSON result into our typed JobPosting schema."""
    company_obj = item.get("company") or {}
    loc_obj = item.get("location") or {}
    currency = COUNTRY_TO_CURRENCY.get(country_code.lower(), "USD")
    return JobPosting(
        id=str(item.get("id", "")),
        title=str(item.get("title", "")).strip(),
        company=str(company_obj.get("display_name") or "Unknown").strip(),
        location=str(loc_obj.get("display_name") or "Unknown").strip(),
        description=str(item.get("description") or "").strip(),
        url=str(item.get("redirect_url") or "").strip(),
        created_at=item.get("created"),
        salary_min=item.get("salary_min"),
        salary_max=item.get("salary_max"),
        salary_currency=currency,
        salary_period="annual",
    )


def fetch_adzuna_postings(
    query: str,
    location: str,
    country_code: str,
    app_id: str,
    app_key: str,
    results_per_page: int = 50,
    max_days_old: int = 30,
    page: int = 1,
    timeout_seconds: float = 15.0,
    max_retries: int = 2,
) -> tuple[list[JobPosting], str | None]:
    """Fetch real postings from Adzuna with retry on 429/5xx and timeouts.

    Returns (postings, warning_message). Never crashes on transient API failures.
    """
    if not app_id or not app_key:
        return [], "ADZUNA_APP_ID / ADZUNA_APP_KEY not set — skipped live API fetch."

    cc = country_code.strip().lower() or "in"
    url = f"{ADZUNA_BASE_URL}/{cc}/search/{page}"
    params: dict[str, Any] = {
        "app_id": app_id,
        "app_key": app_key,
        "what": query,
        "where": location,
        "results_per_page": min(max(results_per_page, 1), 50),
        "max_days_old": max_days_old,
        "content-type": "application/json",
    }

    last_error: str | None = None
    for attempt in range(max_retries + 1):
        try:
            with httpx.Client(timeout=timeout_seconds) as client:
                resp = client.get(url, params=params)
            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = f"Adzuna HTTP {resp.status_code} on attempt {attempt + 1}"
                if attempt < max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                return [], last_error
            if resp.status_code != 200:
                return [], f"Adzuna HTTP {resp.status_code}: {resp.text[:200]}"
            data = resp.json()
            results = data.get("results") or []
            return [_normalize_adzuna_item(r, cc) for r in results], None
        except (httpx.TimeoutException, httpx.HTTPError, ValueError) as exc:
            last_error = f"Adzuna request error: {exc}"
            if attempt < max_retries:
                time.sleep(1.0 * (attempt + 1))
                continue
            return [], last_error

    return [], last_error


def make_adzuna_search_tool(app_id: str, app_key: str, timeout_seconds: float = 15.0):
    """Build a LangChain @tool bound to the configured Adzuna credentials."""

    @tool
    def search_jobs_adzuna(
        query: str,
        location: str,
        country_code: str = "in",
        max_days_old: int = 30,
        results_per_page: int = 50,
    ) -> dict[str, Any]:
        """Search live job postings from the Adzuna Jobs API.

        Args:
            query: Job title or keywords (e.g. 'Data Analyst').
            location: City, state, or region (e.g. 'Bangalore').
            country_code: Two-letter Adzuna country code (e.g. 'in', 'us', 'gb').
            max_days_old: Only return jobs posted within this many days.
            results_per_page: Maximum postings to return (up to 50).
        """
        postings, warning = fetch_adzuna_postings(
            query=query,
            location=location,
            country_code=country_code,
            app_id=app_id,
            app_key=app_key,
            results_per_page=results_per_page,
            max_days_old=max_days_old,
            timeout_seconds=timeout_seconds,
        )
        return {
            "count": len(postings),
            "warning": warning,
            "postings": [p.model_dump() for p in postings],
        }

    return search_jobs_adzuna
