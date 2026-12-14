# Talent Market Scout Agent — 1-Page Write-Up

## 1. Architecture
The agent is modeled as an explicit LangGraph `StateGraph` backed by a typed `GraphState` (`TypedDict`) with 8 focused nodes: `intake`, `assess_clarity`, `clarify`, `plan_search`, `fetch_postings`, `broaden_search`, `analyse_batches`, and `write_brief`. Two conditional edges hold the core control flow:

1. **Clarity gate (`route_after_clarity`):** skips the user pause for specific requests (e.g., `"Data Analyst, Bangalore"`) and pauses only when searching as-is would pollute results.
2. **Recall gate (`route_after_fetch`):** checks unique deduplicated posting volume against `MIN_POSTINGS_THRESHOLD`. If too few, `broaden_search` relaxes the date window first and geography/title second, strictly capped at `MAX_SEARCH_RETRIES=2`.

A deliberate split separates **deterministic Python math** (`analytics.py`: dedupe, salary annualization, IQR/median, skill canonicalization, confidence thresholds) from **LLM reasoning** (ambiguity check, search planning, tool calling, batch skill extraction, client-ready narrative). The LLM writes prose *from* verified stats rather than calculating numbers itself.

## 2. Human-in-the-Loop (HITL)
Ambiguous queries route to `clarify`, which invokes LangGraph's native `interrupt()` with the reasoning and 1–3 targeted questions. A `MemorySaver` checkpointer persists the full state under `thread_id`. When the user replies, the CLI invokes `Command(resume=answers)` on the same thread; execution resumes directly at `clarify`, stores the Q&A into `GraphState` (and ultimately `RunNotes`), and proceeds to `plan_search`.

## 3. Failure Modes & Mitigations
- **API rate limits / timeouts / missing credentials:** `fetch_adzuna_postings` retries HTTP `429`/`5xx` and timeouts with backoff and returns structured warnings instead of crashing.
- **Messy salary data:** Hourly and monthly figures are annualized (`×2080`, `×12`), undisclosed pay is tracked via `disclosure_share_pct`, and mismatched currencies are excluded rather than silently summed.
- **Large posting sets (`>200`):** `analyse_batches` splits postings into fixed chunks (`ANALYSIS_BATCH_SIZE=50`), caps description length, and defensively pads/aligns skill lists if the LLM drops an entry.
- **Hallucinated confidence tags:** Confidence labels (`High >=20`, `Medium 8–19`, `Low <8`) are re-applied deterministically in code after LLM generation.
- **Weakness to note honestly:** Live FX conversion is not wired in yet, so multi-currency markets discard off-currency postings.

## 4. What's Next
- Swap `MemorySaver` for a persistent SQLite/Postgres checkpointer and add a minimal FastAPI + React UI rendering the pause state directly in the browser.
- Add LangGraph `Send` API fan-out to process `analyse_batches` chunks in parallel for faster turnaround on `>200` postings.
- Add a second optional HITL pause so a CSM can approve or tweak the `SearchPlan` before querying the jobs API.
- Add a LangGraph `Store` for cross-run preferences (default currency, preferred regions, exclusion lists).
