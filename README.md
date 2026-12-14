# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph** and **LangChain** that turns a hiring request into an evidence-backed talent market brief (JSON + Markdown).

## Demo Walkthrough

Watch [demo_walkthrough.mp4](demo_walkthrough.mp4) (2m 40s) for a guided walkthrough of the 8-node `StateGraph`, `interrupt()` / `Command(resume=...)` HITL flow, deterministic analytics, and real sample outputs.

## Graph Architecture

```text
START
  └─▶ intake (parse role / location into typed GraphState)
        └─▶ assess_clarity
              ├── [ambiguous] ─▶ clarify (interrupt() -> Command(resume=...)) ─┐
              └── [clear] ─────────────────────────────────────────────────────┴─▶ plan_search
                                                                                      └─▶ fetch_postings (@tool + dedupe)
                                                                                            ├── [too few & retries < 2] ─▶ broaden_search ─┘
                                                                                            └── [enough OR retries used] ─▶ analyse_batches (chunked)
                                                                                                                                  └─▶ write_brief (Pydantic JSON + Markdown)
                                                                                                                                        └─▶ END
```

## Quick Setup

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[all,dev]"
cp .env.example .env
# Add ONE LLM key (GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY)
# and your free Adzuna keys (ADZUNA_APP_ID / ADZUNA_APP_KEY).
```

## Running the Agent

```bash
# Clear request (skips clarifying pause)
scout "Data Analyst, Bangalore" --out-dir samples --slug data_analyst_bangalore

# Ambiguous request (triggers interactive HITL pause & resume)
scout "Engineer, Texas" --out-dir samples --slug engineer_texas
```

## Running Tests (No API Keys Needed)

```bash
pytest -q
```

## Key Design Decisions

- **Deterministic analytics + LLM synthesis:** Counts, deduplication, salary annualization, quartiles (P25/median/P75), disclosure share, and skill alias merging (`Postgres` → `PostgreSQL`) run in pure Python (`analytics.py`). The LLM never invents numbers.
- **Explicit confidence thresholds enforced in code:**
  - `High`: `>= 20` postings
  - `Medium`: `8–19` postings
  - `Low`: `< 8` postings
- **Bounded retry loop:** If unique postings fall below `MIN_POSTINGS_THRESHOLD`, the graph broadens the date window (retry 1) and then drops city specificity to search country-wide (retry 2), capped at `MAX_SEARCH_RETRIES=2`.
- **Safe batching:** `analyse_batches` chunks postings by `ANALYSIS_BATCH_SIZE` (default `50`) so `>200` postings stay safely within context limits.

## Known Limitations

- Salary normalization filters to the target reporting currency rather than calling a live FX conversion API.
- Skill extraction relies on posting descriptions truncated to `600` characters per posting; full descriptions may surface additional niche tools.
- `MemorySaver` stores checkpoints in-memory for the active process (swap for `SqliteSaver` / `PostgresSaver` for durable cross-process pauses).
