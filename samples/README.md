# Sample Runs

Once your `.env` has **one LLM API key** and **Adzuna credentials**, generate the two required real runs:

```bash
# 1. Clear request (skips clarifying pause)
scout "Data Analyst, Bangalore" --out-dir samples --slug data_analyst_bangalore

# 2. Ambiguous request (triggers interactive clarifying pause)
scout "Engineer, Texas" --out-dir samples --slug engineer_texas
```

Each run writes both `<slug>.json` and `<slug>.md` (including `run_notes.questions_asked` and `run_notes.answers_given` for the ambiguous case).
