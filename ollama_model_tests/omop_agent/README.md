# OMOP Tool-Calling With MedGemma 27B (Ollama + Agents SDK)

This folder gives you a strict starter pattern for OMOP Common Data Model tool use.

## Why `reasoning_tokens` was 0

Your current model variant (`medgemma27b-claim8k-test`) supports tool calling but **not** Ollama "thinking" mode.
`/api/chat` with `"think": true` returns:

`"medgemma27b-claim8k-test" does not support thinking`

So there is no separate reasoning stream to record for this model config.

## Install + Env

```bash
cd ollama_model_tests
uv add "psycopg[binary]>=3.2"
export OMOP_DSN='postgresql://user:pass@host:5432/your_db'
export OMOP_SCHEMA='cdm'
export AGENT_MODEL='medgemma27b-claim8k-thinkauto2'
export AGENT_THINK='true'
# optional local JSON trace capture:
export LOCAL_TRACE_PATH='omop_agent/last_trace.json'
```

Optional trace export to OpenAI platform:

```bash
export OPENAI_API_KEY='sk-...'
export OPENAI_PROJECT_ID='proj_...'
export OPENAI_ORG_ID='org_...'   # optional
```

If `OPENAI_API_KEY` is set, Agents SDK will export traces to OpenAI traces ingest.
If `LOCAL_TRACE_PATH` is set, the script also writes local trace JSON for auditing.
If `AGENT_THINK=true`, the agent sends `think=true` to Ollama via OpenAI-compatible API.

## Run

```bash
uv run python omop_agent/run_omop_agent.py \
  "How many adults had type 2 diabetes diagnosis in 2024?"
```

## Tool Design Philosophy For OMOP

1. Keep tools narrow and typed.
2. Never expose raw SQL execution to the model.
3. Make one tool do one analytical job.
4. Require explicit date windows in cohort/count tools.
5. Force concept lookup step when concept IDs are unknown.
6. Return machine-readable JSON from tools.
7. Keep PHI out of tool outputs by default.
8. Put all security in the tool layer, not the prompt layer.

## Starter Tools Included

- `omop_concept_search`
- `omop_condition_cohort_count`
- `omop_drug_exposure_count`
- `omop_monthly_condition_trend`

## Production Guardrails To Add Next

1. DB read-only user for all tool connections.
2. Query timeout (`SET LOCAL statement_timeout`).
3. Row limits and pagination on list tools.
4. Audit log per tool call (user, query, args, latency).
5. Deterministic unit tests per tool SQL query.
6. PHI redaction in any free-text output paths.
