# FHIR Navigator (OpenAI Agents SDK, 27B)

This folder reproduces the Google EHR navigator workflow using **OpenAI Agents SDK** (not LangGraph), with a local synthetic FHIR store.

## Architecture

1. Discover available patient data (`get_patient_data_manifest`)
2. Identify relevant FHIR resource types (LLM stage)
3. Plan retrieval calls per relevant resource type (LLM stage)
4. Execute retrieval and extract concise facts per call (LLM stage)
5. Synthesize final answer from collected facts (LLM stage)

This is a staged, deterministic orchestrator. It avoids fragile free-form multi-handoff behavior.

## Files

- `run_fhir_navigator_sdk.py`: main runner (OpenAI Agents SDK)
- `data/synthetic_fhir_store.json`: local synthetic FHIR records

## Run

```bash
cd ollama_model_tests
export AGENT_MODEL='medgemma27b-claim8k-test'
export OLLAMA_OPENAI_BASE_URL='http://localhost:11434/v1'
uv run python fhir_agent_sdk/run_fhir_navigator_sdk.py \
  --patient-id e4350e97-bb8c-70b7-9997-9e098cfacef8 \
  --question "What specific medications were administered to the patient during their sepsis encounter?"
```

Optional:

```bash
export AGENT_THINK='true'
export LOCAL_TRACE_PATH='fhir_agent_sdk/last_trace.json'
```

## Build a Larger Local Store (e.g., Synthea)

If you export Synthea FHIR JSON bundles/files, convert them to this project's local store format:

```bash
cd ollama_model_tests
uv run python fhir_agent_sdk/build_store_from_synthea.py \
  --input-dir /path/to/synthea/fhir \
  --output fhir_agent_sdk/data/synthetic_fhir_store.generated.json
```

Then run the navigator with that generated store:

```bash
uv run python fhir_agent_sdk/run_fhir_navigator_sdk.py \
  --data-path fhir_agent_sdk/data/synthetic_fhir_store.generated.json \
  --patient-id <patient-id> \
  --question "What medications were given during sepsis?"
```

### Real 1k setup used in this repo

```bash
# 1) Generate 1000 alive patients (produced 1169 total with overflow)
cd /tmp/synthea
./run_synthea -p 1000 -s 424242 \
  --exporter.baseDirectory="/Users/ali/Downloads/Research 2026/kaggle_challenge/ollama_model_tests/fhir_agent_sdk/data/synthea/real_1k_20260210" \
  --exporter.fhir.export=true \
  --exporter.fhir.bulk_data=false \
  Massachusetts

# 2) Build compact local store from Synthea FHIR bundles
cd /Users/ali/Downloads/Research\ 2026/kaggle_challenge/ollama_model_tests
uv run python fhir_agent_sdk/build_store_from_synthea.py \
  --input-dir "fhir_agent_sdk/data/synthea/real_1k_20260210/fhir" \
  --output "fhir_agent_sdk/data/synthetic_fhir_store.generated.json" \
  --max-per-type 120
```

## Hybrid FHIR + OMOP-style orchestration

Run staged hybrid pipeline (FHIR patient details + OMOP-like cohort count from local store):

```bash
cd ollama_model_tests
uv run python fhir_agent_sdk/run_hybrid_fhir_omop_sdk.py \
  --data-path fhir_agent_sdk/data/synthetic_fhir_store.generated.json \
  --patient-id 81542bcf-be34-b842-8ccf-306924cec21b \
  --question "For this patient, what medications were given during sepsis, and how many adults in the cohort had sepsis between 2000-01-01 and 2030-12-31?" \
  --json-output fhir_agent_sdk/hybrid_last_result.json
```

## Evaluation

Run step-success + answer-quality evaluation on multiple real synthetic patients:

```bash
cd ollama_model_tests
uv run python fhir_agent_sdk/evaluate_fhir_navigator.py \
  --data-path fhir_agent_sdk/data/synthetic_fhir_store.generated.json \
  --model medgemma27b-claim8k-test \
  --n-patients 5 \
  --json-output fhir_agent_sdk/eval_fhir_navigator_results.json
```

## Why this works better than naive handoffs

- The host controls stage order and loop boundaries.
- Each LLM call has a single narrow task.
- Tool execution is deterministic and explicit in Python.
- Context is reduced via per-call fact extraction before final synthesis.
