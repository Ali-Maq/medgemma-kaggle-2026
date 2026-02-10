# Kaggle Challenge — MedGemma on Ollama

Local medical AI pipeline using [MedGemma](https://huggingface.co/google/medgemma-27b-text-it) models served by [Ollama](https://ollama.com), with OpenAI Agents SDK integration, FHIR/OMOP healthcare data agents, and comprehensive compatibility testing.

## Models

| Model | Ollama ID | Size | Best For |
|---|---|---|---|
| MedGemma 27B | `hf.co/unsloth/medgemma-27b-it-GGUF:Q4_K_M` | ~17 GB | Complex medical reasoning, tool calling, report generation |
| MedGemma 1.5 4B | `MedAIBase/MedGemma1.5:4b` | ~8 GB | Fast medical Q&A, simple classification |

Both models: 131K context window, Gemma3 family, no native tool calling (use prompt-based `tool_code`/`tool_output` pattern).

## Quick Start

### 1. Clone and configure

```bash
git clone https://github.com/YOUR_USERNAME/kaggle-challenge.git
cd kaggle-challenge
cp .env.example .env
# Edit .env — set your HF_TOKEN (required for model download)
```

### 2. Automated setup

```bash
export $(grep -v '^#' .env | xargs)
./setup.sh
```

This installs Ollama, pulls both MedGemma models, and sets up the Python environment with `uv`.

### 3. Manual setup (if preferred)

```bash
# Install Ollama
brew install ollama   # macOS
# or: curl -fsSL https://ollama.com/install.sh | sh   # Linux

# Start Ollama
ollama serve

# Pull models (HF_TOKEN may be needed for gated models)
ollama pull "hf.co/unsloth/medgemma-27b-it-GGUF:Q4_K_M"
ollama pull "MedAIBase/MedGemma1.5:4b"

# Python dependencies
cd ollama_model_tests
uv sync   # or: pip install -e .
```

### 4. Verify

```bash
# List available models
curl http://localhost:11434/api/tags | python3 -m json.tool

# Quick chat test
curl http://localhost:11434/api/chat -d '{
  "model": "hf.co/unsloth/medgemma-27b-it-GGUF:Q4_K_M",
  "messages": [{"role":"user","content":"What are the symptoms of type 2 diabetes?"}],
  "stream": false
}'
```

## Project Structure

```
.
├── CLAUDE.md                          # Claude Code project instructions
├── .env.example                       # Environment variable template
├── setup.sh                           # Automated setup script
├── .claude/skills/                    # Claude Code skills (medgemma-query, medgemma-agent)
│
└── ollama_model_tests/                # All code and test results
    ├── pyproject.toml                 # Python deps (openai, openai-agents, psycopg, requests)
    ├── FINAL_REPORT.md                # Full compatibility matrix and findings
    │
    ├── model_info/                    # Model metadata from /api/show
    ├── thinking_test/                 # <think> tag chain-of-thought tests
    ├── tool_calling_test/             # Native vs prompt-based tool calling investigation
    ├── structured_output_test/        # JSON output mode tests
    ├── openai_compat_test/            # OpenAI /v1/ endpoint compatibility
    ├── openrouter_compat_test/        # OpenRouter availability check
    ├── agent_sdk_compat_test/         # OpenAI Agents SDK v0.8.1 tests
    │
    ├── fhir_agent_sdk/               # FHIR navigator agent (Synthea data)
    │   ├── data/                     # Large data files (excluded from git, regenerate locally)
    │   └── *.py                      # Agent scripts
    │
    └── omop_agent/                   # OMOP CDM query agent (PostgreSQL)
```

## Key Findings

- **No native tool calling** — both models return HTTP 400 when tools are passed via any endpoint
- **Prompt-based tool calling works** — models output `tool_code` blocks that can be parsed and executed externally
- **OpenAI Agents SDK v0.8.1** works for basic agents (no tools) via both Responses and Chat Completions APIs
- **Ollama exposes `/v1/responses`** — the newer OpenAI Responses API endpoint works out of the box
- **Neither model is on OpenRouter** — self-hosting via Ollama is required
- Full details: [`ollama_model_tests/FINAL_REPORT.md`](ollama_model_tests/FINAL_REPORT.md)

## Regenerating Data

The large FHIR data files (~5GB) are excluded from git. To regenerate:

```bash
cd ollama_model_tests/fhir_agent_sdk

# Generate synthetic FHIR store from Synthea
# (Requires Synthea to be installed: https://github.com/synthetichealth/synthea)
python3 build_store_from_synthea.py
```

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `HF_TOKEN` | For model download | Hugging Face token (get at hf.co/settings/tokens) |
| `OLLAMA_HOST` | No | Ollama server URL (default: `http://localhost:11434`) |
| `AGENT_MODEL` | No | Default model ID for agent scripts |
| `OPENAI_API_KEY` | No | Only for Agents SDK trace export |
| `OMOP_DSN` | For OMOP agent | PostgreSQL connection string for OMOP CDM |

## Requirements

- Python 3.13+
- [Ollama](https://ollama.com) (latest)
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- ~25 GB disk for both models
- 16 GB+ RAM recommended (27B model needs ~18GB at Q4)
