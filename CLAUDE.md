# Kaggle Challenge Project

## Local MedGemma Models (via Ollama)

Two MedGemma models are available locally through Ollama at `http://localhost:11434`:

| Model | ID | Strengths | Weaknesses |
|---|---|---|---|
| MedGemma 27B | `hf.co/unsloth/medgemma-27b-it-GGUF:Q4_K_M` | Excellent medical reasoning, reliable tool calling, 131K context | Slower inference (~30s+ for complex queries) |
| MedGemma 1.5 4B | `MedAIBase/MedGemma1.5:4b` | Fast inference, good for simple medical Q&A, 131K context | Struggles with tool calling, inconsistent code generation |

### Key Technical Facts
- Neither model supports native Ollama tool calling (HTTP 400). Use prompt-based `tool_code`/`tool_output` pattern instead.
- Both support `<think>` tags for chain-of-thought reasoning.
- Both support structured JSON output via system prompt instructions.
- Ollama exposes OpenAI-compatible endpoints: `/v1/chat/completions` and `/v1/responses`.
- Use the **27B model** for anything requiring reliability (tool calling, complex reasoning, medical analysis).
- Use the **4B model** only for simple, fast medical Q&A where tool calling is not needed.

### How to Query These Models
Use the `/medgemma-query` skill for direct medical Q&A, or `/medgemma-agent` skill for tool-augmented agent workflows.

## Conventions
- Python 3.13+ is the project language
- Use `requests` for HTTP calls to Ollama (no SDK dependency needed)
- All model interaction code lives under `ollama_model_tests/`
- Test results are saved as JSON files alongside test scripts
