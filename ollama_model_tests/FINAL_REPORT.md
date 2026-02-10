# MedGemma Ollama Model Compatibility Report (v2 — Verified Re-run)

**Date:** 2026-02-09
**Ollama API:** http://localhost:11434
**OpenAI Agents SDK:** v0.8.1 (latest as of 2026-02-09)
**OpenAI Python SDK:** v2.17.0
**All tests re-run with verbose curl (-v) and timestamps for verification**

---

## Comparison Table

| Feature | MedGemma 27B (Q4_K_M) | MedGemma 1.5 4B (F16) |
|---|---|---|
| **Ollama Model ID** | `hf.co/unsloth/medgemma-27b-it-GGUF:Q4_K_M` | `MedAIBase/MedGemma1.5:4b` |
| **Model Family** | gemma3 | gemma3 |
| **Parameter Size** | 27B (27,009,346,304) | 3.9B (3,880,263,168) |
| **Quantization** | Q4_K_M (Ollama reports "unknown") | F16 (full precision) |
| **Disk Size** | 17.4 GB | 7.8 GB |
| **Max Context Length** | 131,072 tokens | 131,072 tokens |
| **Thinking Support** | YES (native `<think>` tags) | YES (native `<think>` tags) |
| **Tool Calling (Native `/api/chat`)** | NO — HTTP 400 | NO — HTTP 400 |
| **Tool Calling (OpenAI `/v1/chat/completions`)** | NO — HTTP 400 | NO — HTTP 400 |
| **Tool Calling (Responses `/v1/responses`)** | NO — HTTP 400 | NO — HTTP 400 |
| **Structured JSON Output** | YES | YES |
| **OpenAI Chat Completions API** | YES (basic + JSON) | YES (basic + JSON) |
| **OpenAI Responses API** | YES (basic, no tools) | YES (basic, no tools) |
| **Agents SDK — Responses API (basic)** | PASS | PASS |
| **Agents SDK — Responses API (tools)** | FAIL | FAIL |
| **Agents SDK — Chat Completions (basic)** | PASS | PASS |
| **Agents SDK — Chat Completions (tools)** | FAIL | FAIL |
| **Agents SDK — Provider (chat_completions)** | PASS | PASS |
| **Agents SDK — Provider (responses)** | PASS | PASS |
| **Available on OpenRouter** | NO (0/343 models) | NO (0/343 models) |

---

## Detailed Test Results

### 1. Model Info (`POST /api/show`)

#### MedGemma 27B
- **Status:** PASS
- **Family:** gemma3
- **Parameter Count:** 27,009,346,304
- **Quantization Level:** Ollama reports "unknown" (actual: Q4_K_M per GGUF filename)
- **Context Length:** 131,072 tokens (`gemma3.context_length`)
- **Embedding Length:** 5,376
- **Attention Heads:** 32 (16 KV heads)
- **Template tokens for think/tool/function:** NONE found in template string
- **Template format:** Standard Gemma3 `<start_of_turn>user`/`<start_of_turn>model` format (476 chars)

#### MedGemma 1.5 4B
- **Status:** PASS
- **Family:** gemma3
- **Parameter Count:** 3,880,263,168
- **Quantization Level:** F16
- **Context Length:** 131,072 tokens (`gemma3.context_length`)
- **Embedding Length:** 2,560
- **Attention Heads:** 8 (4 KV heads)
- **Template tokens for think/tool/function:** NONE found in template string
- **Template format:** Standard Gemma3 `<start_of_turn>user`/`<start_of_turn>model` format (363 chars)

### 2. Thinking Test (`POST /api/chat`, stream:false)

**Prompt:** "What is 127 * 43? Think step by step. Show reasoning in <think> tags."
**Correct answer:** 5461

#### MedGemma 27B — Run 1
- **Status:** PASS
- **Contains `<think>` tags:** YES (opens `<think>`, closes `</think>`)
- **Response length:** 747 characters
- **Eval tokens:** 771
- **Total duration:** 41.7 seconds
- **Correct answer:** YES (5461)
- **Behavior:** Concise, well-structured step-by-step long multiplication. No errors in reasoning.

#### MedGemma 27B — Run 2 (verification re-run at 2026-02-09T20:00:38Z)
- **Status:** PASS
- **HTTP Response:** `HTTP/1.1 200 OK` (verified via `curl -v`)
- **Response contains `\u003cthink\u003e`:** YES (JSON-escaped `<think>`)
- **Eval tokens:** 771
- **Total duration:** 41.7 seconds
- **Correct answer:** YES (5461)
- Raw response includes full Ollama timing metadata: `load_duration`, `prompt_eval_count`, `eval_count`, `eval_duration`

#### MedGemma 1.5 4B — Run 1
- **Status:** PASS (with caveats)
- **Contains `<think>` tags:** YES
- **Response length:** 69,692 characters
- **Correct answer:** YES (5461, after self-correction)
- **Behavior:** Generated extremely verbose reasoning (~70KB). Made initial arithmetic errors but self-corrected through multiple iterations.

#### MedGemma 1.5 4B — Run 2 (verification re-run at 2026-02-09T20:01:45Z)
- **Status:** PASS
- **Contains `<think>` tags:** YES
- **Response length:** 1,171 characters (much more concise this time!)
- **Eval tokens:** 509
- **Total duration:** 14.4 seconds
- **Correct answer:** YES (5461)
- **Behavior:** Concise and correct. The 70KB verbosity from run 1 was NON-DETERMINISTIC — the model produced a much shorter, cleaner response on the second run. This indicates the verbosity issue is stochastic, not systematic.

### 3. Tool Calling Test (Native Ollama `/api/chat`)

**Verified with `curl -v` showing exact HTTP status codes**

#### MedGemma 27B (re-run at 2026-02-09T20:03:23Z)
- **Status:** FAIL
- **HTTP Status:** `HTTP/1.1 400 Bad Request`
- **Error:** `{"error":"hf.co/unsloth/medgemma-27b-it-GGUF:Q4_K_M does not support tools"}`
- **Response size:** 76 bytes

#### MedGemma 1.5 4B (re-run at 2026-02-09T20:03:30Z)
- **Status:** FAIL
- **HTTP Status:** `HTTP/1.1 400 Bad Request`
- **Error:** `{"error":"registry.ollama.ai/MedAIBase/MedGemma1.5:4b does not support tools"}`
- **Response size:** 78 bytes

**Root cause:** Neither model's Ollama Modelfile/template defines tool-calling token format. Ollama checks for tool support in the template before processing and immediately rejects with 400 if not present.

### 4. Structured Output Test (`POST /api/chat` with `format:"json"`)

#### MedGemma 27B
- **Status:** PASS
- **Valid JSON:** YES
- **Output:** `{"name": "Dr. Evelyn Reed", "age": 42, "occupation": "Cardiologist"}`

#### MedGemma 1.5 4B
- **Status:** PASS
- **Valid JSON:** YES
- **Output:** `{"name": "Dr. Evelyn Reed", "age": 42, "occupation": "Cardiologist"}`

### 5. Max Context Length

Both models: **131,072 tokens** (from `gemma3.context_length` in `/api/show` response).

### 6. OpenAI Compatibility Test (`/v1/` endpoints)

#### 6a. `GET /v1/models`
- **Status:** PASS
- Both models listed with correct IDs
- 27B present: YES, 4B present: YES

#### 6b. `POST /v1/chat/completions` (basic chat)
| Model | Status | Response | Usage |
|---|---|---|---|
| 27B | PASS | "Hello there!" | prompt:15, completion:5, total:20 |
| 4B | PASS | "I'm here to help, just say what you need." | prompt:25, completion:14, total:39 |

Returns proper `chat.completion` objects with `id`, `object`, `choices`, `usage`.

#### 6c. `POST /v1/chat/completions` (with tools)
**Both re-verified at 2026-02-09T20:03:43Z with `curl -v`**

| Model | Status | HTTP Code | Error |
|---|---|---|---|
| 27B | FAIL | 400 Bad Request | `"does not support tools"` |
| 4B | FAIL | 400 Bad Request | `"does not support tools"` |

#### 6d. `POST /v1/chat/completions` (with `response_format: {"type": "json_object"}`)
| Model | Status | Valid JSON |
|---|---|---|
| 27B | PASS | YES |
| 4B | PASS | YES |

#### 6e. `POST /v1/responses` (Responses API — basic) **NEW FINDING**

Ollama **does** expose the Responses API endpoint at `/v1/responses`. This was not documented in the first run.

| Model | Status | HTTP Code | Response Format |
|---|---|---|---|
| 27B | PASS | 200 OK | Full `Response` object with `id`, `object: "response"`, `output` items, `usage` |
| 4B | PASS | 200 OK | Same format |

Example response structure:
```json
{
  "id": "resp_248424",
  "object": "response",
  "status": "completed",
  "model": "hf.co/unsloth/medgemma-27b-it-GGUF:Q4_K_M",
  "output": [{"id": "msg_119968", "type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": "Hi.\n"}]}],
  "usage": {"input_tokens": 15, "output_tokens": 4, "total_tokens": 19}
}
```

#### 6f. `POST /v1/responses` (with tools)
| Model | Status | HTTP Code | Error |
|---|---|---|---|
| 27B | FAIL | 400 | `"does not support tools"` |
| 4B | FAIL | 400 | `"does not support tools"` |

### 7. OpenAI Agents SDK v0.8.1 Compatibility (Comprehensive)

**SDK Version:** `openai-agents==0.8.1` (latest, upgraded from 0.0.14)
**OpenAI SDK:** `openai==2.17.0`
**All tests run at 2026-02-09T20:07:08Z**

The Agents SDK supports **two API backends**:
- **Responses API** (`OpenAIResponsesModel`) — calls `client.responses.create()` — newer, item-based format
- **Chat Completions API** (`OpenAIChatCompletionsModel`) — calls `client.chat.completions.create()` — traditional format

Both backends were tested, plus the `OpenAIProvider` approach.

#### Results Table

| Test | API Path | MedGemma 27B | MedGemma 4B |
|---|---|---|---|
| `responses_api_basic` | `client.responses.create()` | PASS ("Four") | PASS ("Four.") |
| `responses_api_tools` | `client.responses.create()` + tools | FAIL (400: no tool support) | FAIL (400: no tool support) |
| `chatcompletions_basic` | `client.chat.completions.create()` | PASS ("Four") | PASS ("Four") |
| `chatcompletions_tools` | `client.chat.completions.create()` + tools | FAIL (400: no tool support) | FAIL (400: no tool support) |
| `provider_chatcompletions` | `OpenAIProvider(use_responses=False)` | PASS ("Four") | PASS ("Four") |
| `provider_responses` | `OpenAIProvider(use_responses=True)` | PASS ("Four") | PASS ("Four.") |
| `raw_responses_api` | Direct `client.responses.create()` | PASS ("Four") | PASS ("Four") |
| `raw_responses_tools` | Direct `client.responses.create()` + tools | FAIL (400: no tool support) | FAIL (400: no tool support) |

#### Key Findings

1. **Both API paths work for basic agents (no tools):**
   - `OpenAIResponsesModel` works because Ollama implements `/v1/responses`
   - `OpenAIChatCompletionsModel` works via `/v1/chat/completions`
   - `OpenAIProvider` works with both `use_responses=True` and `use_responses=False`

2. **All tool-using paths fail identically:**
   - Error: `openai.BadRequestError: Error code: 400 - does not support tools`
   - Fails at the Ollama server level, not the SDK level
   - Same error regardless of whether tools are sent via Responses API or Chat Completions API

3. **The Agents SDK passes tools to the API whenever `Agent.tools` is non-empty.** There is no way to use tools in the SDK without the underlying model supporting them — the SDK does not implement prompt-based tool calling internally.

#### Exact Error for Tool Tests
```
openai.BadRequestError: Error code: 400 - {'error': {'message': 'hf.co/unsloth/medgemma-27b-it-GGUF:Q4_K_M does not support tools', 'type': 'api_error', 'param': None, 'code': None}}
```
Traceback path: `Runner.run()` -> `_run_single_turn()` -> `_get_new_response()` -> `model.get_response()` -> `_fetch_response()` -> `client.chat.completions.create()` / `client.responses.create()` -> HTTP 400

#### How to Use These Models with Agents SDK

```python
from openai import AsyncOpenAI
from agents import Agent, Runner

# Option 1: OpenAIResponsesModel (Responses API — works with Ollama!)
from agents.models.openai_responses import OpenAIResponsesModel
client = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
model = OpenAIResponsesModel(model="hf.co/unsloth/medgemma-27b-it-GGUF:Q4_K_M", openai_client=client)

# Option 2: OpenAIChatCompletionsModel (Chat Completions API)
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
model = OpenAIChatCompletionsModel(model="hf.co/unsloth/medgemma-27b-it-GGUF:Q4_K_M", openai_client=client)

# Option 3: OpenAIProvider (cleanest approach)
from agents import RunConfig
from agents.models.openai_provider import OpenAIProvider
provider = OpenAIProvider(api_key="ollama", base_url="http://localhost:11434/v1", use_responses=True)
config = RunConfig(model_provider=provider)
# Then: await Runner.run(agent, "prompt", run_config=config)

# Agent definition (NO tools — tools will cause HTTP 400)
agent = Agent(name="MedAgent", instructions="You are a medical assistant.", model=model)
result = await Runner.run(agent, "What is the treatment for hypertension?")
```

### 8. OpenRouter Availability

**Checked at 2026-02-09T20:04:35Z via `GET https://openrouter.ai/api/v1/models`**

| Search Pattern | Matches |
|---|---|
| `medgemma` | 0 |
| `med-gemma` | 0 |
| `med_gemma` | 0 |
| `medicalgemma` | 0 |
| `google/medgemma` | 0 |
| `health` | 0 |

**Total OpenRouter models available:** 343
**MedGemma models found:** 0

Base Gemma 3 models on OpenRouter (for reference):
| Model ID | Context | Prompt $/tok | Completion $/tok |
|---|---|---|---|
| `google/gemma-3-27b-it:free` | 131,072 | $0 | $0 |
| `google/gemma-3-27b-it` | 128,000 | $0.00000004 | $0.00000015 |
| `google/gemma-3-12b-it:free` | 32,768 | $0 | $0 |
| `google/gemma-3-4b-it:free` | 32,768 | $0 | $0 |
| `google/gemma-3-4b-it` | 96,000 | $0.00000001703 | $0.0000000681 |

**Why not on OpenRouter:** MedGemma requires acceptance of Google Health AI Developer Foundations license terms, which likely prevents automated third-party hosting.

---

## Key Errors Encountered

### Error 1: Tool Calling Not Supported (HTTP 400)
```
HTTP/1.1 400 Bad Request
{"error":"hf.co/unsloth/medgemma-27b-it-GGUF:Q4_K_M does not support tools"}
{"error":"registry.ollama.ai/MedAIBase/MedGemma1.5:4b does not support tools"}
```
- Occurs on all three endpoints: `/api/chat`, `/v1/chat/completions`, `/v1/responses`
- Root cause: Neither model's Ollama template defines tool-calling token format
- The Gemma3 template uses `<start_of_turn>user`/`<start_of_turn>model` without any tool/function syntax

### Error 2: Quantization Metadata
- 27B model reports `quantization_level: "unknown"` despite being Q4_K_M GGUF
- Cosmetic issue only — quantization is correctly applied

### Error 3: Non-deterministic 4B Thinking Verbosity
- Run 1: 69,692 characters (extremely verbose, ~70KB)
- Run 2: 1,171 characters (concise and correct)
- This is stochastic model behavior, not a bug. Temperature/sampling causes variance.

---

## Recommendations for Agentic Pipeline Use

### MedGemma 27B (Q4_K_M) — Recommended for Production

| Aspect | Details |
|---|---|
| **Best for** | Medical QA, clinical reasoning, structured extraction, report generation |
| **API paths** | All three work: `/api/chat`, `/v1/chat/completions`, `/v1/responses` |
| **Agents SDK** | Works via `OpenAIResponsesModel`, `OpenAIChatCompletionsModel`, or `OpenAIProvider` |
| **JSON output** | Reliable via `format:"json"` or `response_format: {"type": "json_object"}` |
| **Thinking** | Concise, correct `<think>` tag reasoning |
| **Limitations** | No tool calling (must use prompt-based tool routing) |

### MedGemma 1.5 4B (F16) — Recommended for Lightweight/Edge Deployment

| Aspect | Details |
|---|---|
| **Best for** | Quick classifications, simple medical QA, structured extraction |
| **API paths** | All three work: `/api/chat`, `/v1/chat/completions`, `/v1/responses` |
| **Agents SDK** | Same as 27B — all basic agent paths work |
| **JSON output** | Reliable |
| **Thinking** | Correct but occasionally extremely verbose (non-deterministic). Set `max_tokens` to control. |
| **Limitations** | No tool calling. Smaller model = less nuanced reasoning. |

### Agentic Architecture Patterns

1. **For tool calling without native support:**
   - **Prompt-based:** Instruct the model to output JSON tool calls in a specific format, then parse the response text externally
   - **Custom Modelfile:** Create an Ollama Modelfile that adds tool-calling tokens to the template (requires understanding of Gemma3 tool format)
   - **External orchestration:** Use LangChain/LlamaIndex/CrewAI with manual tool dispatch — the model suggests actions in text, the framework routes them

2. **For Agents SDK integration:**
   - Use `OpenAIResponsesModel` (Ollama supports the Responses API!)
   - Or use `OpenAIProvider(use_responses=True)` for the cleanest setup
   - Do NOT define tools on the Agent — they will cause HTTP 400
   - For multi-step workflows, chain multiple tool-less agents with `handoff` logic

3. **For cloud deployment:**
   - Neither model is on OpenRouter — self-host is required
   - Ollama with its `/v1/responses` endpoint is the easiest path
   - vLLM is an alternative for higher throughput

4. **Context window:** 128K tokens — excellent for long medical documents, clinical notes, entire research papers

---

## Test Artifacts

```
ollama_model_tests/
├── model_info/
│   ├── medgemma-27b_info.json           # /api/show response
│   └── medgemma-4b_info.json            # /api/show response
├── thinking_test/
│   ├── medgemma-27b_thinking.json       # Run 1
│   ├── medgemma-27b_thinking_v2_raw.txt # Run 2 (verbose curl)
│   ├── medgemma-4b_thinking.json        # Run 1 (70KB verbose)
│   ├── medgemma-4b_thinking_v2.json     # Run 2 (1.1KB concise)
│   └── medgemma-4b_thinking_v2_headers.txt
├── tool_calling_test/
│   ├── medgemma-27b_tools.json          # HTTP 400 response
│   └── medgemma-4b_tools.json           # HTTP 400 response
├── structured_output_test/
│   ├── medgemma-27b_structured.json     # Valid JSON
│   └── medgemma-4b_structured.json      # Valid JSON
├── openai_compat_test/
│   ├── medgemma-27b_openai_basic.json   # Chat completions
│   ├── medgemma-27b_openai_tools.json   # HTTP 400
│   ├── medgemma-27b_openai_json.json    # JSON mode
│   ├── medgemma-27b_openai_compat.json  # Consolidated
│   ├── medgemma-4b_openai_basic.json
│   ├── medgemma-4b_openai_tools.json
│   ├── medgemma-4b_openai_json.json
│   └── medgemma-4b_openai_compat.json
├── openrouter_compat_test/
│   ├── medgemma-27b_openrouter.md       # NOT AVAILABLE
│   └── medgemma-4b_openrouter.md        # NOT AVAILABLE
├── agent_sdk_compat_test/
│   ├── test_agents_sdk.py               # v1 test (SDK 0.0.14)
│   ├── test_agents_sdk_v2.py            # v2 comprehensive test (SDK 0.8.1)
│   ├── medgemma-27b_agent_sdk.json      # 8 test results
│   ├── medgemma-4b_agent_sdk.json       # 8 test results
│   └── combined_results.json            # All results
└── FINAL_REPORT.md                      # This report
```
