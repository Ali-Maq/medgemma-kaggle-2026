# Native Ollama Tool Calling for MedGemma — Investigation Report

**Date**: 2026-02-09
**Conclusion**: **Will NOT work.** The Modelfile approach cannot enable reliable native tool calling for MedGemma models.

---

## Investigation Summary

### The Question
Can we create a custom Ollama Modelfile with tool-calling template tokens to enable native Ollama tool support for MedGemma?

### The Answer: NO — and here's exactly why

---

## How Ollama Determines Tool Support

Investigated by reading the actual Ollama source code (cloned from `github.com/ollama/ollama`).

### Capability Check (`server/images.go:75-141`)

When you pass `tools` to `/api/chat`, Ollama adds `CapabilityTools` to required capabilities:

```go
// server/routes.go:2099-2101
caps := []model.Capability{model.CapabilityCompletion}
if len(req.Tools) > 0 {
    caps = append(caps, model.CapabilityTools)
}
```

Tool support is granted if **either** condition is true (`server/images.go:113`):

```go
if slices.Contains(v, "tools") || (builtinParser != nil && builtinParser.HasToolSupport()) {
    capabilities = append(capabilities, model.CapabilityTools)
}
```

1. **Template references `.Tools`** — the template variables contain "tools"
2. **Model has a built-in parser** with `HasToolSupport() = true` — set via `Config.Parser`

If neither is true → HTTP 400 `"does not support tools"`

### The FunctionGemma Parser (`model/parsers/functiongemma.go`)

Ollama has a built-in `functiongemma` parser registered at name `"functiongemma"`:

- **Expects** model output format: `<start_function_call>call:function_name{key:value}<end_function_call>`
- **Has** `HasToolSupport() = true`
- **Paired with** `FunctionGemmaRenderer` (`model/renderers/functiongemma.go`) that formats tool declarations with `<start_function_declaration>` tags

### The PARSER Modelfile Command

Ollama supports `PARSER <name>` as a valid Modelfile command (`parser/parser.go:106`):

```
FROM mymodel
PARSER functiongemma
RENDERER functiongemma
```

---

## What We Tested

### Test 1: Official gemma3:4b tool support
```
gemma3:4b → HTTP 400 "does not support tools"
```
**Finding**: Official gemma3 does NOT support native Ollama tools either. Its template has no `.Tools` and no parser is configured.

### Test 2: Custom Modelfile with PARSER + RENDERER
```
FROM gemma3:4b
PARSER functiongemma
RENDERER functiongemma
```
**Result**: HTTP 200 — Ollama accepts the tools. But the model outputs:
```
```tool_code
get_weather({city: "Tokyo"})
```
```
Instead of the expected:
```
<start_function_call>call:get_weather{city:Tokyo}<end_function_call>
```
**Tool calls in response**: `[]` (empty — parser can't detect them)

### Test 3: MedGemma 27B with PARSER + RENDERER
Same result. HTTP 200 but model outputs:
```
```tool_code
{"call": "get_weather", "parameters": {"city": "Tokyo"}}
```
```
**Tool calls in response**: `[]` (empty)

---

## Root Cause

MedGemma models (both 27B and 4B) were fine-tuned on Google's **`tool_code`/`tool_output` markdown block format**:

```
```tool_code
function_name(arg1="value1", arg2="value2")
```
```

Ollama's `FunctionGemmaParser` expects a **different format** — the `<start_function_call>` tag format:

```
<start_function_call>call:function_name{arg1:value1,arg2:value2}<end_function_call>
```

These are **two different tool-calling conventions**. The models output one, the parser expects the other. There is no Modelfile command that can bridge this gap — you cannot register a custom parser via Modelfile.

---

## All Available Ollama Built-in Parsers

From `model/parsers/parsers.go`:

| Parser Name | Format Expected | Tool Support |
|---|---|---|
| `functiongemma` | `<start_function_call>call:name{args}<end_function_call>` | Yes |
| `deepseek3` | DeepSeek-specific format | Yes |
| `qwen3-coder` | Qwen3 format | Yes |
| `qwen3vl` | Qwen3 VL format | Yes |
| `ministral` | Ministral format | Yes |
| `cogito` | Cogito format | Yes |
| `glm-4.6` | GLM format | Yes |
| `lfm2` | LFM2 format | Yes |
| `nemotron-3-nano` | Nemotron format | Yes |
| `olmo3` | OLMo3 format | Yes |
| `olmo3-think` | OLMo3 think format | No |
| `passthrough` | None | No |

**None of these parsers handle the `tool_code`/`tool_output` markdown block format.**

---

## What DOES Work: Prompt-Based Tool Calling

The `gemma_tool_calling.py` script we built works perfectly:

- **27B model**: 4/4 tests passed (weather, BMI, drug interaction, no-tool refusal)
- **4B model**: 2/4 tests passed (struggles with code generation)

This is the approach **Google themselves recommend** in their official Gemma 3 function calling notebook.

### How it works:
1. Tool definitions embedded in system prompt as Python docstrings
2. Model outputs `tool_code` blocks when it wants to call a function
3. Client-side code extracts and executes the tool_code
4. Result sent back as `tool_output` block
5. Model generates final response

---

## Recommendations

1. **Use the prompt-based tool calling** — it's working, it's Google's recommended approach, and MedGemma 27B handles it well
2. **Do NOT waste time on custom Modelfiles** — the format mismatch is fundamental and cannot be fixed via Modelfile configuration
3. **For OpenAI Agents SDK integration** — wrap the prompt-based tool calling in a custom model adapter that handles the `tool_code`/`tool_output` protocol
4. **Watch for Ollama updates** — Ollama could add a `tool_code` parser in the future, or Google could release MedGemma variants trained on the `<start_function_call>` format
