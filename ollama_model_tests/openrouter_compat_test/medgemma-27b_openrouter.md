# OpenRouter Compatibility Check: MedGemma 27B

## Status: NOT AVAILABLE

**Model searched for:** MedGemma 27B (hf.co/unsloth/medgemma-27b-it-GGUF:Q4_K_M)
**Date checked:** 2026-02-09
**Method:** OpenRouter API query (`GET https://openrouter.ai/api/v1/models`) + web search

## Findings

- Queried OpenRouter's `/api/v1/models` endpoint (343 total models available)
- Searched for any model containing "medgemma" in ID or name
- **Result: 0 MedGemma models found on OpenRouter**

## Available Gemma Models on OpenRouter (for reference)

The base Gemma 3 family IS available:
- `google/gemma-3n-e2b-it:free`
- `google/gemma-3n-e4b-it:free`
- `google/gemma-3n-e4b-it`
- `google/gemma-3-4b-it:free`
- `google/gemma-3-4b-it`
- Plus 6 more Gemma variants

## Alternative Access Points for MedGemma

1. **Hugging Face**: `google/medgemma-27b-text-it` (requires license agreement)
2. **Google Cloud Vertex AI**: Model Garden deployment
3. **Self-hosted**: Via Ollama, vLLM, or Docker/FastAPI

## Conclusion

MedGemma 27B is NOT available on OpenRouter. To use it via API, self-hosting (e.g., via Ollama with OpenAI-compatible endpoint) is the primary option.
