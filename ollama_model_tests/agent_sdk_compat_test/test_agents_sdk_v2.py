"""
Comprehensive OpenAI Agents SDK v0.8.1 Compatibility Test
Tests both Responses API and Chat Completions API paths against Ollama MedGemma models.
"""
import json
import asyncio
import traceback
import sys

print(f"Python: {sys.version}")

import agents
print(f"openai-agents version: {agents.__version__}")

import openai
print(f"openai SDK version: {openai.__version__}")

MODELS = [
    ("hf.co/unsloth/medgemma-27b-it-GGUF:Q4_K_M", "medgemma-27b"),
    ("MedAIBase/MedGemma1.5:4b", "medgemma-4b"),
]

BASE_URL = "http://localhost:11434/v1"
API_KEY = "ollama"

all_results = {}


async def test_responses_api_basic(model_id):
    """Test 1: Agent using Responses API (OpenAIResponsesModel) - basic prompt, no tools."""
    try:
        from openai import AsyncOpenAI
        from agents import Agent, Runner
        from agents.models.openai_responses import OpenAIResponsesModel

        client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)
        model = OpenAIResponsesModel(model=model_id, openai_client=client)

        agent = Agent(
            name="ResponsesBasicAgent",
            instructions="You are a helpful assistant. Be extremely concise.",
            model=model,
        )

        result = await Runner.run(agent, "What is 2+2? Answer in one word.")
        return {
            "status": "PASS",
            "error": None,
            "output": str(result.final_output)[:500],
            "api": "responses",
        }
    except Exception as e:
        return {
            "status": "FAIL",
            "error": str(e),
            "traceback": traceback.format_exc(),
            "api": "responses",
        }


async def test_responses_api_with_tools(model_id):
    """Test 2: Agent using Responses API with tools."""
    try:
        from openai import AsyncOpenAI
        from agents import Agent, Runner, function_tool
        from agents.models.openai_responses import OpenAIResponsesModel

        client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)
        model = OpenAIResponsesModel(model=model_id, openai_client=client)

        @function_tool
        def get_weather(city: str) -> str:
            """Get the current weather for a city."""
            return f"The weather in {city} is sunny, 22C"

        agent = Agent(
            name="ResponsesToolAgent",
            instructions="You are a weather assistant. Use the get_weather tool.",
            model=model,
            tools=[get_weather],
        )

        result = await Runner.run(agent, "What is the weather in Tokyo?")
        return {
            "status": "PASS",
            "error": None,
            "output": str(result.final_output)[:500],
            "api": "responses",
        }
    except Exception as e:
        return {
            "status": "FAIL",
            "error": str(e),
            "traceback": traceback.format_exc(),
            "api": "responses",
        }


async def test_chatcompletions_basic(model_id):
    """Test 3: Agent using Chat Completions API (OpenAIChatCompletionsModel) - basic prompt."""
    try:
        from openai import AsyncOpenAI
        from agents import Agent, Runner
        from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel

        client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)
        model = OpenAIChatCompletionsModel(model=model_id, openai_client=client)

        agent = Agent(
            name="ChatBasicAgent",
            instructions="You are a helpful assistant. Be extremely concise.",
            model=model,
        )

        result = await Runner.run(agent, "What is 2+2? Answer in one word.")
        return {
            "status": "PASS",
            "error": None,
            "output": str(result.final_output)[:500],
            "api": "chat_completions",
        }
    except Exception as e:
        return {
            "status": "FAIL",
            "error": str(e),
            "traceback": traceback.format_exc(),
            "api": "chat_completions",
        }


async def test_chatcompletions_with_tools(model_id):
    """Test 4: Agent using Chat Completions API with tools."""
    try:
        from openai import AsyncOpenAI
        from agents import Agent, Runner, function_tool
        from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel

        client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)
        model = OpenAIChatCompletionsModel(model=model_id, openai_client=client)

        @function_tool
        def get_weather(city: str) -> str:
            """Get the current weather for a city."""
            return f"The weather in {city} is sunny, 22C"

        agent = Agent(
            name="ChatToolAgent",
            instructions="You are a weather assistant. Use the get_weather tool.",
            model=model,
            tools=[get_weather],
        )

        result = await Runner.run(agent, "What is the weather in Tokyo?")
        return {
            "status": "PASS",
            "error": None,
            "output": str(result.final_output)[:500],
            "api": "chat_completions",
        }
    except Exception as e:
        return {
            "status": "FAIL",
            "error": str(e),
            "traceback": traceback.format_exc(),
            "api": "chat_completions",
        }


async def test_provider_approach(model_id):
    """Test 5: Using OpenAIProvider with use_responses=False."""
    try:
        from agents import Agent, Runner, RunConfig
        from agents.models.openai_provider import OpenAIProvider

        provider = OpenAIProvider(
            api_key=API_KEY,
            base_url=BASE_URL,
            use_responses=False,
        )
        config = RunConfig(model_provider=provider)

        agent = Agent(
            name="ProviderAgent",
            instructions="You are a helpful assistant. Be extremely concise.",
            model=model_id,
        )

        result = await Runner.run(agent, "What is 2+2? Answer in one word.", run_config=config)
        return {
            "status": "PASS",
            "error": None,
            "output": str(result.final_output)[:500],
            "api": "provider_chat_completions",
        }
    except Exception as e:
        return {
            "status": "FAIL",
            "error": str(e),
            "traceback": traceback.format_exc(),
            "api": "provider_chat_completions",
        }


async def test_provider_responses(model_id):
    """Test 6: Using OpenAIProvider with use_responses=True (Responses API)."""
    try:
        from agents import Agent, Runner, RunConfig
        from agents.models.openai_provider import OpenAIProvider

        provider = OpenAIProvider(
            api_key=API_KEY,
            base_url=BASE_URL,
            use_responses=True,
        )
        config = RunConfig(model_provider=provider)

        agent = Agent(
            name="ProviderResponsesAgent",
            instructions="You are a helpful assistant. Be extremely concise.",
            model=model_id,
        )

        result = await Runner.run(agent, "What is 2+2? Answer in one word.", run_config=config)
        return {
            "status": "PASS",
            "error": None,
            "output": str(result.final_output)[:500],
            "api": "provider_responses",
        }
    except Exception as e:
        return {
            "status": "FAIL",
            "error": str(e),
            "traceback": traceback.format_exc(),
            "api": "provider_responses",
        }


async def test_raw_responses_api(model_id):
    """Test 7: Direct openai SDK client.responses.create() call."""
    try:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)
        response = await client.responses.create(
            model=model_id,
            input="What is 2+2? Answer in one word.",
        )
        output_text = ""
        for item in response.output:
            if hasattr(item, 'content'):
                for c in item.content:
                    if hasattr(c, 'text'):
                        output_text += c.text
        return {
            "status": "PASS",
            "error": None,
            "output": output_text[:500],
            "response_id": response.id,
            "response_status": response.status,
            "usage": {
                "input_tokens": response.usage.input_tokens if response.usage else None,
                "output_tokens": response.usage.output_tokens if response.usage else None,
            },
            "api": "raw_responses",
        }
    except Exception as e:
        return {
            "status": "FAIL",
            "error": str(e),
            "traceback": traceback.format_exc(),
            "api": "raw_responses",
        }


async def test_raw_responses_with_tools(model_id):
    """Test 8: Direct openai SDK client.responses.create() with tools."""
    try:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)
        response = await client.responses.create(
            model=model_id,
            input="What is the weather in Tokyo?",
            tools=[{
                "type": "function",
                "name": "get_weather",
                "description": "Get the current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "The city name"}
                    },
                    "required": ["city"]
                }
            }],
        )
        output_items = []
        for item in response.output:
            output_items.append({"type": item.type, "id": item.id})
        return {
            "status": "PASS",
            "error": None,
            "output_items": output_items,
            "api": "raw_responses_tools",
        }
    except Exception as e:
        return {
            "status": "FAIL",
            "error": str(e),
            "traceback": traceback.format_exc(),
            "api": "raw_responses_tools",
        }


TESTS = [
    ("responses_api_basic", test_responses_api_basic),
    ("responses_api_tools", test_responses_api_with_tools),
    ("chatcompletions_basic", test_chatcompletions_basic),
    ("chatcompletions_tools", test_chatcompletions_with_tools),
    ("provider_chatcompletions", test_provider_approach),
    ("provider_responses", test_provider_responses),
    ("raw_responses_api", test_raw_responses_api),
    ("raw_responses_tools", test_raw_responses_with_tools),
]


async def main():
    for model_id, short_name in MODELS:
        print(f"\n{'='*60}")
        print(f"MODEL: {short_name} ({model_id})")
        print(f"{'='*60}")

        model_results = {"model": model_id, "sdk_version": agents.__version__}

        for test_name, test_fn in TESTS:
            print(f"\n  [{test_name}] Running...", end=" ", flush=True)
            result = await test_fn(model_id)
            model_results[test_name] = result
            status = result["status"]
            print(f"{status}")
            if result.get("output"):
                print(f"    Output: {str(result.get('output', ''))[:200]}")
            if result.get("error"):
                print(f"    Error: {result['error'][:300]}")

        # Save results
        out_path = f"/Users/ali/Downloads/Research 2026/kaggle_challenge/ollama_model_tests/agent_sdk_compat_test/{short_name}_agent_sdk.json"
        with open(out_path, "w") as f:
            json.dump(model_results, f, indent=2, default=str)
        print(f"\n  -> Saved to {out_path}")

        all_results[short_name] = model_results

    # Save combined results
    combined_path = "/Users/ali/Downloads/Research 2026/kaggle_challenge/ollama_model_tests/agent_sdk_compat_test/combined_results.json"
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n\nCombined results saved to {combined_path}")


asyncio.run(main())
