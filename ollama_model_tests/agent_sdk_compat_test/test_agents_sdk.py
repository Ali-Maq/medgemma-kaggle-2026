import json
import asyncio
import traceback

results = {}

MODELS = [
    ("hf.co/unsloth/medgemma-27b-it-GGUF:Q4_K_M", "medgemma-27b"),
    ("MedAIBase/MedGemma1.5:4b", "medgemma-4b"),
]

async def test_model(model_id, short_name):
    model_results = {
        "model": model_id,
        "basic_agent": {"status": "not_tested", "error": None, "output": None},
        "tool_agent": {"status": "not_tested", "error": None, "output": None},
    }

    # Test 1: Basic Agent
    try:
        from openai import AsyncOpenAI
        from agents import Agent, Runner, ModelSettings, OpenAIChatCompletionsModel

        client = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
        model = OpenAIChatCompletionsModel(model=model_id, openai_client=client)

        agent = Agent(
            name="TestAgent",
            instructions="You are a helpful assistant. Be concise.",
            model=model,
        )

        result = await Runner.run(agent, "What is 2+2? Answer in one word.")
        model_results["basic_agent"] = {
            "status": "PASS",
            "error": None,
            "output": str(result.final_output)[:500],
        }
    except Exception as e:
        model_results["basic_agent"] = {
            "status": "FAIL",
            "error": str(e),
            "traceback": traceback.format_exc(),
        }

    # Test 2: Agent with tool
    try:
        from agents import Agent, Runner, OpenAIChatCompletionsModel, function_tool

        client = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
        model = OpenAIChatCompletionsModel(model=model_id, openai_client=client)

        @function_tool
        def get_weather(city: str) -> str:
            """Get the current weather for a city."""
            return f"The weather in {city} is sunny, 22°C"

        agent = Agent(
            name="WeatherAgent",
            instructions="You are a weather assistant. Use the get_weather tool to answer weather questions.",
            model=model,
            tools=[get_weather],
        )

        result = await Runner.run(agent, "What is the weather in Tokyo?")
        model_results["tool_agent"] = {
            "status": "PASS",
            "error": None,
            "output": str(result.final_output)[:500],
        }
    except Exception as e:
        model_results["tool_agent"] = {
            "status": "FAIL",
            "error": str(e),
            "traceback": traceback.format_exc(),
        }

    return model_results

async def main():
    for model_id, short_name in MODELS:
        print(f"\n=== Testing {short_name} ({model_id}) ===")
        result = await test_model(model_id, short_name)
        results[short_name] = result

        # Save individual results
        out_path = f"/Users/ali/Downloads/Research 2026/kaggle_challenge/ollama_model_tests/agent_sdk_compat_test/{short_name}_agent_sdk.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"  Basic Agent: {result['basic_agent']['status']}")
        print(f"  Tool Agent: {result['tool_agent']['status']}")
        if result['basic_agent'].get('error'):
            print(f"    Basic Error: {result['basic_agent']['error'][:200]}")
        if result['tool_agent'].get('error'):
            print(f"    Tool Error: {result['tool_agent']['error'][:200]}")

asyncio.run(main())
