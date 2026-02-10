"""
Gemma 3 / MedGemma prompt-based tool calling via Ollama.

Implements the tool_code/tool_output pattern from Google's official
Gemma 3 function calling notebook, adapted for Ollama's chat API.

Since MedGemma's Ollama template lacks native tool tokens, we embed
tool definitions in the system prompt and parse tool_code blocks
from the model's text output.

Requires: Python 3.13+, requests
"""

import json
import re
import io
import inspect
import requests
from contextlib import redirect_stdout
from typing import Callable

OLLAMA_URL = "http://localhost:11434"

# ── Tool Registry ──────────────────────────────────────────────

TOOL_REGISTRY: dict[str, Callable] = {}


def register_tool(func: Callable) -> Callable:
    """Register a function as an available tool."""
    TOOL_REGISTRY[func.__name__] = func
    return func


def get_tool_descriptions() -> str:
    """Generate Python docstring descriptions for all registered tools."""
    lines = []
    for name, func in TOOL_REGISTRY.items():
        source = inspect.getsource(func)
        # Remove the @register_tool decorator line
        source_lines = [l for l in source.split('\n') if '@register_tool' not in l]
        lines.append('\n'.join(source_lines))
    return '\n\n'.join(lines)


# ── Define Tools ───────────────────────────────────────────────

@register_tool
def get_weather(city: str) -> str:
    """
    Get the current weather for a city.

    Args:
        city: The city name
    """
    weather_data = {
        "Tokyo": "Sunny, 15°C, Humidity 45%",
        "London": "Cloudy, 8°C, Humidity 80%",
        "New York": "Partly cloudy, 12°C, Humidity 55%",
    }
    return weather_data.get(city, f"Weather data not available for {city}")


@register_tool
def calculate_bmi(weight_kg: float, height_m: float) -> str:
    """
    Calculate Body Mass Index (BMI) given weight and height.

    Args:
        weight_kg: Weight in kilograms
        height_m: Height in meters
    """
    bmi = weight_kg / (height_m ** 2)
    category = (
        "Underweight" if bmi < 18.5
        else "Normal weight" if bmi < 25
        else "Overweight" if bmi < 30
        else "Obese"
    )
    return f"BMI: {bmi:.1f} ({category})"


@register_tool
def drug_interaction_check(drug_a: str, drug_b: str) -> str:
    """
    Check for known interactions between two drugs.

    Args:
        drug_a: First drug name
        drug_b: Second drug name
    """
    interactions = {
        ("warfarin", "aspirin"): "HIGH RISK: Increased bleeding risk. Concurrent use requires close INR monitoring.",
        ("metformin", "contrast dye"): "MODERATE RISK: Hold metformin 48h before/after contrast. Risk of lactic acidosis.",
        ("lisinopril", "potassium"): "MODERATE RISK: Risk of hyperkalemia. Monitor serum potassium levels.",
    }
    key = (drug_a.lower(), drug_b.lower())
    reverse_key = (drug_b.lower(), drug_a.lower())
    result = interactions.get(key) or interactions.get(reverse_key)
    return result or f"No known major interactions between {drug_a} and {drug_b}."


# ── System Prompt Builder ──────────────────────────────────────

def build_system_prompt(custom_instructions: str = "") -> str:
    """Build the system prompt with tool definitions embedded."""
    tool_desc = get_tool_descriptions()
    base = f"""You are a helpful medical assistant with access to tools.
At each turn, if you decide to invoke any of the function(s), it should be wrapped with ```tool_code```.
The python methods described below are imported and available. You can only use defined methods.
The generated code should be readable and efficient.
The response to a method will be wrapped in ```tool_output``` — use it to generate a helpful, friendly response.
When using a ```tool_code``` block, think step by step about why and how it should be used.

The following Python methods are available:
```python
{tool_desc}
```"""
    if custom_instructions:
        base = custom_instructions + "\n\n" + base
    return base


# ── Tool Code Extractor & Executor ────────────────────────────

def extract_and_execute_tool_calls(response_text: str) -> str | None:
    """
    Extract tool_code blocks from model response, execute them,
    and return the result wrapped in tool_output format.
    """
    pattern = r"```tool_code\s*(.*?)\s*```"
    match = re.search(pattern, response_text, re.DOTALL)
    if not match:
        return None

    code = match.group(1).strip()
    print(f"  [TOOL CALL] Extracted code: {code}")

    namespace = dict(TOOL_REGISTRY)
    try:
        f = io.StringIO()
        with redirect_stdout(f):
            result = eval(code, namespace)
        output = f.getvalue()
        final_result = result if output == '' else output
        print(f"  [TOOL RESULT] {final_result}")
        return f"```tool_output\n{final_result}\n```"
    except Exception as e:
        error_msg = f"Error executing tool: {e}"
        print(f"  [TOOL ERROR] {error_msg}")
        return f"```tool_output\n{error_msg}\n```"


# ── Chat with Ollama ──────────────────────────────────────────

def chat_ollama(model: str, messages: list, **kwargs) -> dict:
    """Send a chat request to Ollama (no tools param — all in prompt)."""
    payload = {"model": model, "stream": False, "messages": messages, **kwargs}
    resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload)
    resp.raise_for_status()
    return resp.json()


def run_agent(
    model: str,
    user_query: str,
    max_rounds: int = 3,
    verbose: bool = True,
) -> str:
    """
    Run a full agent loop with prompt-based tool calling.

    1. Send user query with tool definitions in system prompt
    2. If model outputs tool_code, execute it and send tool_output back
    3. Repeat until model gives a final text answer or max_rounds hit
    """
    system_prompt = build_system_prompt()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query},
    ]

    for round_num in range(1, max_rounds + 1):
        if verbose:
            print(f"\n── Round {round_num} ──")

        response = chat_ollama(model, messages)
        assistant_content = response["message"]["content"]

        if verbose:
            # Truncate very long thinking blocks for readability
            display = assistant_content[:500]
            if len(assistant_content) > 500:
                display += f"... [{len(assistant_content)} chars total]"
            print(f"  [MODEL] {display}")

        tool_output = extract_and_execute_tool_calls(assistant_content)

        if tool_output is None:
            if verbose:
                print(f"\n  [FINAL ANSWER] (no tool call detected)")
            return assistant_content

        # Tool was called — send result back
        messages.append({"role": "assistant", "content": assistant_content})
        messages.append({"role": "user", "content": f"Results:\n{tool_output}"})

    return assistant_content


# ── Main ──────────────────────────────────────────────────────

if __name__ == "__main__":
    MODELS = [
        ("hf.co/unsloth/medgemma-27b-it-GGUF:Q4_K_M", "MedGemma 27B"),
        ("MedAIBase/MedGemma1.5:4b", "MedGemma 4B"),
    ]

    TEST_QUERIES = [
        "What is the weather in Tokyo?",
        "Calculate the BMI for a person who weighs 85 kg and is 1.75 meters tall.",
        "Are there any interactions between warfarin and aspirin?",
        "What is the capital of France?",  # No tool needed
    ]

    all_results: dict[str, list] = {}

    for model_id, model_name in MODELS:
        print(f"\n{'=' * 70}")
        print(f"  MODEL: {model_name} ({model_id})")
        print(f"{'=' * 70}")

        model_results = []
        for query in TEST_QUERIES:
            print(f"\n  QUERY: {query}")
            print(f"  {'-' * 60}")
            try:
                answer = run_agent(model_id, query, max_rounds=3, verbose=True)
                model_results.append({
                    "query": query,
                    "status": "PASS",
                    "answer": answer[:1000],
                })
            except Exception as e:
                model_results.append({
                    "query": query,
                    "status": "ERROR",
                    "error": str(e),
                })
                print(f"  [ERROR] {e}")

        all_results[model_name] = model_results

    out_path = "/Users/ali/Downloads/Research 2026/kaggle_challenge/ollama_model_tests/tool_calling_test/prompt_based_tool_calling_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n\nResults saved to {out_path}")
