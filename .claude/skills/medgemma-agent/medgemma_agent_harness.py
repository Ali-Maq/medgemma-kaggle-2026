#!/usr/bin/env python3
"""
MedGemma Agent Harness — prompt-based tool calling via Ollama.

Usage:
    python3 medgemma_agent_harness.py --query "Calculate BMI for 85kg, 1.75m"
    python3 medgemma_agent_harness.py --query "Check interaction between warfarin and aspirin"
    python3 medgemma_agent_harness.py --query "What is the eGFR for creatinine 1.2, age 65, female?"
    python3 medgemma_agent_harness.py --model 4b --query "What causes hypertension?"
"""

import argparse
import io
import inspect
import json
import re
import requests
import sys
from contextlib import redirect_stdout
from typing import Callable

OLLAMA_URL = "http://localhost:11434"
MODELS = {
    "27b": "hf.co/unsloth/medgemma-27b-it-GGUF:Q4_K_M",
    "4b": "MedAIBase/MedGemma1.5:4b",
}

# ── Tool Registry ─────────────────────────────────────────────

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
        source_lines = [l for l in source.split("\n") if "@register_tool" not in l]
        lines.append("\n".join(source_lines))
    return "\n\n".join(lines)


# ── Medical Tools ─────────────────────────────────────────────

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
        ("ssri", "maoi"): "CONTRAINDICATED: Risk of serotonin syndrome. Do not combine.",
        ("ace inhibitor", "arb"): "HIGH RISK: Dual RAAS blockade increases risk of hypotension, hyperkalemia, and renal impairment.",
        ("digoxin", "amiodarone"): "HIGH RISK: Amiodarone increases digoxin levels. Reduce digoxin dose by 50%.",
        ("simvastatin", "clarithromycin"): "HIGH RISK: Increased risk of rhabdomyolysis. Avoid combination.",
    }
    key = (drug_a.lower(), drug_b.lower())
    reverse_key = (drug_b.lower(), drug_a.lower())
    result = interactions.get(key) or interactions.get(reverse_key)
    return result or f"No known major interactions between {drug_a} and {drug_b}. Consult a pharmacist for comprehensive screening."


@register_tool
def calculate_egfr(creatinine_mg_dl: float, age: int, is_female: bool) -> str:
    """
    Estimate glomerular filtration rate (eGFR) using CKD-EPI 2021 equation (race-free).

    Args:
        creatinine_mg_dl: Serum creatinine in mg/dL
        age: Patient age in years
        is_female: True if patient is female
    """
    k = 0.7 if is_female else 0.9
    alpha = -0.241 if is_female else -0.302
    scr_k = creatinine_mg_dl / k
    egfr = 142 * (min(scr_k, 1) ** alpha) * (max(scr_k, 1) ** -1.200) * (0.9938 ** age)
    if is_female:
        egfr *= 1.012
    stage = (
        "G1 - Normal" if egfr >= 90
        else "G2 - Mildly decreased" if egfr >= 60
        else "G3a - Mild-moderate decrease" if egfr >= 45
        else "G3b - Moderate-severe decrease" if egfr >= 30
        else "G4 - Severely decreased" if egfr >= 15
        else "G5 - Kidney failure"
    )
    return f"eGFR: {egfr:.1f} mL/min/1.73m2 ({stage})"


@register_tool
def calculate_creatinine_clearance(creatinine_mg_dl: float, age: int, weight_kg: float, is_female: bool) -> str:
    """
    Calculate creatinine clearance using Cockcroft-Gault equation.

    Args:
        creatinine_mg_dl: Serum creatinine in mg/dL
        age: Patient age in years
        weight_kg: Body weight in kilograms
        is_female: True if patient is female
    """
    crcl = ((140 - age) * weight_kg) / (72 * creatinine_mg_dl)
    if is_female:
        crcl *= 0.85
    return f"CrCl: {crcl:.1f} mL/min"


@register_tool
def convert_lab_units(value: float, analyte: str, from_unit: str, to_unit: str) -> str:
    """
    Convert common lab values between units.

    Args:
        value: The numeric value to convert
        analyte: Name of the analyte (glucose, creatinine, cholesterol, hemoglobin, calcium, sodium, potassium)
        from_unit: Source unit (mg/dL, mmol/L, g/dL, g/L, mEq/L)
        to_unit: Target unit
    """
    conversion_factors = {
        "glucose": {"mg/dL_to_mmol/L": 0.0555, "mmol/L_to_mg/dL": 18.018},
        "creatinine": {"mg/dL_to_umol/L": 88.4, "umol/L_to_mg/dL": 0.0113},
        "cholesterol": {"mg/dL_to_mmol/L": 0.0259, "mmol/L_to_mg/dL": 38.67},
        "hemoglobin": {"g/dL_to_g/L": 10.0, "g/L_to_g/dL": 0.1},
        "calcium": {"mg/dL_to_mmol/L": 0.25, "mmol/L_to_mg/dL": 4.0},
    }
    key = f"{from_unit}_to_{to_unit}"
    analyte_lower = analyte.lower()
    if analyte_lower in conversion_factors and key in conversion_factors[analyte_lower]:
        factor = conversion_factors[analyte_lower][key]
        result = value * factor
        return f"{value} {from_unit} {analyte} = {result:.2f} {to_unit}"
    return f"Conversion not available for {analyte} from {from_unit} to {to_unit}"


# ── System Prompt ─────────────────────────────────────────────

def build_system_prompt(custom_instructions: str = "") -> str:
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


# ── Tool Executor ─────────────────────────────────────────────

def extract_and_execute(response_text: str) -> str | None:
    pattern = r"```tool_code\s*(.*?)\s*```"
    match = re.search(pattern, response_text, re.DOTALL)
    if not match:
        return None
    code = match.group(1).strip()
    namespace = dict(TOOL_REGISTRY)
    try:
        f = io.StringIO()
        with redirect_stdout(f):
            result = eval(code, namespace)
        output = f.getvalue()
        final_result = result if output == "" else output
        return f"```tool_output\n{final_result}\n```"
    except Exception as e:
        return f"```tool_output\nError executing tool: {e}\n```"


# ── Agent Loop ────────────────────────────────────────────────

def run_agent(model: str, query: str, max_rounds: int = 3, verbose: bool = False) -> str:
    system_prompt = build_system_prompt()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]

    for round_num in range(1, max_rounds + 1):
        if verbose:
            print(f"[Round {round_num}]", file=sys.stderr)

        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={"model": model, "stream": False, "messages": messages},
        )
        resp.raise_for_status()
        content = resp.json()["message"]["content"]

        if verbose:
            print(f"[Model output length: {len(content)} chars]", file=sys.stderr)

        tool_output = extract_and_execute(content)
        if tool_output is None:
            return content

        if verbose:
            print(f"[Tool executed, sending result back]", file=sys.stderr)

        messages.append({"role": "assistant", "content": content})
        messages.append({"role": "user", "content": f"Results:\n{tool_output}"})

    return content


# ── CLI ───────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="MedGemma Agent Harness")
    parser.add_argument("--query", "-q", required=True, help="The medical question to answer")
    parser.add_argument("--model", "-m", default="27b", choices=["27b", "4b"], help="Model size (default: 27b)")
    parser.add_argument("--max-rounds", type=int, default=3, help="Max tool-calling rounds (default: 3)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print debug info to stderr")
    args = parser.parse_args()

    model_id = MODELS[args.model]
    result = run_agent(model_id, args.query, max_rounds=args.max_rounds, verbose=args.verbose)
    print(result)


if __name__ == "__main__":
    main()
