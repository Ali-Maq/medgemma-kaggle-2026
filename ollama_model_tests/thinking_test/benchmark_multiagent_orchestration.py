from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass

from agents import Agent, ModelSettings, Runner, function_tool
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from openai import AsyncOpenAI


MODEL = "medgemma27b-claim8k-thinkauto2"
BASE_URL = "http://localhost:11434/v1"
API_KEY = "ollama"
MAX_TURNS = 4


@dataclass
class RunRecord:
    think: bool
    scenario: str
    ok: bool
    error: str
    timed_out: bool
    final_output: str
    handoff_count: int
    tool_call_names: list[str]
    item_types: list[str]
    elapsed_s: float


@function_tool
def get_weather(city: str) -> str:
    return json.dumps({"city": city, "temp_f": 71, "condition": "sunny"})


@function_tool
def omop_condition_count(condition: str, year: int, min_age: int = 18) -> str:
    return json.dumps(
        {
            "condition": condition,
            "year": year,
            "min_age": min_age,
            "patient_count": 12345,
        }
    )


PROMPTS = {
    "weather": "What is the weather in Boston today? Use tools.",
    "omop": "Estimate adult type 2 diabetes patient count for 2024 in OMOP. Use tools.",
    "mixed": "Give weather in Boston and OMOP adult type 2 diabetes count for 2024. Use tools for both.",
}


def expected_tools(scenario: str) -> set[str]:
    if scenario == "weather":
        return {"get_weather"}
    if scenario == "omop":
        return {"omop_condition_count"}
    return {"get_weather", "omop_condition_count"}


async def run_case(client: AsyncOpenAI, think: bool, scenario: str) -> RunRecord:
    start = time.time()
    model = OpenAIChatCompletionsModel(model=MODEL, openai_client=client)
    settings = ModelSettings(
        temperature=0.0,
        max_tokens=260,
        extra_body={"think": True} if think else {},
    )

    weather = Agent(
        name="WeatherSpecialist",
        handoff_description="Specialist for weather questions.",
        instructions="Call get_weather, then return one concise sentence.",
        model=model,
        model_settings=settings,
        tools=[get_weather],
    )
    omop = Agent(
        name="OMOPSpecialist",
        handoff_description="Specialist for OMOP cohort count questions.",
        instructions="Call omop_condition_count, then return one concise sentence.",
        model=model,
        model_settings=settings,
        tools=[omop_condition_count],
    )
    triage = Agent(
        name="Triage",
        instructions=(
            "Route weather tasks to WeatherSpecialist and OMOP tasks to OMOPSpecialist. "
            "For mixed tasks, invoke both and then give a combined answer."
        ),
        model=model,
        model_settings=settings,
        handoffs=[weather, omop],
    )

    try:
        result = await Runner.run(triage, PROMPTS[scenario], max_turns=MAX_TURNS)
    except Exception as e:
        return RunRecord(
            think=think,
            scenario=scenario,
            ok=False,
            error=str(e),
            timed_out=("timeout" in str(e).lower()),
            final_output="",
            handoff_count=0,
            tool_call_names=[],
            item_types=[],
            elapsed_s=time.time() - start,
        )

    item_types = [i.type for i in result.new_items]
    handoff_count = sum(1 for i in result.new_items if i.type == "handoff_call_item")
    tool_call_names: list[str] = []
    for i in result.new_items:
        if i.type == "tool_call_item":
            tool_call_names.append(getattr(i.raw_item, "name", ""))

    final_output = str(result.final_output or "").strip()
    ok = bool(final_output) and expected_tools(scenario).issubset(set(tool_call_names))

    return RunRecord(
        think=think,
        scenario=scenario,
        ok=ok,
        error="",
        timed_out=False,
        final_output=final_output,
        handoff_count=handoff_count,
        tool_call_names=tool_call_names,
        item_types=item_types,
        elapsed_s=time.time() - start,
    )


async def main() -> None:
    client = AsyncOpenAI(
        base_url=BASE_URL,
        api_key=API_KEY,
        timeout=45.0,
        max_retries=0,
    )

    records: list[RunRecord] = []
    for think in (False, True):
        for scenario in ("weather", "omop", "mixed"):
            rec = await run_case(client, think, scenario)
            records.append(rec)
            print(
                f"think={think:<5} scenario={scenario:<7} ok={rec.ok:<5} "
                f"handoffs={rec.handoff_count} tools={rec.tool_call_names} "
                f"final_empty={not bool(rec.final_output)} elapsed={rec.elapsed_s:.1f}s"
            )
            if rec.error:
                print(f"  error={rec.error}")

    summary = {
        "think_false_ok": sum(r.ok for r in records if not r.think),
        "think_true_ok": sum(r.ok for r in records if r.think),
        "think_false_total": sum(1 for r in records if not r.think),
        "think_true_total": sum(1 for r in records if r.think),
    }
    payload = {
        "model": MODEL,
        "max_turns": MAX_TURNS,
        "records": [asdict(r) for r in records],
        "summary": summary,
    }
    out_path = "thinking_test/medgemma27b_multiagent_orchestration_benchmark.json"
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print("\nSummary:")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
