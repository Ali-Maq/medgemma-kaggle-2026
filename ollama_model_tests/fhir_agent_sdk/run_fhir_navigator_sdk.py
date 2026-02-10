from __future__ import annotations

import argparse
import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents import Agent, ModelSettings, Runner
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from agents.tracing import add_trace_processor
from agents.tracing.processor_interface import TracingProcessor
from openai import AsyncOpenAI


DEFAULT_MODEL = os.getenv("AGENT_MODEL", "medgemma27b-claim8k-test")
BASE_URL = os.getenv("OLLAMA_OPENAI_BASE_URL", "http://localhost:11434/v1")
AGENT_THINK = os.getenv("AGENT_THINK", "").strip().lower() in {"1", "true", "yes", "on"}
LOCAL_TRACE_PATH = os.getenv("LOCAL_TRACE_PATH", "").strip()
REQUEST_TIMEOUT = float(os.getenv("OLLAMA_REQUEST_TIMEOUT", "180"))


class LocalTraceWriter(TracingProcessor):
    def __init__(self, out_path: str):
        self.out_path = out_path
        self.traces: list[dict[str, Any]] = []
        self.spans: list[dict[str, Any]] = []

    def on_trace_start(self, trace) -> None:  # type: ignore[no-untyped-def]
        self.traces.append({"event": "start", "trace_id": trace.trace_id, "name": trace.name})

    def on_trace_end(self, trace) -> None:  # type: ignore[no-untyped-def]
        self.traces.append({"event": "end", "trace_id": trace.trace_id, "name": trace.name})

    def on_span_start(self, span) -> None:  # type: ignore[no-untyped-def]
        return None

    def on_span_end(self, span) -> None:  # type: ignore[no-untyped-def]
        self.spans.append(span.export())

    def shutdown(self) -> None:
        payload = {"trace_events": self.traces, "spans": self.spans}
        with open(self.out_path, "w") as f:
            json.dump(payload, f, indent=2)

    def force_flush(self) -> None:
        return None


@dataclass
class NavigatorRunResult:
    patient_id: str
    question: str
    manifest: dict[str, list[str]]
    relevant_types: list[str]
    planned_calls: list[dict[str, Any]]
    fact_notes: list[str]
    final_answer: str


def strip_thinking(text: str) -> str:
    if not text:
        return ""
    out = text.strip()
    if "<think>" in out and "</think>" in out:
        before, _, rest = out.partition("</think>")
        if "<think>" in before:
            out = rest.strip()
    return out


def strip_code_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```json") and t.endswith("```"):
        return t[7:-3].strip()
    if t.startswith("```") and t.endswith("```"):
        return t[3:-3].strip()
    return t


def parse_json_list(text: str) -> list[str]:
    cleaned = strip_code_fences(strip_thinking(text))
    if "[" in cleaned and "]" in cleaned:
        cleaned = cleaned[cleaned.find("[") : cleaned.rfind("]") + 1]
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return []
    if isinstance(parsed, list):
        return [str(x) for x in parsed]
    return []


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = strip_code_fences(strip_thinking(text))
    if "{" in cleaned and "}" in cleaned:
        cleaned = cleaned[cleaned.find("{") : cleaned.rfind("}") + 1]
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return {}
    if isinstance(parsed, dict):
        return parsed
    return {}


def collect_codings(resource: dict[str, Any]) -> list[dict[str, Any]]:
    codings: list[dict[str, Any]] = []

    def pull(node: Any) -> None:
        if isinstance(node, dict):
            if "coding" in node and isinstance(node["coding"], list):
                for c in node["coding"]:
                    if isinstance(c, dict):
                        codings.append(c)
            for v in node.values():
                pull(v)
        elif isinstance(node, list):
            for item in node:
                pull(item)

    pull(resource)
    return codings


@dataclass
class LocalFhirStore:
    records: dict[str, Any]

    @classmethod
    def from_path(cls, path: Path) -> "LocalFhirStore":
        with open(path) as f:
            payload = json.load(f)
        return cls(records=payload)

    def _patient(self, patient_id: str) -> dict[str, list[dict[str, Any]]]:
        return self.records.get("patients", {}).get(patient_id, {})

    def get_patient_data_manifest(self, patient_id: str) -> dict[str, list[str]]:
        patient = self._patient(patient_id)
        manifest: dict[str, list[str]] = {}
        for resource_type, resources in patient.items():
            entries: list[str] = []
            for resource in resources:
                for coding in collect_codings(resource):
                    display = str(coding.get("display", "")).strip()
                    code = str(coding.get("code", "")).strip()
                    if display or code:
                        entries.append(f"{display}={code}" if code else display)
            # stable de-dupe
            seen: set[str] = set()
            unique = [x for x in entries if not (x in seen or seen.add(x))]
            manifest[resource_type] = unique
        return manifest

    def get_patient_fhir_resource(
        self,
        patient_id: str,
        fhir_resource: str,
        filter_code: str | None = None,
    ) -> dict[str, Any]:
        patient = self._patient(patient_id)
        resources = patient.get(fhir_resource, [])

        include_all = not filter_code
        wanted = {
            token.strip().lower()
            for token in (filter_code or "").replace(";", ",").split(",")
            if token.strip()
        }

        filtered: list[dict[str, Any]] = []
        for resource in resources:
            if include_all:
                filtered.append(resource)
                continue
            all_tokens: set[str] = set()
            for coding in collect_codings(resource):
                code = str(coding.get("code", "")).strip().lower()
                display = str(coding.get("display", "")).strip().lower()
                if code:
                    all_tokens.add(code)
                if display:
                    all_tokens.add(display)
            if wanted & all_tokens:
                filtered.append(resource)

        return {
            "resourceType": "Bundle",
            "type": "searchset",
            "total": len(filtered),
            "entry": [{"resource": r} for r in filtered],
        }


def format_manifest(manifest: dict[str, list[str]]) -> str:
    lines: list[str] = []
    for rt, codes in manifest.items():
        if codes:
            lines.append(f"- {rt}: {', '.join(codes[:30])}")
        else:
            lines.append(f"- {rt}: Present (no specific codes found)")
    return "\n".join(lines)


async def ask(agent: Agent[Any], prompt: str, max_turns: int = 6) -> str:
    result = await Runner.run(agent, prompt, max_turns=max_turns)
    return str(result.final_output or "")


def build_agent(name: str, instructions: str, model: OpenAIChatCompletionsModel) -> Agent[Any]:
    settings = ModelSettings(
        temperature=0.0,
        max_tokens=700,
        extra_body={"think": True} if AGENT_THINK else {},
    )
    return Agent(
        name=name,
        instructions=instructions,
        model=model,
        model_settings=settings,
    )


async def run_pipeline(
    *,
    model_name: str,
    patient_id: str,
    question: str,
    data_path: Path,
    verbose: bool = True,
) -> NavigatorRunResult:
    if LOCAL_TRACE_PATH:
        add_trace_processor(LocalTraceWriter(LOCAL_TRACE_PATH))

    store = LocalFhirStore.from_path(data_path)
    manifest = store.get_patient_data_manifest(patient_id)
    manifest_text = format_manifest(manifest)

    client = AsyncOpenAI(base_url=BASE_URL, api_key="ollama", timeout=REQUEST_TIMEOUT, max_retries=0)
    llm = OpenAIChatCompletionsModel(model=model_name, openai_client=client)

    relevant_agent = build_agent(
        "RelevantResourceSelector",
        (
            "You receive a patient data manifest and a clinical question. "
            "Return ONLY a JSON array of FHIR resource types that are most relevant. "
            "No prose."
        ),
        llm,
    )

    planner_agent = build_agent(
        "RetrievalPlanner",
        (
            "Return ONLY one JSON object for a get_patient_fhir_resource call or {}.\n"
            "Required shape:\n"
            "{\"name\":\"get_patient_fhir_resource\",\"args\":{\"patient_id\":\"...\",\"fhir_resource\":\"...\",\"filter_code\":\"...\"}}\n"
            "Use empty filter_code when unknown."
        ),
        llm,
    )

    fact_agent = build_agent(
        "FactFilter",
        (
            "Given a single tool output bundle and the original question, extract concise factual notes only.\n"
            "Do not answer the question fully here. Include date/time and record IDs when available."
        ),
        llm,
    )

    final_agent = build_agent(
        "AnswerSynthesizer",
        (
            "Synthesize the final answer from fact notes. Use concise markdown bullets. "
            "Do not invent facts outside provided notes."
        ),
        llm,
    )

    if verbose:
        print("\n=== Stage 1: Discover ===")
        print(f"Patient: {patient_id}")
        print("Manifest:")
        print(manifest_text)

    if verbose:
        print("\n=== Stage 2: Identify Relevant Resource Types ===")
    relevant_prompt = (
        f"User question:\n{question}\n\n"
        f"Patient manifest:\n{manifest_text}\n\n"
        "Return JSON array only."
    )
    relevant_raw = await ask(relevant_agent, relevant_prompt)
    relevant_types = parse_json_list(relevant_raw)
    ql = question.lower()
    # Guardrails for high-value clinical retrieval paths.
    if "medication" in ql or "drug" in ql:
        for rt in ("MedicationAdministration", "MedicationRequest"):
            if rt in manifest:
                relevant_types.append(rt)
    if "sepsis" in ql and "Condition" in manifest:
        relevant_types.append("Condition")
    if not relevant_types and "Condition" in manifest:
        relevant_types = ["Condition"]

    seen: set[str] = set()
    relevant_types = [r for r in relevant_types if r in manifest and not (r in seen or seen.add(r))]
    if verbose:
        print("Relevant types:", relevant_types)

    if verbose:
        print("\n=== Stage 3: Plan Retrieval Calls ===")
    planned_calls: list[dict[str, Any]] = []
    for resource_type in relevant_types:
        call_prompt = (
            f"Question:\n{question}\n\n"
            f"Patient ID: {patient_id}\n"
            f"Allowed resource type for this step: {resource_type}\n"
            f"Manifest entries for this resource type:\n{manifest.get(resource_type, [])}\n\n"
            "Return one JSON object only."
        )
        raw = await ask(planner_agent, call_prompt)
        call_obj = parse_json_object(raw)
        if not call_obj:
            continue
        args = call_obj.get("args", {})
        if not isinstance(args, dict):
            continue
        args["patient_id"] = patient_id
        args["fhir_resource"] = resource_type
        args.setdefault("filter_code", "")
        planned_calls.append(
            {"name": "get_patient_fhir_resource", "args": args, "id": resource_type}
        )
    if verbose:
        print("Planned calls:")
        for call in planned_calls:
            print("-", call)

    if verbose:
        print("\n=== Stage 4: Execute + Fact Filtering ===")
    fact_notes: list[str] = []
    for call in planned_calls:
        args = call["args"]
        bundle = store.get_patient_fhir_resource(
            patient_id=args["patient_id"],
            fhir_resource=args["fhir_resource"],
            filter_code=args.get("filter_code") or None,
        )
        fact_prompt = (
            f"User question:\n{question}\n\n"
            f"Tool output JSON:\n{json.dumps(bundle)}\n\n"
            "Return concise factual notes only."
        )
        notes = strip_thinking(await ask(fact_agent, fact_prompt))
        fact_notes.append(notes)
        if verbose:
            print(f"- {call['id']}: {notes[:220].replace(chr(10), ' ')}")

    if verbose:
        print("\n=== Stage 5: Final Answer ===")
    final_prompt = (
        f"User question:\n{question}\n\n"
        f"Collected factual notes:\n{chr(10).join(fact_notes)}\n\n"
        "Provide final answer."
    )
    final_answer = strip_thinking(await ask(final_agent, final_prompt))
    if verbose:
        print(final_answer)

    return NavigatorRunResult(
        patient_id=patient_id,
        question=question,
        manifest=manifest,
        relevant_types=relevant_types,
        planned_calls=planned_calls,
        fact_notes=fact_notes,
        final_answer=final_answer,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FHIR navigator using OpenAI Agents SDK.")
    parser.add_argument("--patient-id", required=True, help="FHIR patient ID")
    parser.add_argument("--question", required=True, help="Clinical question")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model name (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--data-path",
        default=str(Path(__file__).parent / "data" / "synthetic_fhir_store.json"),
        help="Path to local synthetic FHIR store JSON",
    )
    parser.add_argument(
        "--json-output",
        default="",
        help="Optional output path for structured JSON result",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable stage-by-stage console output",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = asyncio.run(
        run_pipeline(
            model_name=args.model,
            patient_id=args.patient_id,
            question=args.question,
            data_path=Path(args.data_path),
            verbose=not args.quiet,
        )
    )
    if args.json_output:
        out = Path(args.json_output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(
                {
                    "patient_id": result.patient_id,
                    "question": result.question,
                    "manifest": result.manifest,
                    "relevant_types": result.relevant_types,
                    "planned_calls": result.planned_calls,
                    "fact_notes": result.fact_notes,
                    "final_answer": result.final_answer,
                },
                f,
                indent=2,
            )
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
