from __future__ import annotations

import argparse
import asyncio
import json
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from openai import AsyncOpenAI

from run_fhir_navigator_sdk import (
    LocalFhirStore,
    REQUEST_TIMEOUT,
    ask,
    build_agent,
    parse_json_list,
    parse_json_object,
    run_pipeline,
)


DEFAULT_MODEL = os.getenv("AGENT_MODEL", "medgemma27b-claim8k-test")
BASE_URL = os.getenv("OLLAMA_OPENAI_BASE_URL", "http://localhost:11434/v1")


@dataclass
class OmopLocalBackend:
    store: LocalFhirStore

    def _iter_conditions(self) -> list[tuple[str, dict[str, Any], str | None]]:
        out: list[tuple[str, dict[str, Any], str | None]] = []
        for pid, rec in self.store.records.get("patients", {}).items():
            birth_date = None
            p = rec.get("Patient", [])
            if p and isinstance(p[0], dict):
                birth_date = p[0].get("birthDate")
            for cond in rec.get("Condition", []):
                out.append((pid, cond, birth_date))
        return out

    def concept_search(self, term: str, limit: int = 10) -> list[dict[str, Any]]:
        term_l = term.strip().lower()
        counts: dict[tuple[str, str], int] = {}
        for _, cond, _ in self._iter_conditions():
            code_obj = cond.get("code", {})
            codings = code_obj.get("coding", []) if isinstance(code_obj, dict) else []
            for c in codings:
                code = str(c.get("code", "")).strip()
                disp = str(c.get("display", "")).strip()
                if not code and not disp:
                    continue
                hay = f"{code} {disp} {code_obj.get('text','')}".lower()
                if term_l in hay:
                    key = (code, disp or str(code_obj.get("text", "")).strip())
                    counts[key] = counts.get(key, 0) + 1
        rows = [
            {
                "condition_code": code,
                "display": disp,
                "event_count": n,
            }
            for (code, disp), n in counts.items()
        ]
        rows.sort(key=lambda x: (-x["event_count"], x["display"]))
        return rows[: max(1, min(limit, 50))]

    def condition_cohort_count(
        self,
        condition_code: str,
        start_date: str,
        end_date: str,
        min_age: int | None = None,
        max_age: int | None = None,
    ) -> dict[str, Any]:
        start = date.fromisoformat(start_date)
        end = date.fromisoformat(end_date)
        condition_code_l = condition_code.strip().lower()

        patient_hits: set[str] = set()
        event_count = 0

        for pid, cond, birth in self._iter_conditions():
            code_obj = cond.get("code", {})
            codings = code_obj.get("coding", []) if isinstance(code_obj, dict) else []
            matches = False
            for c in codings:
                code = str(c.get("code", "")).strip().lower()
                disp = str(c.get("display", "")).strip().lower()
                if condition_code_l == code or condition_code_l in disp:
                    matches = True
                    break
            if not matches:
                continue

            onset_raw = cond.get("onsetDateTime") or cond.get("recordedDate") or ""
            onset_date = None
            if isinstance(onset_raw, str) and onset_raw:
                try:
                    onset_date = date.fromisoformat(onset_raw[:10])
                except ValueError:
                    onset_date = None

            if onset_date and (onset_date < start or onset_date > end):
                continue

            if birth and isinstance(birth, str):
                try:
                    b = date.fromisoformat(birth[:10])
                    ref = onset_date or end
                    age = ref.year - b.year - ((ref.month, ref.day) < (b.month, b.day))
                    if min_age is not None and age < min_age:
                        continue
                    if max_age is not None and age > max_age:
                        continue
                except ValueError:
                    pass

            patient_hits.add(pid)
            event_count += 1

        return {
            "condition_code": condition_code,
            "start_date": start_date,
            "end_date": end_date,
            "patient_count": len(patient_hits),
            "event_count": event_count,
        }


async def run_hybrid_pipeline(
    *,
    model_name: str,
    question: str,
    patient_id: str | None,
    data_path: Path,
) -> dict[str, Any]:
    store = LocalFhirStore.from_path(data_path)
    omop = OmopLocalBackend(store)

    client = AsyncOpenAI(base_url=BASE_URL, api_key="ollama", timeout=REQUEST_TIMEOUT, max_retries=0)
    llm = OpenAIChatCompletionsModel(model=model_name, openai_client=client)

    domain_agent = build_agent(
        "DomainRouter",
        (
            "Classify question into one or both domains and return JSON array only.\n"
            "Valid values: FHIR, OMOP.\n"
            "FHIR: patient-level timeline/details.\n"
            "OMOP: cohort/population counts/trends.\n"
        ),
        llm,
    )
    omop_plan_agent = build_agent(
        "OmopPlanner",
        (
            "Return ONLY one JSON object with keys:\n"
            "{\"condition_term\":\"...\",\"start_date\":\"YYYY-MM-DD\",\"end_date\":\"YYYY-MM-DD\",\"min_age\":18,\"max_age\":-1}\n"
            "Infer reasonable defaults from the question."
        ),
        llm,
    )
    omop_synth_agent = build_agent(
        "OmopSynthesizer",
        "Summarize OMOP cohort result in concise prose with counts and date window.",
        llm,
    )
    fusion_agent = build_agent(
        "FusionSynthesizer",
        "Combine the FHIR and OMOP answers into one concise markdown answer.",
        llm,
    )

    ql = question.lower()
    domains: list[str] = []
    if patient_id and ("patient" in ql or "this patient" in ql or "given" in ql):
        domains.append("FHIR")
    if any(tok in ql for tok in ["cohort", "how many", "count", "adults", "population", "trend"]):
        domains.append("OMOP")
    if not domains:
        routed_raw = await ask(domain_agent, f"Question:\n{question}\n\nReturn JSON array only.")
        domains = parse_json_list(routed_raw)
        domains = [d.upper() for d in domains if d.upper() in {"FHIR", "OMOP"}]
    if not domains:
        domains = ["FHIR"] if patient_id else ["OMOP"]

    out: dict[str, Any] = {"domains": domains, "question": question}

    if "FHIR" in domains:
        if not patient_id:
            out["fhir_error"] = "FHIR domain selected but no --patient-id provided."
        else:
            fhir_result = await run_pipeline(
                model_name=model_name,
                patient_id=patient_id,
                question=question,
                data_path=data_path,
                verbose=False,
            )
            out["fhir"] = {
                "patient_id": fhir_result.patient_id,
                "relevant_types": fhir_result.relevant_types,
                "planned_calls": fhir_result.planned_calls,
                "final_answer": fhir_result.final_answer,
            }

    if "OMOP" in domains:
        plan_raw = await ask(
            omop_plan_agent,
            f"Question:\n{question}\n\nReturn JSON object only.",
        )
        plan = parse_json_object(plan_raw)
        term = str(plan.get("condition_term", "sepsis")).strip() or "sepsis"
        start_date = str(plan.get("start_date", "1900-01-01"))
        end_date = str(plan.get("end_date", "2100-12-31"))
        min_age = plan.get("min_age", 18)
        max_age = plan.get("max_age", -1)

        concepts = omop.concept_search(term=term, limit=10)
        chosen_code = concepts[0]["condition_code"] if concepts else term
        cohort = omop.condition_cohort_count(
            condition_code=chosen_code,
            start_date=start_date,
            end_date=end_date,
            min_age=min_age if isinstance(min_age, int) and min_age >= 0 else None,
            max_age=max_age if isinstance(max_age, int) and max_age >= 0 else None,
        )
        omop_answer = await ask(
            omop_synth_agent,
            (
                f"Question:\n{question}\n\n"
                f"Plan:\n{json.dumps(plan)}\n\n"
                f"Concept candidates:\n{json.dumps(concepts)}\n\n"
                f"Cohort result:\n{json.dumps(cohort)}\n\n"
                "Write concise answer."
            ),
        )
        out["omop"] = {
            "plan": plan,
            "concepts": concepts,
            "cohort": cohort,
            "final_answer": omop_answer,
        }

    fhir_text = out.get("fhir", {}).get("final_answer", "")
    omop_text = out.get("omop", {}).get("final_answer", "")
    if fhir_text or omop_text:
        fused = await ask(
            fusion_agent,
            (
                f"Question:\n{question}\n\n"
                f"FHIR answer:\n{fhir_text}\n\n"
                f"OMOP answer:\n{omop_text}\n\n"
                "Return one final combined answer."
            ),
        )
    else:
        fused = "No domain result produced."
    out["final_answer"] = fused
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hybrid FHIR + OMOP staged navigator using OpenAI Agents SDK.")
    parser.add_argument("--question", required=True, help="Question to answer")
    parser.add_argument("--patient-id", default="", help="Patient ID for FHIR domain questions")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Model name (default: {DEFAULT_MODEL})")
    parser.add_argument(
        "--data-path",
        default=str(Path(__file__).parent / "data" / "synthetic_fhir_store.generated.json"),
        help="Path to local FHIR store JSON",
    )
    parser.add_argument("--json-output", default="", help="Optional path to write structured result JSON")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = asyncio.run(
        run_hybrid_pipeline(
            model_name=args.model,
            question=args.question,
            patient_id=args.patient_id or None,
            data_path=Path(args.data_path),
        )
    )
    print(json.dumps(result, indent=2))
    if args.json_output:
        out = Path(args.json_output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
