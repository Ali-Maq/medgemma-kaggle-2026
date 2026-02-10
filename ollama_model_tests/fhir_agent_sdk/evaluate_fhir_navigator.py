from __future__ import annotations

import argparse
import asyncio
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from run_fhir_navigator_sdk import LocalFhirStore, run_pipeline


QUESTION = "What specific medications were administered to the patient during their sepsis encounter?"


def _coding_strings(code_obj: Any) -> list[str]:
    out: list[str] = []
    if not isinstance(code_obj, dict):
        return out
    codings = code_obj.get("coding", [])
    if isinstance(codings, list):
        for c in codings:
            if not isinstance(c, dict):
                continue
            out.append(str(c.get("code", "")))
            out.append(str(c.get("display", "")))
    out.append(str(code_obj.get("text", "")))
    return [s for s in out if s]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s.lower())).strip()


def _med_name(med: dict[str, Any]) -> str:
    cc = med.get("medicationCodeableConcept", {})
    codings = cc.get("coding", []) if isinstance(cc, dict) else []
    if codings and isinstance(codings[0], dict):
        disp = str(codings[0].get("display", "")).strip()
        if disp:
            return disp
    text = str(cc.get("text", "")).strip() if isinstance(cc, dict) else ""
    return text


def has_sepsis_condition(patient_rec: dict[str, list[dict[str, Any]]]) -> bool:
    for cond in patient_rec.get("Condition", []):
        hay = " ".join(_coding_strings(cond.get("code", {}))).lower()
        if "sepsis" in hay or "91302008" in hay or "76571007" in hay or "67782005" in hay:
            return True
    return False


def extract_sepsis_med_ground_truth(patient_rec: dict[str, list[dict[str, Any]]]) -> list[str]:
    sepsis_condition_ids: set[str] = set()
    for cond in patient_rec.get("Condition", []):
        hay = " ".join(_coding_strings(cond.get("code", {}))).lower()
        if "sepsis" in hay or "91302008" in hay or "76571007" in hay or "67782005" in hay:
            cid = str(cond.get("id", "")).strip()
            if cid:
                sepsis_condition_ids.add(cid)

    out: list[str] = []
    for med in patient_rec.get("MedicationAdministration", []):
        include = False
        rr = med.get("reasonReference", [])
        if isinstance(rr, list):
            for r in rr:
                if not isinstance(r, dict):
                    continue
                ref = str(r.get("reference", "")).lower()
                disp = str(r.get("display", "")).lower()
                if "sepsis" in ref or "sepsis" in disp:
                    include = True
                if ref.startswith("condition/"):
                    cid = ref.split("/", 1)[1]
                    if cid in sepsis_condition_ids:
                        include = True

        rc = med.get("reasonCode", [])
        if isinstance(rc, list):
            for c in rc:
                if "sepsis" in " ".join(_coding_strings(c)).lower():
                    include = True

        name = _med_name(med)
        if include and name:
            out.append(name)

    # fallback: if sepsis exists but no reason linkage, keep all meds from patient.
    if not out and has_sepsis_condition(patient_rec):
        out = [_med_name(m) for m in patient_rec.get("MedicationAdministration", []) if _med_name(m)]

    seen: set[str] = set()
    return [x for x in out if not (_norm(x) in seen or seen.add(_norm(x)))]


def med_recall(gt_meds: list[str], final_answer: str) -> float:
    if not gt_meds:
        return 1.0
    ans = _norm(final_answer)
    hit = 0
    for med in gt_meds:
        med_norm = _norm(med)
        tokens = [t for t in med_norm.split() if len(t) > 3][:3]
        if med_norm in ans or (tokens and all(t in ans for t in tokens[:2])):
            hit += 1
    return hit / len(gt_meds)


@dataclass
class EvalRow:
    patient_id: str
    gt_meds: list[str]
    final_answer: str
    med_recall: float
    relevant_has_medadmin: bool
    planned_has_medadmin: bool
    notes_nonempty: bool
    final_nonempty: bool


async def run_eval(
    *,
    model_name: str,
    data_path: Path,
    n_patients: int,
) -> dict[str, Any]:
    store = LocalFhirStore.from_path(data_path)
    patients = store.records.get("patients", {})

    candidate_ids = [pid for pid, rec in patients.items() if has_sepsis_condition(rec) and rec.get("MedicationAdministration")]
    candidate_ids = candidate_ids[: max(1, n_patients)]

    rows: list[EvalRow] = []
    for i, pid in enumerate(candidate_ids, start=1):
        result = await run_pipeline(
            model_name=model_name,
            patient_id=pid,
            question=QUESTION,
            data_path=data_path,
            verbose=False,
        )
        rec = patients[pid]
        gt_meds = extract_sepsis_med_ground_truth(rec)
        row = EvalRow(
            patient_id=pid,
            gt_meds=gt_meds,
            final_answer=result.final_answer,
            med_recall=med_recall(gt_meds, result.final_answer),
            relevant_has_medadmin=("MedicationAdministration" in result.relevant_types),
            planned_has_medadmin=any(c.get("id") == "MedicationAdministration" for c in result.planned_calls),
            notes_nonempty=any(n.strip() for n in result.fact_notes),
            final_nonempty=bool(result.final_answer.strip()),
        )
        rows.append(row)
        print(
            f"[{i}/{len(candidate_ids)}] pid={pid} "
            f"recall={row.med_recall:.2f} "
            f"relevant_medadmin={row.relevant_has_medadmin} "
            f"planned_medadmin={row.planned_has_medadmin}"
        )

    n = len(rows) or 1
    summary = {
        "n": len(rows),
        "avg_med_recall": round(sum(r.med_recall for r in rows) / n, 4),
        "relevant_has_medadmin_rate": round(sum(r.relevant_has_medadmin for r in rows) / n, 4),
        "planned_has_medadmin_rate": round(sum(r.planned_has_medadmin for r in rows) / n, 4),
        "notes_nonempty_rate": round(sum(r.notes_nonempty for r in rows) / n, 4),
        "final_nonempty_rate": round(sum(r.final_nonempty for r in rows) / n, 4),
    }
    return {
        "question": QUESTION,
        "model": model_name,
        "data_path": str(data_path),
        "summary": summary,
        "rows": [asdict(r) for r in rows],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate staged FHIR navigator on synthetic patients.")
    parser.add_argument("--model", default="medgemma27b-claim8k-test")
    parser.add_argument(
        "--data-path",
        default="fhir_agent_sdk/data/synthetic_fhir_store.generated.json",
    )
    parser.add_argument("--n-patients", type=int, default=5)
    parser.add_argument(
        "--json-output",
        default="fhir_agent_sdk/eval_fhir_navigator_results.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = asyncio.run(
        run_eval(
            model_name=args.model,
            data_path=Path(args.data_path),
            n_patients=max(1, args.n_patients),
        )
    )
    out = Path(args.json_output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)
    print("\nSummary:")
    print(json.dumps(payload["summary"], indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
