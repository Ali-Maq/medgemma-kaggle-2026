from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_RESOURCE_TYPES = [
    "Patient",
    "Encounter",
    "Condition",
    "Observation",
    "MedicationAdministration",
    "MedicationRequest",
    "DiagnosticReport",
    "Procedure",
    "ServiceRequest",
]


def patient_ref_from_resource(resource: dict[str, Any], ref_to_patient: dict[str, str]) -> str | None:
    if resource.get("resourceType") == "Patient":
        rid = resource.get("id")
        if isinstance(rid, str) and rid:
            return rid

    def resolve_ref(ref: str) -> str | None:
        if ref in ref_to_patient:
            return ref_to_patient[ref]
        if ref.startswith("Patient/"):
            return ref.split("/", 1)[1]
        return None

    subject = resource.get("subject")
    if isinstance(subject, dict):
        ref = subject.get("reference", "")
        if isinstance(ref, str):
            resolved = resolve_ref(ref)
            if resolved:
                return resolved
    patient = resource.get("patient")
    if isinstance(patient, dict):
        ref = patient.get("reference", "")
        if isinstance(ref, str):
            resolved = resolve_ref(ref)
            if resolved:
                return resolved
    return None


def load_json(path: Path) -> Any:
    with open(path) as f:
        return json.load(f)


def compact_resource(resource: dict[str, Any]) -> dict[str, Any]:
    rt = resource.get("resourceType")
    out: dict[str, Any] = {
        "resourceType": rt,
        "id": resource.get("id"),
    }
    if "subject" in resource:
        out["subject"] = resource["subject"]
    if "patient" in resource:
        out["patient"] = resource["patient"]

    if rt == "Patient":
        for k in ("gender", "birthDate"):
            if k in resource:
                out[k] = resource[k]
    elif rt == "Encounter":
        for k in ("status", "class", "type", "period", "reasonCode"):
            if k in resource:
                out[k] = resource[k]
    elif rt == "Condition":
        for k in ("code", "clinicalStatus", "verificationStatus", "onsetDateTime", "encounter"):
            if k in resource:
                out[k] = resource[k]
    elif rt == "Observation":
        for k in (
            "code",
            "category",
            "status",
            "effectiveDateTime",
            "valueQuantity",
            "valueCodeableConcept",
            "encounter",
        ):
            if k in resource:
                out[k] = resource[k]
    elif rt == "MedicationAdministration":
        for k in (
            "status",
            "context",
            "effectiveDateTime",
            "medicationCodeableConcept",
            "reasonReference",
            "reasonCode",
        ):
            if k in resource:
                out[k] = resource[k]
    elif rt == "MedicationRequest":
        for k in (
            "status",
            "intent",
            "authoredOn",
            "medicationCodeableConcept",
            "encounter",
            "reasonReference",
            "reasonCode",
        ):
            if k in resource:
                out[k] = resource[k]
    elif rt == "DiagnosticReport":
        for k in ("status", "code", "effectiveDateTime", "result", "encounter"):
            if k in resource:
                out[k] = resource[k]
    elif rt == "Procedure":
        for k in ("status", "code", "performedDateTime", "encounter", "reasonReference", "reasonCode"):
            if k in resource:
                out[k] = resource[k]
    elif rt == "ServiceRequest":
        for k in ("status", "intent", "code", "authoredOn", "encounter", "reasonReference", "reasonCode"):
            if k in resource:
                out[k] = resource[k]
    else:
        # Keep generic compact payload for explicitly-included unexpected types.
        for k in ("code", "status", "effectiveDateTime", "encounter"):
            if k in resource:
                out[k] = resource[k]

    return out


def build_store(
    input_dir: Path,
    include_resource_types: set[str],
    max_per_type: int,
) -> dict[str, Any]:
    store: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for path in sorted(input_dir.rglob("*.json")):
        data = load_json(path)

        if isinstance(data, dict) and data.get("resourceType") == "Bundle":
            entries = [e for e in data.get("entry", []) if isinstance(e, dict)]
            ref_to_patient: dict[str, str] = {}
            for entry in entries:
                resource = entry.get("resource", {})
                if not isinstance(resource, dict):
                    continue
                if resource.get("resourceType") != "Patient":
                    continue
                pid = resource.get("id")
                if not isinstance(pid, str) or not pid:
                    continue
                full_url = entry.get("fullUrl")
                ref_to_patient[f"Patient/{pid}"] = pid
                ref_to_patient[f"urn:uuid:{pid}"] = pid
                if isinstance(full_url, str) and full_url:
                    ref_to_patient[full_url] = pid

            for entry in entries:
                resource = entry.get("resource", {})
                if not isinstance(resource, dict):
                    continue
                resource_type = resource.get("resourceType")
                if not isinstance(resource_type, str) or not resource_type:
                    continue
                if include_resource_types and resource_type not in include_resource_types:
                    continue

                patient_id = patient_ref_from_resource(resource, ref_to_patient)
                if not patient_id:
                    continue

                store.setdefault(patient_id, {})
                store[patient_id].setdefault(resource_type, [])
                if len(store[patient_id][resource_type]) >= max_per_type:
                    continue
                store[patient_id][resource_type].append(compact_resource(resource))
            continue

        resources: list[dict[str, Any]] = []
        if isinstance(data, dict) and data.get("resourceType"):
            resources = [data]
        elif isinstance(data, list):
            resources = [r for r in data if isinstance(r, dict)]

        for resource in resources:
            resource_type = resource.get("resourceType")
            if not isinstance(resource_type, str) or not resource_type:
                continue
            if include_resource_types and resource_type not in include_resource_types:
                continue
            patient_id = patient_ref_from_resource(resource, {})
            if not patient_id:
                continue

            store.setdefault(patient_id, {})
            store[patient_id].setdefault(resource_type, [])
            if len(store[patient_id][resource_type]) >= max_per_type:
                continue
            store[patient_id][resource_type].append(compact_resource(resource))

    return {"patients": store}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build local FHIR store from Synthea exports.")
    parser.add_argument("--input-dir", required=True, help="Directory containing Synthea JSON files/bundles")
    parser.add_argument(
        "--output",
        default="fhir_agent_sdk/data/synthetic_fhir_store.generated.json",
        help="Output JSON path",
    )
    parser.add_argument(
        "--include-resource-types",
        default=",".join(DEFAULT_RESOURCE_TYPES),
        help="Comma-separated resource types to include",
    )
    parser.add_argument(
        "--max-per-type",
        type=int,
        default=300,
        help="Maximum resources kept per patient per resource type",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    include = {
        s.strip() for s in args.include_resource_types.split(",") if s.strip()
    }
    payload = build_store(
        Path(args.input_dir),
        include_resource_types=include,
        max_per_type=max(1, args.max_per_type),
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)

    n_patients = len(payload.get("patients", {}))
    print(
        f"Wrote {out} with {n_patients} patients "
        f"(resource_types={sorted(include)}, max_per_type={max(1, args.max_per_type)})."
    )


if __name__ == "__main__":
    main()
