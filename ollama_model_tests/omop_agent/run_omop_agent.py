"""
OMOP CDM tool-calling starter for OpenAI Agents SDK + Ollama 27B model.

Usage:
  1) export OMOP_DSN='postgresql://user:pass@host:5432/dbname'
  2) export OMOP_SCHEMA='cdm'
  3) export OPENAI_API_KEY='sk-...'  # optional, only for trace export to OpenAI
  4) uv run python omop_agent/run_omop_agent.py \
       "How many adults had type 2 diabetes diagnosis in 2024?"

This script intentionally exposes only constrained, typed tools.
Do NOT expose raw SQL execution as a model tool in production.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import dataclass
from datetime import date
from typing import Any

from openai import AsyncOpenAI
from agents import Agent, Runner, function_tool, ModelSettings
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from agents.tracing import add_trace_processor
from agents.tracing.processor_interface import TracingProcessor

try:
    import psycopg
except ImportError:  # pragma: no cover
    psycopg = None


MODEL_NAME = os.getenv("AGENT_MODEL", "medgemma27b-claim8k-test")
BASE_URL = os.getenv("OLLAMA_OPENAI_BASE_URL", "http://localhost:11434/v1")
OMOP_SCHEMA = os.getenv("OMOP_SCHEMA", "cdm")
LOCAL_TRACE_PATH = os.getenv("LOCAL_TRACE_PATH", "")
AGENT_THINK = os.getenv("AGENT_THINK", "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class OmopConfig:
    dsn: str
    schema: str


def _must_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required env var: {name}")
    return value


def _iso(d: str) -> str:
    # Validates YYYY-MM-DD and returns normalized ISO date string.
    return date.fromisoformat(d).isoformat()


def _opt_int(v: int | str | None) -> int | None:
    if v is None:
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.strip():
        return int(v)
    return None


class OmopDb:
    def __init__(self, cfg: OmopConfig):
        if psycopg is None:
            raise RuntimeError(
                "psycopg is not installed. Run: uv add \"psycopg[binary]>=3.2\""
            )
        self.cfg = cfg

    def _query(self, sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        # One connection per call keeps this simple and safe for starter workflows.
        with psycopg.connect(self.cfg.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                cols = [c.name for c in cur.description]
                rows = cur.fetchall()
        return [dict(zip(cols, r, strict=False)) for r in rows]

    def concept_search(
        self,
        term: str,
        vocabulary_id: str | None,
        domain_id: str | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 50))
        where = ["c.invalid_reason IS NULL", "c.standard_concept = 'S'"]
        params: list[Any] = []

        where.append("c.concept_name ILIKE %s")
        params.append(f"%{term}%")

        if vocabulary_id:
            where.append("c.vocabulary_id = %s")
            params.append(vocabulary_id)
        if domain_id:
            where.append("c.domain_id = %s")
            params.append(domain_id)

        sql = f"""
            SELECT
              c.concept_id,
              c.concept_name,
              c.vocabulary_id,
              c.domain_id,
              c.concept_class_id
            FROM {self.cfg.schema}.concept c
            WHERE {" AND ".join(where)}
            ORDER BY c.concept_name
            LIMIT %s
        """
        params.append(limit)
        return self._query(sql, tuple(params))

    def condition_cohort_count(
        self,
        condition_concept_id: int,
        start_date: str,
        end_date: str,
        min_age: int | None,
        max_age: int | None,
    ) -> list[dict[str, Any]]:
        start_date = _iso(start_date)
        end_date = _iso(end_date)
        age_where = []
        params: list[Any] = [condition_concept_id, start_date, end_date]

        if min_age is not None:
            age_where.append("EXTRACT(YEAR FROM age(co.condition_start_date, p.birth_datetime)) >= %s")
            params.append(min_age)
        if max_age is not None:
            age_where.append("EXTRACT(YEAR FROM age(co.condition_start_date, p.birth_datetime)) <= %s")
            params.append(max_age)

        age_sql = f" AND {' AND '.join(age_where)}" if age_where else ""
        sql = f"""
            SELECT
              COUNT(DISTINCT co.person_id) AS patient_count,
              COUNT(*) AS event_count
            FROM {self.cfg.schema}.condition_occurrence co
            JOIN {self.cfg.schema}.person p
              ON p.person_id = co.person_id
            WHERE co.condition_concept_id = %s
              AND co.condition_start_date BETWEEN %s AND %s
              {age_sql}
        """
        return self._query(sql, tuple(params))

    def drug_exposure_count(
        self,
        drug_concept_id: int,
        start_date: str,
        end_date: str,
    ) -> list[dict[str, Any]]:
        start_date = _iso(start_date)
        end_date = _iso(end_date)
        sql = f"""
            SELECT
              COUNT(DISTINCT de.person_id) AS patient_count,
              COUNT(*) AS exposure_count
            FROM {self.cfg.schema}.drug_exposure de
            WHERE de.drug_concept_id = %s
              AND de.drug_exposure_start_date BETWEEN %s AND %s
        """
        return self._query(sql, (drug_concept_id, start_date, end_date))

    def monthly_condition_trend(
        self,
        condition_concept_id: int,
        start_date: str,
        end_date: str,
    ) -> list[dict[str, Any]]:
        start_date = _iso(start_date)
        end_date = _iso(end_date)
        sql = f"""
            SELECT
              DATE_TRUNC('month', co.condition_start_date)::date AS month_start,
              COUNT(DISTINCT co.person_id) AS patient_count,
              COUNT(*) AS event_count
            FROM {self.cfg.schema}.condition_occurrence co
            WHERE co.condition_concept_id = %s
              AND co.condition_start_date BETWEEN %s AND %s
            GROUP BY 1
            ORDER BY 1
        """
        return self._query(sql, (condition_concept_id, start_date, end_date))


class LocalTraceWriter(TracingProcessor):
    def __init__(self, out_path: str):
        self.out_path = out_path
        self.traces: list[dict[str, Any]] = []
        self.spans: list[dict[str, Any]] = []

    def on_trace_start(self, trace) -> None:  # type: ignore[no-untyped-def]
        self.traces.append(
            {"event": "start", "trace_id": trace.trace_id, "name": trace.name}
        )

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


def build_tools(db: OmopDb) -> list[Any]:
    @function_tool
    def omop_concept_search(
        term: str,
        vocabulary_id: str = "",
        domain_id: str = "",
        limit: int = 10,
    ) -> str:
        """
        Find standard OMOP concepts by name, optionally filtered by vocabulary/domain.
        Use this before cohort queries when concept_id is unknown.
        """
        rows = db.concept_search(
            term=term,
            vocabulary_id=vocabulary_id or None,
            domain_id=domain_id or None,
            limit=limit,
        )
        return json.dumps({"results": rows})

    @function_tool
    def omop_condition_cohort_count(
        condition_concept_id: int | None,
        start_date: str,
        end_date: str,
        min_age: int | str | None = -1,
        max_age: int | str | None = -1,
    ) -> str:
        """
        Count patients/events with a condition concept in a date window.
        Dates must be YYYY-MM-DD.
        """
        concept_id = _opt_int(condition_concept_id)
        if concept_id is None:
            return json.dumps(
                {
                    "error": "condition_concept_id is required. Call omop_concept_search first and pass a valid concept_id."
                }
            )

        min_age_i = _opt_int(min_age)
        max_age_i = _opt_int(max_age)

        rows = db.condition_cohort_count(
            condition_concept_id=concept_id,
            start_date=start_date,
            end_date=end_date,
            min_age=None if min_age_i is None or min_age_i < 0 else min_age_i,
            max_age=None if max_age_i is None or max_age_i < 0 else max_age_i,
        )
        return json.dumps(rows[0] if rows else {})

    @function_tool
    def omop_drug_exposure_count(
        drug_concept_id: int,
        start_date: str,
        end_date: str,
    ) -> str:
        """
        Count patients/exposures for a drug concept in a date window.
        """
        rows = db.drug_exposure_count(
            drug_concept_id=drug_concept_id,
            start_date=start_date,
            end_date=end_date,
        )
        return json.dumps(rows[0] if rows else {})

    @function_tool
    def omop_monthly_condition_trend(
        condition_concept_id: int,
        start_date: str,
        end_date: str,
    ) -> str:
        """
        Return monthly condition trend (unique patients + event counts).
        """
        rows = db.monthly_condition_trend(
            condition_concept_id=condition_concept_id,
            start_date=start_date,
            end_date=end_date,
        )
        return json.dumps({"rows": rows})

    return [
        omop_concept_search,
        omop_condition_cohort_count,
        omop_drug_exposure_count,
        omop_monthly_condition_trend,
    ]


async def run(query: str) -> None:
    cfg = OmopConfig(dsn=_must_env("OMOP_DSN"), schema=OMOP_SCHEMA)
    db = OmopDb(cfg)
    tools = build_tools(db)

    if LOCAL_TRACE_PATH:
        # Keeps default OpenAI trace exporter active while also saving local JSON trace.
        add_trace_processor(LocalTraceWriter(LOCAL_TRACE_PATH))

    client = AsyncOpenAI(base_url=BASE_URL, api_key="ollama")
    model = OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client)

    agent = Agent(
        name="OmopAnalyst",
        instructions=(
            "You are an OMOP CDM analyst. Use tools for all numeric claims. "
            "Never invent concept IDs. If concept_id is missing, call omop_concept_search first. "
            "For counts/trends, report both numerator and date window."
        ),
        model=model,
        tools=tools,
        model_settings=ModelSettings(extra_body={"think": True}) if AGENT_THINK else None,
    )

    result = await Runner.run(agent, query)
    final_text = str(result.final_output or "")

    # In think-enabled mode, some responses can contain reasoning but no content/tool call.
    # Surface that explicitly so debugging is easier.
    reasoning_preview = ""
    if not final_text.strip():
        for resp in result.raw_responses:
            for out in resp.output:
                if hasattr(out, "model_dump"):
                    data = out.model_dump()
                    reasoning = data.get("reasoning") or ""
                    if reasoning:
                        reasoning_preview = reasoning[:800]
                        break
            if reasoning_preview:
                break

    print("\nMODEL:")
    print(f"- {MODEL_NAME}")
    print(f"- think_enabled={AGENT_THINK}")
    print("\nTOOLS PROVIDED TO AGENT:")
    for t in tools:
        print(f"- {t.name}")

    print("\nFINAL OUTPUT:\n")
    print(final_text)
    if not final_text.strip() and reasoning_preview:
        print("\nWARNING: empty final output with non-empty reasoning trace.")
        print("Reasoning preview:\n")
        print(reasoning_preview)
    print("\nTOOL CALLS:")
    for item in result.new_items:
        if item.type == "tool_call_item":
            print(f"- {item.raw_item.name}({item.raw_item.arguments})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: uv run python omop_agent/run_omop_agent.py '<your OMOP query>'")
        sys.exit(1)
    asyncio.run(run(sys.argv[1]))
