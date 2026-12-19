"""Natural-language CSV query planner and grounded result explainer."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from pydantic import ValidationError

from analytics.engine import execute_analytical_plan
from config import settings
from generation.llm_client import LLMError, generate_text
from models import CsvDataset
from schemas import AnalyticalPlan, AnalyticalResult, CsvQueryResponse

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

ANALYTICAL_PLAN_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "operation": {
            "type": "STRING",
            "enum": [
                "summary",
                "aggregate",
                "groupby_aggregate",
                "trend",
                "missing_values",
                "anomalies",
            ],
        },
        "target_column": {"type": "STRING", "nullable": True},
        "group_by": {"type": "ARRAY", "items": {"type": "STRING"}},
        "aggregations": {
            "type": "ARRAY",
            "description": (
                "Required list of aggregations. Must be non-empty when operation is "
                "'groupby_aggregate' or 'aggregate'. Use [] only for operations that "
                "need no aggregation (such as 'summary', 'missing_values', or 'anomalies')."
            ),
            "items": {
                "type": "OBJECT",
                "properties": {
                    "column": {"type": "STRING"},
                    "function": {
                        "type": "STRING",
                        "enum": ["sum", "mean", "min", "max", "count", "median"],
                    },
                    "alias": {"type": "STRING", "nullable": True},
                },
                "required": ["column", "function"],
            },
        },
        "filters": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "column": {"type": "STRING"},
                    "operator": {
                        "type": "STRING",
                        "enum": ["==", "!=", ">", ">=", "<", "<=", "in", "contains"],
                    },
                    "value": {"type": "STRING"},
                },
                "required": ["column", "operator", "value"],
            },
        },
        "sort_by": {"type": "STRING", "nullable": True},
        "sort_order": {"type": "STRING", "enum": ["asc", "desc"]},
        "limit": {"type": "INTEGER"},
        "chart_type": {
            "type": "STRING",
            "enum": ["bar", "line", "pie", "table"],
            "nullable": True,
        },
    },
    "required": ["operation", "aggregations"],
}

_PLAN_SYSTEM_INSTRUCTION = (
    "You are Kivi's data analyst planner. Translate the user's question into a "
    "strict JSON AnalyticalPlan using ONLY column names from the provided schema.\n"
    "Rules:\n"
    "1. Never write SQL or Python code.\n"
    "2. Only use numeric aggregations (sum, mean, median) and `anomalies` on "
    "columns whose logical_type is `numeric`.\n"
    "3. Use `groupby_aggregate` when grouping by a categorical/text column, "
    "`trend` when aggregating over a datetime/ordered column, `missing_values` "
    "for null analysis, `anomalies` for outlier detection, and `summary` for "
    "dataset overviews.\n"
    "4. When `operation` is `groupby_aggregate` or `aggregate`, `aggregations` "
    "MUST be non-empty and must use `function` values from the exact enum "
    "(`sum`, `mean`, `min`, `max`, `count`, `median`). Use `aggregations: []` only "
    "for operations that need no aggregation (`summary`, `missing_values`, `anomalies`).\n"
    "Examples:\n"
    '- Question: "Which model achieved the highest average f1_score, and which achieved the lowest?"\n'
    '  Plan: {"operation": "groupby_aggregate", "group_by": ["model"], '
    '"aggregations": [{"column": "f1_score", "function": "mean", "alias": "mean_f1_score"}], '
    '"sort_by": "mean_f1_score", "sort_order": "desc", "chart_type": "bar"}\n'
    '- Question: "Total revenue by region"\n'
    '  Plan: {"operation": "groupby_aggregate", "group_by": ["region"], '
    '"aggregations": [{"column": "revenue", "function": "sum", "alias": "sum_revenue"}], '
    '"sort_by": "sum_revenue", "sort_order": "desc", "chart_type": "bar"}'
)

_METRIC_AGG_RE = re.compile(
    r"\b(average|avg|mean|sum|total|median|minimum|min|maximum|max|highest|lowest)\b",
    re.IGNORECASE,
)

_EXPLAIN_SYSTEM_INSTRUCTION = (
    "You are Kivi's data analyst. Explain the computed analytical result in 1-3 "
    "clear, concise sentences using ONLY the numbers and labels present in the "
    "computed JSON result. Never invent or extrapolate figures."
)


class AnalyticalPlanParseError(Exception):
    """Raised when the LLM returns an unparseable or schema-invalid plan."""


def _fallback_explanation(result: AnalyticalResult) -> str:
    """Return a deterministic fallback summary when Gemini explanation degrades."""
    base = f"Computed '{result.operation}' returning {result.row_count} row(s)."
    if result.summary_metrics:
        metrics_str = ", ".join(
            f"{k}={v}" for k, v in list(result.summary_metrics.items())[:5]
        )
        return f"{base} Summary metrics: {metrics_str}."
    return base


def query_csv_dataset(dataset: CsvDataset, question: str) -> CsvQueryResponse:
    """Plan, execute, and explain a natural-language question over a CsvDataset."""
    schema_summary = [
        {
            "name": col["name"],
            "logical_type": col["logical_type"],
            "sample_values": col.get("sample_values", []),
        }
        for col in dataset.columns_schema
    ]
    plan_prompt = (
        f"Dataset: {dataset.name} ({dataset.row_count} rows)\n"
        f"Columns schema: {json.dumps(schema_summary)}\n\n"
        f"Question: {question}"
    )

def _parse_plan(raw_plan: str) -> AnalyticalPlan:
    cleaned = _FENCE_RE.sub("", raw_plan.strip()).strip()
    try:
        parsed = json.loads(cleaned)
        return AnalyticalPlan.model_validate(parsed)
    except (ValueError, TypeError, ValidationError) as exc:
        raise AnalyticalPlanParseError(
            "Model produced an invalid analytical plan."
        ) from exc


def _is_missing_metric_aggregations(plan: AnalyticalPlan, question: str) -> bool:
    return (
        plan.operation in {"aggregate", "groupby_aggregate"}
        and not plan.aggregations
        and (plan.target_column is not None or bool(_METRIC_AGG_RE.search(question)))
    )


def query_csv_dataset(dataset: CsvDataset, question: str) -> CsvQueryResponse:
    """Plan, execute, and explain a natural-language question over a CsvDataset."""
    schema_summary = [
        {
            "name": col["name"],
            "logical_type": col["logical_type"],
            "sample_values": col.get("sample_values", []),
        }
        for col in dataset.columns_schema
    ]
    plan_prompt = (
        f"Dataset: {dataset.name} ({dataset.row_count} rows)\n"
        f"Columns schema: {json.dumps(schema_summary)}\n\n"
        f"Question: {question}"
    )

    raw_plan = generate_text(
        plan_prompt,
        system_instruction=_PLAN_SYSTEM_INSTRUCTION,
        model=settings.gemini_generation_model,
        temperature=0.0,
        max_output_tokens=512,
        response_mime_type="application/json",
        response_schema=ANALYTICAL_PLAN_SCHEMA,
    )
    plan = _parse_plan(raw_plan)

    if _is_missing_metric_aggregations(plan, question):
        numeric_cols = [
            col["name"]
            for col in dataset.columns_schema
            if col.get("logical_type") == "numeric"
        ]
        repair_prompt = (
            f"{plan_prompt}\n\n"
            f"Previous invalid plan: {raw_plan.strip()}\n"
            "Validation error: Your previous JSON omitted 'aggregations'. "
            "Return a valid JSON AnalyticalPlan with explicit non-empty 'aggregations' "
            "(e.g., function: 'mean') using the dataset's numeric columns: "
            f"{json.dumps(numeric_cols)}."
        )
        repaired_raw = generate_text(
            repair_prompt,
            system_instruction=_PLAN_SYSTEM_INSTRUCTION,
            model=settings.gemini_generation_model,
            temperature=0.0,
            max_output_tokens=512,
            response_mime_type="application/json",
            response_schema=ANALYTICAL_PLAN_SCHEMA,
        )
        plan = _parse_plan(repaired_raw)
        if _is_missing_metric_aggregations(plan, question):
            raise AnalyticalPlanParseError(
                "Model omitted required metric aggregations for this analytical question."
            )

    result = execute_analytical_plan(
        csv_path=dataset.storage_path,
        columns_schema=dataset.columns_schema,
        plan=plan,
    )

    explain_payload = {
        "operation": result.operation,
        "columns": result.columns,
        "rows": result.rows[:25],
        "row_count": result.row_count,
        "summary_metrics": result.summary_metrics,
    }
    explain_prompt = (
        f"Question: {question}\n"
        f"Computed result: {json.dumps(explain_payload)}"
    )

    try:
        explanation = generate_text(
            explain_prompt,
            system_instruction=_EXPLAIN_SYSTEM_INSTRUCTION,
            model=settings.gemini_generation_model,
            temperature=0.2,
            max_output_tokens=256,
        )
        explanation_degraded = False
    except LLMError as exc:
        logger.warning(
            "CSV result explanation degraded (%s); returning fallback summary.",
            type(exc).__name__,
        )
        explanation = _fallback_explanation(result)
        explanation_degraded = True

    return CsvQueryResponse(
        dataset_id=dataset.id,
        question=question,
        plan=plan,
        columns=result.columns,
        rows=result.rows,
        row_count=result.row_count,
        summary_metrics=result.summary_metrics,
        chart=result.chart,
        explanation=explanation,
        explanation_degraded=explanation_degraded,
    )
