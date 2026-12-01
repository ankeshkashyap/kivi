"""Offline tests for the sandboxed DuckDB analytical engine (Day 11, Subgoal 2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from analytics.engine import AnalyticalValidationError, execute_analytical_plan
from analytics.schema_inspector import inspect_csv_bytes
from schemas import AnalyticalAggregation, AnalyticalFilter, AnalyticalPlan


def _write_csv(tmp_path: Path, name: str, content: str) -> tuple[Path, list[dict]]:
    raw = content.encode("utf-8")
    _, _, schema = inspect_csv_bytes(raw)
    path = tmp_path / name
    path.write_bytes(raw)
    return path, schema


def test_engine_summary_and_missing_values(tmp_path: Path):
    """summary and missing_values compute accurate stats and chart specs."""
    path, schema = _write_csv(
        tmp_path,
        "sales.csv",
        "region,revenue,units\n"
        "US,100,2\n"
        "US,200,4\n"
        "EU,,1\n",
    )

    summary = execute_analytical_plan(path, schema, AnalyticalPlan(operation="summary"))
    assert summary.summary_metrics == {"total_rows": 3, "column_count": 3}
    by_col = {r["column"]: r for r in summary.rows}
    assert by_col["revenue"]["mean"] == pytest.approx(150.0)
    assert by_col["revenue"]["min"] == pytest.approx(100.0)
    assert by_col["revenue"]["max"] == pytest.approx(200.0)
    assert by_col["region"]["top_values"][0] == {"value": "US", "count": 2}

    missing = execute_analytical_plan(
        path, schema, AnalyticalPlan(operation="missing_values")
    )
    assert missing.chart is not None
    assert missing.chart.chart_type == "bar"
    miss_map = {r["column"]: r for r in missing.rows}
    assert miss_map["revenue"]["null_count"] == 1
    assert miss_map["revenue"]["null_pct"] == pytest.approx(33.33)


def test_engine_groupby_aggregate_filters_sorting_and_chart_spec(tmp_path: Path):
    """groupby_aggregate applies filters, sorting, and builds a bar ChartSpec."""
    path, schema = _write_csv(
        tmp_path,
        "orders.csv",
        "region,category,amount\n"
        "US,Books,10\n"
        "US,Tech,50\n"
        "EU,Tech,30\n"
        "APAC,Tech,20\n",
    )

    plan = AnalyticalPlan(
        operation="groupby_aggregate",
        group_by=["region"],
        aggregations=[
            AnalyticalAggregation(column="amount", function="sum", alias="total_amount")
        ],
        filters=[
            AnalyticalFilter(column="category", operator="==", value="Tech"),
            AnalyticalFilter(column="region", operator="in", value=["US", "EU"]),
        ],
        sort_by="total_amount",
        sort_order="desc",
    )
    res = execute_analytical_plan(path, schema, plan)
    assert res.rows == [
        {"region": "US", "total_amount": 50.0},
        {"region": "EU", "total_amount": 30.0},
    ]
    assert res.chart is not None
    assert res.chart.chart_type == "bar"
    assert res.chart.x_key == "region"
    assert res.chart.y_keys == ["total_amount"]


def test_engine_trend_and_empty_filter_result(tmp_path: Path):
    """trend orders chronologically and produces line ChartSpec; empty filters return []."""
    path, schema = _write_csv(
        tmp_path,
        "ts.csv",
        "day,visits\n"
        "2026-01-02,20\n"
        "2026-01-01,10\n",
    )

    trend = execute_analytical_plan(
        path,
        schema,
        AnalyticalPlan(
            operation="trend",
            target_column="day",
            aggregations=[AnalyticalAggregation(column="visits", function="sum")],
        ),
    )
    assert len(trend.rows) == 2
    assert trend.rows[0]["day"] == "2026-01-01"
    assert trend.chart is not None
    assert trend.chart.chart_type == "line"

    empty = execute_analytical_plan(
        path,
        schema,
        AnalyticalPlan(
            operation="groupby_aggregate",
            group_by=["day"],
            filters=[AnalyticalFilter(column="visits", operator=">", value=9999)],
        ),
    )
    assert empty.rows == []
    assert empty.row_count == 0
    assert empty.chart is None


def test_engine_anomalies_iqr_and_all_null_edge_case(tmp_path: Path):
    """anomalies detects IQR outliers and handles all-null numeric columns cleanly."""
    path, schema = _write_csv(
        tmp_path,
        "metrics.csv",
        "id,latency_ms\n"
        "1,10\n2,11\n3,12\n4,10\n5,11\n6,500\n",
    )
    res = execute_analytical_plan(
        path,
        schema,
        AnalyticalPlan(operation="anomalies", target_column="latency_ms"),
    )
    assert res.summary_metrics["outlier_count"] == 1
    assert res.rows[0]["latency_ms"] == 500

    # All-null after filtering -> clean zero-outlier response
    empty_res = execute_analytical_plan(
        path,
        schema,
        AnalyticalPlan(
            operation="anomalies",
            target_column="latency_ms",
            filters=[AnalyticalFilter(column="id", operator="==", value=999)],
        ),
    )
    assert empty_res.summary_metrics["outlier_count"] == 0
    assert empty_res.rows == []


def test_engine_rejects_invalid_columns_types_and_sql_injection_payloads(
    tmp_path: Path,
):
    """Rejects unknown columns, non-numeric sum/anomalies, and SQL-injection names."""
    path, schema = _write_csv(
        tmp_path,
        "safe.csv",
        "name,score\nAlice,10\nBob,20\n",
    )

    with pytest.raises(AnalyticalValidationError, match="Unknown"):
        execute_analytical_plan(
            path,
            schema,
            AnalyticalPlan(
                operation="aggregate",
                aggregations=[
                    AnalyticalAggregation(
                        column='score"; DROP TABLE dataset; --', function="sum"
                    )
                ],
            ),
        )

    with pytest.raises(AnalyticalValidationError, match="numeric"):
        execute_analytical_plan(
            path,
            schema,
            AnalyticalPlan(
                operation="aggregate",
                aggregations=[AnalyticalAggregation(column="name", function="sum")],
            ),
        )

    with pytest.raises(AnalyticalValidationError, match="numeric"):
        execute_analytical_plan(
            path,
            schema,
            AnalyticalPlan(operation="anomalies", target_column="name"),
        )

    # SQL-injection-like filter value is safely bound as a literal parameter
    inj = execute_analytical_plan(
        path,
        schema,
        AnalyticalPlan(
            operation="aggregate",
            filters=[
                AnalyticalFilter(
                    column="name",
                    operator="==",
                    value="Alice' OR '1'='1",
                )
            ],
        ),
    )
    assert inj.rows == [{"row_count": 0}]
