"""Sandboxed, read-only DuckDB analytical execution engine over typed plans."""

from __future__ import annotations

import math
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Sequence

import duckdb

from schemas import (
    AnalyticalFilter,
    AnalyticalPlan,
    AnalyticalResult,
    ChartSpec,
)

_AGG_SQL = {
    "sum": "SUM",
    "mean": "AVG",
    "min": "MIN",
    "max": "MAX",
    "count": "COUNT",
    "median": "MEDIAN",
}
_NUMERIC_ONLY_AGGS = {"sum", "mean", "median"}
_CMP_OPS = {"==": "=", "!=": "!=", ">": ">", ">=": ">=", "<": "<", "<=": "<="}


class AnalyticalValidationError(Exception):
    """Raised when an AnalyticalPlan violates the dataset schema or types."""


def _quote_ident(name: str) -> str:
    """Safely double-quote a SQL identifier for DuckDB."""
    return '"' + name.replace('"', '""') + '"'


def _json_safe(val: Any) -> Any:
    """Convert DuckDB/Python numeric and temporal types to JSON-safe values."""
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, Decimal):
        val = float(val)
    if isinstance(val, float):
        return round(val, 6) if math.isfinite(val) else None
    if isinstance(val, (datetime, date)):
        return val.isoformat()
    return val


def _build_schema_map(columns_schema: Sequence[Any]) -> dict[str, dict[str, Any]]:
    schema_map: dict[str, dict[str, Any]] = {}
    for col in columns_schema:
        if isinstance(col, dict):
            schema_map[col["name"]] = col
        else:
            schema_map[col.name] = col.model_dump()
    return schema_map


def _validate_plan(
    plan: AnalyticalPlan,
    schema_map: dict[str, dict[str, Any]],
) -> None:
    """Validate all referenced columns, operators, and types before execution."""
    for flt in plan.filters:
        if flt.column not in schema_map:
            raise AnalyticalValidationError(
                f"Unknown filter column: '{flt.column}'."
            )
        if flt.operator == "in" and not isinstance(flt.value, (list, tuple, set)):
            raise AnalyticalValidationError(
                "Filter operator 'in' requires a list of values."
            )

    for col in plan.group_by:
        if col not in schema_map:
            raise AnalyticalValidationError(f"Unknown group_by column: '{col}'.")

    if plan.target_column is not None and plan.target_column not in schema_map:
        raise AnalyticalValidationError(
            f"Unknown target column: '{plan.target_column}'."
        )

    for agg in plan.aggregations:
        if agg.column not in schema_map:
            raise AnalyticalValidationError(
                f"Unknown aggregation column: '{agg.column}'."
            )
        logical_type = schema_map[agg.column]["logical_type"]
        if agg.function in _NUMERIC_ONLY_AGGS and logical_type != "numeric":
            raise AnalyticalValidationError(
                f"Aggregation '{agg.function}' requires a numeric column, "
                f"but '{agg.column}' has type '{logical_type}'."
            )

    if plan.operation == "groupby_aggregate" and not plan.group_by:
        raise AnalyticalValidationError(
            "Operation 'groupby_aggregate' requires at least one group_by column."
        )

    if plan.operation == "trend":
        x_col = plan.group_by[0] if plan.group_by else plan.target_column
        if not x_col:
            raise AnalyticalValidationError(
                "Operation 'trend' requires a target_column or group_by column."
            )

    if plan.operation == "anomalies":
        target = plan.target_column
        if not target:
            raise AnalyticalValidationError(
                "Operation 'anomalies' requires a numeric target_column."
            )
        if schema_map[target]["logical_type"] != "numeric":
            raise AnalyticalValidationError(
                f"Operation 'anomalies' requires a numeric column, "
                f"but '{target}' has type '{schema_map[target]['logical_type']}'."
            )


def _build_where(filters: Sequence[AnalyticalFilter]) -> tuple[str, list[Any]]:
    """Compile validated filters into a parameterized WHERE clause."""
    if not filters:
        return "", []

    clauses: list[str] = []
    params: list[Any] = []
    for flt in filters:
        ident = _quote_ident(flt.column)
        if flt.operator in _CMP_OPS:
            clauses.append(f"{ident} {_CMP_OPS[flt.operator]} ?")
            params.append(flt.value)
        elif flt.operator == "in":
            vals = list(flt.value)
            if not vals:
                clauses.append("1 = 0")
            else:
                placeholders = ", ".join("?" for _ in vals)
                clauses.append(f"{ident} IN ({placeholders})")
                params.extend(vals)
        elif flt.operator == "contains":
            clauses.append(f"CAST({ident} AS VARCHAR) ILIKE ?")
            params.append(f"%{flt.value}%")

    return "WHERE " + " AND ".join(clauses), params


def _fetch_dicts(
    conn: duckdb.DuckDBPyConnection,
    sql: str,
    params: list[Any],
) -> tuple[list[str], list[dict[str, Any]]]:
    cursor = conn.execute(sql, params)
    cols = [desc[0] for desc in (cursor.description or [])]
    raw_rows = cursor.fetchall()
    rows = [
        {col: _json_safe(val) for col, val in zip(cols, raw_row)}
        for raw_row in raw_rows
    ]
    return cols, rows


_NULL_STRS_SQL = (
    "['', 'null', 'NULL', 'none', 'None', 'NA', 'na', 'N/A', 'n/a', 'NaN', 'nan']"
)


def execute_analytical_plan(
    csv_path: str | Path,
    columns_schema: Sequence[Any],
    plan: AnalyticalPlan,
) -> AnalyticalResult:
    """Execute a schema-validated AnalyticalPlan in a memory-capped DuckDB sandbox."""
    schema_map = _build_schema_map(columns_schema)
    _validate_plan(plan, schema_map)
    where_sql, where_params = _build_where(plan.filters)

    conn = duckdb.connect(database=":memory:")
    try:
        conn.execute("SET memory_limit='256MB'")
        conn.execute("SET threads=2")
        escaped_path = str(csv_path).replace("'", "''")
        conn.execute(
            f"CREATE TEMP VIEW dataset AS SELECT * FROM "
            f"read_csv('{escaped_path}', header=true, nullstr={_NULL_STRS_SQL})"
        )

        if plan.operation == "summary":
            return _exec_summary(conn, columns_schema, where_sql, where_params)
        if plan.operation in {"aggregate", "groupby_aggregate"}:
            return _exec_aggregate(conn, plan, where_sql, where_params)
        if plan.operation == "trend":
            return _exec_trend(conn, plan, where_sql, where_params)
        if plan.operation == "missing_values":
            return _exec_missing_values(conn, columns_schema, plan, where_sql, where_params)
        if plan.operation == "anomalies":
            return _exec_anomalies(conn, plan, where_sql, where_params)

        raise AnalyticalValidationError(f"Unsupported operation: '{plan.operation}'.")
    finally:
        conn.close()


def _exec_summary(
    conn: duckdb.DuckDBPyConnection,
    columns_schema: Sequence[Any],
    where_sql: str,
    where_params: list[Any],
) -> AnalyticalResult:
    total_row = conn.execute(
        f"SELECT COUNT(*) FROM dataset {where_sql}", where_params
    ).fetchone()
    total_rows = int(total_row[0]) if total_row else 0

    rows: list[dict[str, Any]] = []
    for col_meta in columns_schema:
        name = col_meta["name"] if isinstance(col_meta, dict) else col_meta.name
        ltype = (
            col_meta["logical_type"]
            if isinstance(col_meta, dict)
            else col_meta.logical_type
        )
        ident = _quote_ident(name)
        if ltype == "numeric":
            stats = conn.execute(
                f"SELECT COUNT({ident}), AVG({ident}), MIN({ident}), MAX({ident}), "
                f"STDDEV_SAMP({ident}) FROM dataset {where_sql}",
                where_params,
            ).fetchone()
            rows.append(
                {
                    "column": name,
                    "logical_type": ltype,
                    "count": int(stats[0]) if stats else 0,
                    "mean": _json_safe(stats[1]) if stats else None,
                    "min": _json_safe(stats[2]) if stats else None,
                    "max": _json_safe(stats[3]) if stats else None,
                    "std": _json_safe(stats[4]) if stats else None,
                    "top_values": None,
                }
            )
        else:
            top = conn.execute(
                f"SELECT CAST({ident} AS VARCHAR) AS val, COUNT(*) AS cnt "
                f"FROM dataset {where_sql} "
                f"{'AND' if where_sql else 'WHERE'} {ident} IS NOT NULL "
                f"GROUP BY val ORDER BY cnt DESC, val ASC LIMIT 3",
                where_params,
            ).fetchall()
            rows.append(
                {
                    "column": name,
                    "logical_type": ltype,
                    "count": total_rows,
                    "mean": None,
                    "min": None,
                    "max": None,
                    "std": None,
                    "top_values": [
                        {"value": r[0], "count": int(r[1])} for r in top
                    ],
                }
            )

    cols = ["column", "logical_type", "count", "mean", "min", "max", "std", "top_values"]
    return AnalyticalResult(
        operation="summary",
        columns=cols,
        rows=rows,
        row_count=len(rows),
        summary_metrics={"total_rows": total_rows, "column_count": len(columns_schema)},
        chart=None,
    )


def _exec_aggregate(
    conn: duckdb.DuckDBPyConnection,
    plan: AnalyticalPlan,
    where_sql: str,
    where_params: list[Any],
) -> AnalyticalResult:
    select_parts = [_quote_ident(c) for c in plan.group_by]
    agg_aliases: list[str] = []

    if plan.aggregations:
        for agg in plan.aggregations:
            alias = (agg.alias or f"{agg.function}_{agg.column}").strip()
            agg_aliases.append(alias)
            sql_fn = _AGG_SQL[agg.function]
            select_parts.append(
                f"{sql_fn}({_quote_ident(agg.column)}) AS {_quote_ident(alias)}"
            )
    else:
        agg_aliases.append("row_count")
        select_parts.append('COUNT(*) AS "row_count"')

    group_sql = (
        "GROUP BY " + ", ".join(_quote_ident(c) for c in plan.group_by)
        if plan.group_by
        else ""
    )

    valid_sort_cols = set(plan.group_by) | set(agg_aliases)
    if plan.sort_by:
        if plan.sort_by not in valid_sort_cols:
            raise AnalyticalValidationError(
                f"Invalid sort_by column '{plan.sort_by}'; must be in output columns."
            )
        order_sql = f"ORDER BY {_quote_ident(plan.sort_by)} {plan.sort_order.upper()}"
    elif plan.group_by:
        order_sql = f"ORDER BY {_quote_ident(agg_aliases[0])} {plan.sort_order.upper()}"
    else:
        order_sql = ""

    sql = (
        f"SELECT {', '.join(select_parts)} FROM dataset "
        f"{where_sql} {group_sql} {order_sql} LIMIT ?"
    )
    cols, rows = _fetch_dicts(conn, sql, [*where_params, plan.limit])

    chart: ChartSpec | None = None
    if plan.operation == "groupby_aggregate" and rows:
        chart = ChartSpec(
            chart_type=plan.chart_type or "bar",
            title=f"{', '.join(agg_aliases)} by {plan.group_by[0]}",
            x_key=plan.group_by[0],
            y_keys=agg_aliases,
            data=rows,
        )

    return AnalyticalResult(
        operation=plan.operation,
        columns=cols,
        rows=rows,
        row_count=len(rows),
        summary_metrics=rows[0] if len(rows) == 1 and not plan.group_by else {},
        chart=chart,
    )


def _exec_trend(
    conn: duckdb.DuckDBPyConnection,
    plan: AnalyticalPlan,
    where_sql: str,
    where_params: list[Any],
) -> AnalyticalResult:
    x_col = plan.group_by[0] if plan.group_by else str(plan.target_column)
    select_parts = [_quote_ident(x_col)]
    agg_aliases: list[str] = []

    if plan.aggregations:
        for agg in plan.aggregations:
            alias = (agg.alias or f"{agg.function}_{agg.column}").strip()
            agg_aliases.append(alias)
            sql_fn = _AGG_SQL[agg.function]
            select_parts.append(
                f"{sql_fn}({_quote_ident(agg.column)}) AS {_quote_ident(alias)}"
            )
    else:
        agg_aliases.append("row_count")
        select_parts.append('COUNT(*) AS "row_count"')

    valid_sort_cols = {x_col, *agg_aliases}
    sort_col = plan.sort_by or x_col
    if sort_col not in valid_sort_cols:
        raise AnalyticalValidationError(f"Invalid sort_by column '{sort_col}'.")
    sort_dir = plan.sort_order.upper() if plan.sort_by else "ASC"

    sql = (
        f"SELECT {', '.join(select_parts)} FROM dataset "
        f"{where_sql} GROUP BY {_quote_ident(x_col)} "
        f"ORDER BY {_quote_ident(sort_col)} {sort_dir} LIMIT ?"
    )
    cols, rows = _fetch_dicts(conn, sql, [*where_params, plan.limit])

    chart = (
        ChartSpec(
            chart_type=plan.chart_type or "line",
            title=f"{', '.join(agg_aliases)} over {x_col}",
            x_key=x_col,
            y_keys=agg_aliases,
            data=rows,
        )
        if rows
        else None
    )
    return AnalyticalResult(
        operation="trend",
        columns=cols,
        rows=rows,
        row_count=len(rows),
        summary_metrics={"periods": len(rows)},
        chart=chart,
    )


def _exec_missing_values(
    conn: duckdb.DuckDBPyConnection,
    columns_schema: Sequence[Any],
    plan: AnalyticalPlan,
    where_sql: str,
    where_params: list[Any],
) -> AnalyticalResult:
    col_names = [
        c["name"] if isinstance(c, dict) else c.name for c in columns_schema
    ]
    null_exprs = [
        f"SUM(CASE WHEN {_quote_ident(name)} IS NULL THEN 1 ELSE 0 END)"
        for name in col_names
    ]
    row = conn.execute(
        f"SELECT COUNT(*), {', '.join(null_exprs)} FROM dataset {where_sql}",
        where_params,
    ).fetchone()
    total_rows = int(row[0]) if row else 0

    rows: list[dict[str, Any]] = []
    for idx, name in enumerate(col_names, start=1):
        null_cnt = int(row[idx] or 0) if row else 0
        pct = round((null_cnt / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
        rows.append(
            {
                "column": name,
                "null_count": null_cnt,
                "null_pct": pct,
            }
        )

    rows.sort(key=lambda r: (-r["null_count"], r["column"]))
    rows = rows[: plan.limit]
    return AnalyticalResult(
        operation="missing_values",
        columns=["column", "null_count", "null_pct"],
        rows=rows,
        row_count=len(rows),
        summary_metrics={"total_rows": total_rows},
        chart=ChartSpec(
            chart_type=plan.chart_type or "bar",
            title="Missing Values by Column",
            x_key="column",
            y_keys=["null_count", "null_pct"],
            data=rows,
        )
        if rows
        else None,
    )


def _exec_anomalies(
    conn: duckdb.DuckDBPyConnection,
    plan: AnalyticalPlan,
    where_sql: str,
    where_params: list[Any],
) -> AnalyticalResult:
    col = str(plan.target_column)
    ident = _quote_ident(col)
    q_row = conn.execute(
        f"SELECT QUANTILE_CONT({ident}, 0.25), QUANTILE_CONT({ident}, 0.75) "
        f"FROM dataset {where_sql}",
        where_params,
    ).fetchone()

    if not q_row or q_row[0] is None or q_row[1] is None:
        return AnalyticalResult(
            operation="anomalies",
            columns=[],
            rows=[],
            row_count=0,
            summary_metrics={
                "column": col,
                "q1": None,
                "q3": None,
                "iqr": None,
                "lower_bound": None,
                "upper_bound": None,
                "outlier_count": 0,
            },
            chart=None,
        )

    q1 = float(q_row[0])
    q3 = float(q_row[1])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    conj = "AND" if where_sql else "WHERE"
    outlier_where = f"{where_sql} {conj} ({ident} < ? OR {ident} > ?)"
    outlier_params = [*where_params, lower, upper]

    cnt_row = conn.execute(
        f"SELECT COUNT(*) FROM dataset {outlier_where}", outlier_params
    ).fetchone()
    outlier_count = int(cnt_row[0]) if cnt_row else 0

    cols, rows = _fetch_dicts(
        conn,
        f"SELECT * FROM dataset {outlier_where} ORDER BY {ident} DESC LIMIT ?",
        [*outlier_params, plan.limit],
    )
    return AnalyticalResult(
        operation="anomalies",
        columns=cols,
        rows=rows,
        row_count=len(rows),
        summary_metrics={
            "column": col,
            "q1": _json_safe(q1),
            "q3": _json_safe(q3),
            "iqr": _json_safe(iqr),
            "lower_bound": _json_safe(lower),
            "upper_bound": _json_safe(upper),
            "outlier_count": outlier_count,
        },
        chart=None,
    )
