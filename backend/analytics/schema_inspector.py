"""CSV validation and column-level schema/type inspection."""

from __future__ import annotations

import csv
import io
import math
from datetime import datetime
from typing import Any

_NULL_TOKENS = {"", "null", "none", "na", "n/a", "nan"}
_BOOL_TOKENS = {"true", "false", "yes", "no"}
_DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%d-%m-%Y")


class CsvValidationError(Exception):
    """Raised when an uploaded CSV fails encoding, header, or row validation."""


def _is_null(val: str) -> bool:
    return val.strip().lower() in _NULL_TOKENS


def _is_int(val: str) -> bool:
    try:
        int(val)
        return True
    except ValueError:
        return False


def _is_float(val: str) -> bool:
    try:
        num = float(val)
        return math.isfinite(num)
    except ValueError:
        return False


def _is_datetime(val: str) -> bool:
    try:
        datetime.fromisoformat(val)
        return True
    except ValueError:
        pass
    for fmt in _DATE_FORMATS:
        try:
            datetime.strptime(val, fmt)
            return True
        except ValueError:
            continue
    return False


def _infer_column_types(non_null: list[str]) -> tuple[str, str]:
    """Return (dtype, logical_type) for a list of non-null string values."""
    if not non_null:
        return "string", "text"

    lowered = [v.lower() for v in non_null]
    if all(v in _BOOL_TOKENS for v in lowered):
        return "bool", "boolean"
    if all(_is_int(v) for v in non_null):
        return "int64", "numeric"
    if all(_is_float(v) for v in non_null):
        return "float64", "numeric"
    if all(_is_datetime(v) for v in non_null):
        return "datetime64", "datetime"

    distinct = len(set(non_null))
    if distinct <= 10 or (distinct <= 20 and distinct < len(non_null)):
        return "string", "categorical"
    return "string", "text"


def _normalize_headers(raw_headers: list[str]) -> list[str]:
    """Trim whitespace, fill blank headers, and deduplicate column names."""
    seen: dict[str, int] = {}
    normalized: list[str] = []
    for idx, raw in enumerate(raw_headers):
        base = raw.strip() or f"column_{idx + 1}"
        count = seen.get(base, 0) + 1
        seen[base] = count
        normalized.append(base if count == 1 else f"{base}_{count}")
    return normalized


def inspect_csv_bytes(raw_bytes: bytes) -> tuple[int, int, list[dict[str, Any]]]:
    """Validate CSV bytes and return (row_count, column_count, columns_schema)."""
    if not raw_bytes or not raw_bytes.strip():
        raise CsvValidationError("Uploaded CSV file is empty.")
    if b"\x00" in raw_bytes:
        raise CsvValidationError("CSV file contains invalid binary null bytes.")

    text: str | None = None
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            text = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise CsvValidationError("CSV file must be valid UTF-8 encoded text.")

    try:
        rows = list(csv.reader(io.StringIO(text)))
    except csv.Error as exc:
        raise CsvValidationError(f"Malformed CSV content: {exc}") from exc

    if not rows:
        raise CsvValidationError("CSV file has no header row.")

    headers = _normalize_headers(rows[0])
    data_rows = [
        row for row in rows[1:] if any(cell.strip() for cell in row)
    ]
    if not data_rows:
        raise CsvValidationError("CSV file must contain at least one data row.")

    col_count = len(headers)
    columns_schema: list[dict[str, Any]] = []

    for col_idx, col_name in enumerate(headers):
        null_count = 0
        non_null: list[str] = []
        for row in data_rows:
            cell = row[col_idx].strip() if col_idx < len(row) else ""
            if _is_null(cell):
                null_count += 1
            else:
                non_null.append(cell)

        dtype, logical_type = _infer_column_types(non_null)
        samples: list[str] = []
        seen_samples: set[str] = set()
        for val in non_null:
            if val not in seen_samples:
                seen_samples.add(val)
                samples.append(val[:100])
                if len(samples) >= 3:
                    break

        columns_schema.append(
            {
                "name": col_name,
                "dtype": dtype,
                "logical_type": logical_type,
                "null_count": null_count,
                "distinct_count": len(set(non_null)),
                "sample_values": samples,
            }
        )

    return len(data_rows), col_count, columns_schema
