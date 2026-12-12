"""Read-only guardrailed SQLite query validator, executor, and audit logger."""

from __future__ import annotations

import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import MAX_SQL_ROWS, SMALL_SAMPLE_THRESHOLD, SQL_TIMEOUT_SECONDS
from src.ingestion import get_schema_info


FORBIDDEN_SQL_KEYWORDS = (
    "DROP",
    "DELETE",
    "UPDATE",
    "INSERT",
    "ALTER",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "CREATE",
    "REPLACE",
    "VACUUM",
    "REINDEX",
    "TRUNCATE",
    "EXEC",
    "GRANT",
    "REVOKE",
)

COUNT_COLUMN_HINTS = {
    "n",
    "cnt",
    "count",
    "total",
    "students",
    "student_count",
    "total_students",
    "placed_count",
    "unplaced_count",
    "group_size",
}


class SQLValidationError(ValueError):
    """Raised when generated or user SQL violates read-only or schema guardrails."""


class SQLAuditLogger:
    """In-memory + serializable audit trail of every SQL query executed (AC5)."""

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []

    def clear(self) -> None:
        self.entries = []

    def record(self, entry: dict[str, Any]) -> None:
        self.entries.append(entry)

    def get_all(self) -> list[dict[str, Any]]:
        return list(self.entries)


def _strip_sql_comments_and_strings(sql: str) -> tuple[str, str]:
    """Return (comment-stripped SQL, string-literal-masked SQL) for safe keyword scanning."""
    no_block = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", " ", no_block)
    cleaned = no_line.strip()
    masked = re.sub(r"'([^']|'')*'", "''", cleaned)
    masked = re.sub(r'"([^"]|"")*"', '""', masked)
    return cleaned, masked


def validate_sql(sql: str, schema_info: dict[str, list[dict[str, str]]] | None = None) -> str:
    """Validate that SQL is read-only SELECT/WITH and references valid schema objects."""
    if not sql or not sql.strip():
        raise SQLValidationError("SQL query is empty.")

    cleaned, masked = _strip_sql_comments_and_strings(sql)
    # Allow a single trailing semicolon, reject multiple statements
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if masked.endswith(";"):
        masked = masked[:-1].strip()

    if ";" in masked:
        raise SQLValidationError("Multiple SQL statements are not allowed.")

    upper_masked = masked.upper()
    if not (upper_masked.startswith("SELECT") or upper_masked.startswith("WITH")):
        raise SQLValidationError(
            "Security guardrail: only read-only SELECT queries are allowed (destructive or write statements are blocked)."
        )

    for kw in FORBIDDEN_SQL_KEYWORDS:
        if re.search(rf"\b{kw}\b", upper_masked):
            raise SQLValidationError(
                f"Security guardrail: forbidden SQL keyword '{kw}' is blocked in read-only mode."
            )

    if schema_info:
        allowed_objects = {name.lower() for name in schema_info.keys()}
        # Extract CTE names from WITH clause if any
        cte_names = {
            m.lower()
            for m in re.findall(r"(?:\bWITH\b|,)\s*([a-zA-Z_][a-zA-Z0-9_]*)\s+AS\s*\(", masked, flags=re.IGNORECASE)
        }
        referenced = re.findall(r"\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)", masked, flags=re.IGNORECASE)
        for tbl in referenced:
            if tbl.lower() not in allowed_objects and tbl.lower() not in cte_names:
                raise SQLValidationError(
                    f"Schema guardrail: table or view '{tbl}' does not exist. "
                    f"Available objects: {', '.join(sorted(schema_info.keys()))}."
                )

    # Enforce row cap if no LIMIT present (skip pure aggregate queries without GROUP BY? Safe to wrap or append LIMIT)
    if not re.search(r"\bLIMIT\s+\d+\b", upper_masked):
        cleaned = f"SELECT * FROM ({cleaned}) AS _bounded_query LIMIT {MAX_SQL_ROWS}"

    return cleaned


def _detect_small_samples(columns: list[str], rows: list[dict[str, Any]]) -> list[str]:
    """Flag rows whose group/sample count is below SMALL_SAMPLE_THRESHOLD (Guardrail 7.3)."""
    warnings: list[str] = []
    count_cols = [c for c in columns if c.lower() in COUNT_COLUMN_HINTS]
    if not count_cols:
        return warnings

    label_cols = [c for c in columns if c not in count_cols]
    for row in rows:
        for c_col in count_cols:
            val = row.get(c_col)
            if isinstance(val, (int, float)) and 0 < val < SMALL_SAMPLE_THRESHOLD:
                label = ", ".join(f"{lc}={row.get(lc)}" for lc in label_cols[:2]) or "group"
                warnings.append(
                    f"Small sample warning (n={int(val)} < {SMALL_SAMPLE_THRESHOLD}) for {label}; interpret with caution."
                )
                break
    return warnings


def run_sql(
    sql: str,
    db_path: Path,
    audit_logger: SQLAuditLogger | None = None,
    query_id: str | None = None,
    question: str | None = None,
) -> dict[str, Any]:
    """Validate and execute SQL in strict read-only mode against SQLite."""
    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found: {db_path}")

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=SQL_TIMEOUT_SECONDS)
    conn.row_factory = sqlite3.Row
    try:
        schema_info = get_schema_info(conn)
        safe_sql = validate_sql(sql, schema_info=schema_info)

        start_time = time.perf_counter()

        def _progress_abort() -> int:
            if (time.perf_counter() - start_time) > SQL_TIMEOUT_SECONDS:
                return 1
            return 0

        conn.set_progress_handler(_progress_abort, 1000)

        cursor = conn.execute(safe_sql)
        raw_rows = cursor.fetchmany(MAX_SQL_ROWS)
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        rows: list[dict[str, Any]] = []
        for r in raw_rows:
            row_dict: dict[str, Any] = {}
            for col in columns:
                v = r[col]
                if isinstance(v, float):
                    row_dict[col] = round(v, 2)
                else:
                    row_dict[col] = v
            rows.append(row_dict)

        warnings = _detect_small_samples(columns, rows)
        qid = query_id or f"Q{len(audit_logger.entries) + 1 if audit_logger else 1}"

        result = {
            "query_id": qid,
            "question": question or "",
            "sql": sql.strip(),
            "executed_sql": safe_sql,
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "execution_ms": elapsed_ms,
            "small_sample_warnings": warnings,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        if audit_logger is not None:
            audit_logger.record(
                {
                    "query_id": qid,
                    "question": result["question"],
                    "sql": result["sql"],
                    "row_count": result["row_count"],
                    "execution_ms": elapsed_ms,
                    "small_sample_warnings": warnings,
                    "sample_rows": rows[:5],
                    "timestamp": result["timestamp"],
                }
            )

        return result
    finally:
        conn.close()
