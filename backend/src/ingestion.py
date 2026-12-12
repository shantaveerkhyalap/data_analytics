"""Data validation, profiling, column mapping, cleaning, and 3NF SQLite DBMS loading."""

from __future__ import annotations

import io
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import MAX_UPLOAD_BYTES, MIN_DATASET_ROWS


TARGET_CANDIDATE_NAMES = (
    "status",
    "placement_status",
    "placed",
    "is_placed",
    "placement",
    "outcome",
    "hired",
)

CONCEPT_SYNONYMS: dict[str, list[str]] = {
    "target": ["status", "placement_status", "placed", "is_placed", "placement", "hired", "outcome"],
    "salary": ["salary", "ctc", "package", "compensation", "pay", "annual_salary"],
    "cgpa": ["degree_p", "cgpa", "gpa", "degree_pct", "degree_percentage", "ug_percentage"],
    "internships": ["workex", "work_ex", "work_experience", "internships", "internship", "experience"],
    "skills": ["etest_p", "etest", "skills", "skill_score", "employability_test", "aptitude_score", "test_score"],
    "branch": ["degree_t", "branch", "department", "stream", "major", "degree_type"],
    "specialisation": ["specialisation", "specialization", "mba_spec", "track", "domain"],
    "hsc_stream": ["hsc_s", "hsc_stream", "twelfth_stream"],
    "gender": ["gender", "sex"],
    "id_col": ["sl_no", "id", "student_id", "roll_no", "roll_number", "sr_no"],
}


def validate_csv_bytes(file_bytes: bytes, filename: str) -> tuple[pd.DataFrame | None, list[str], dict[str, Any]]:
    """Validate uploaded CSV file format, size, structure, and target column presence (FR2, AC7)."""
    errors: list[str] = []
    meta: dict[str, Any] = {"filename": filename, "size_bytes": len(file_bytes)}

    if not filename.lower().endswith(".csv"):
        errors.append("Invalid file format: please upload a .csv file.")
        return None, errors, meta

    if len(file_bytes) == 0:
        errors.append("Uploaded file is empty (0 bytes).")
        return None, errors, meta

    if len(file_bytes) > MAX_UPLOAD_BYTES:
        errors.append(
            f"File size ({len(file_bytes) / (1024 * 1024):.2f} MB) exceeds the "
            f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit."
        )
        return None, errors, meta

    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:
        errors.append(f"Could not parse CSV file: {exc}")
        return None, errors, meta

    # Clean whitespace in column names
    df.columns = [str(c).strip() for c in df.columns]

    if df.empty or len(df.columns) < 2:
        errors.append("CSV must contain a header row and at least two columns.")
        return None, errors, meta

    if len(df) < MIN_DATASET_ROWS:
        errors.append(f"Dataset has only {len(df)} rows; at least {MIN_DATASET_ROWS} rows are required.")
        return None, errors, meta

    # Check if any column looks like a placement target column (AC7)
    target_col, confidence, candidates = detect_target_column(df)
    meta["detected_target"] = target_col
    meta["target_confidence"] = confidence
    meta["target_candidates"] = candidates
    meta["needs_target_selection"] = target_col is None

    if target_col is None:
        errors.append(
            "No recognisable placement status column was found. "
            "Please select the target column from your dataset columns."
        )
        return df, errors, meta

    return df, errors, meta


def detect_target_column(df: pd.DataFrame) -> tuple[str | None, float, list[str]]:
    """Detect the placement status target column and return candidate columns if unsure."""
    lower_map = {col.lower(): col for col in df.columns}
    for name in TARGET_CANDIDATE_NAMES:
        if name in lower_map:
            return lower_map[name], 0.98, [lower_map[name]]

    # Look for binary string/boolean columns whose values resemble Placed/Not Placed or Yes/No
    binary_candidates: list[str] = []
    for col in df.columns:
        unique_vals = set(df[col].dropna().astype(str).str.strip().str.lower().unique())
        if len(unique_vals) == 2:
            binary_candidates.append(col)
            if unique_vals & {"placed", "not placed", "unplaced", "yes", "no", "1", "0", "true", "false"}:
                if any(tok in col.lower() for tok in ("place", "stat", "hire", "job", "select")):
                    return col, 0.85, binary_candidates

    return None, 0.0, binary_candidates or list(df.columns)


def profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Profile row count, types, missing values, duplicates, and summary statistics (FR3)."""
    duplicate_count = int(df.duplicated().sum())
    columns_profile: list[dict[str, Any]] = []

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = round(float(missing_count / len(df) * 100), 2) if len(df) else 0.0
        unique_count = int(series.nunique(dropna=True))
        is_numeric = bool(pd.api.types.is_numeric_dtype(series))

        col_info: dict[str, Any] = {
            "name": col,
            "dtype": "numeric" if is_numeric else "categorical",
            "raw_dtype": str(series.dtype),
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_count": unique_count,
            "anonymised_for_llm": col.lower() in CONCEPT_SYNONYMS["id_col"],
        }

        if is_numeric:
            clean = series.dropna()
            col_info["stats"] = {
                "mean": round(float(clean.mean()), 2) if len(clean) else None,
                "std": round(float(clean.std()), 2) if len(clean) > 1 else 0.0,
                "min": round(float(clean.min()), 2) if len(clean) else None,
                "median": round(float(clean.median()), 2) if len(clean) else None,
                "max": round(float(clean.max()), 2) if len(clean) else None,
            }
        else:
            top_counts = series.fillna("NULL").astype(str).value_counts().head(5).to_dict()
            col_info["top_values"] = {str(k): int(v) for k, v in top_counts.items()}

        columns_profile.append(col_info)

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "duplicate_count": duplicate_count,
        "total_missing_cells": int(df.isna().sum().sum()),
        "columns": columns_profile,
    }


def infer_column_mapping(df: pd.DataFrame, target_override: str | None = None) -> dict[str, Any]:
    """Map dataset columns to project analysis concepts with confidence scores (FR4)."""
    cols_lower = {c.lower(): c for c in df.columns}
    mappings: dict[str, dict[str, Any]] = {}
    used_cols: set[str] = set()

    for concept, synonyms in CONCEPT_SYNONYMS.items():
        if concept == "target" and target_override and target_override in df.columns:
            mappings[concept] = {
                "column": target_override,
                "confidence": 1.0,
                "needs_confirmation": False,
                "reason": "Confirmed by user",
            }
            used_cols.add(target_override)
            continue

        matched_col = None
        confidence = 0.0
        reason = "Not detected in dataset"

        for idx, syn in enumerate(synonyms):
            if syn in cols_lower and cols_lower[syn] not in used_cols:
                matched_col = cols_lower[syn]
                confidence = 0.99 if idx == 0 else 0.88
                reason = "Exact schema match" if idx == 0 else f"Synonym match ({syn})"
                break

        if matched_col is None:
            for col in df.columns:
                if col in used_cols:
                    continue
                low = col.lower()
                for syn in synonyms:
                    if syn in low or low in syn:
                        matched_col = col
                        confidence = 0.72
                        reason = f"Partial name match ({syn})"
                        break
                if matched_col:
                    break

        if matched_col:
            used_cols.add(matched_col)

        mappings[concept] = {
            "column": matched_col,
            "confidence": confidence,
            "needs_confirmation": bool(matched_col is not None and confidence < 0.85),
            "reason": reason,
        }

    academic_cols = [
        c for c in ("ssc_p", "hsc_p", "degree_p", "mba_p")
        if c in df.columns
    ]
    needs_confirmation = any(v["needs_confirmation"] for v in mappings.values()) or mappings["target"]["column"] is None

    return {
        "mappings": mappings,
        "academic_score_columns": academic_cols,
        "needs_confirmation": needs_confirmation,
        "available_columns": list(df.columns),
    }


def _standardize_status(val: Any) -> str | None:
    if pd.isna(val):
        return None
    s = str(val).strip().lower()
    if s in {"placed", "yes", "1", "true", "selected", "hired", "y"}:
        return "Placed"
    if s in {"not placed", "not_placed", "unplaced", "no", "0", "false", "rejected", "n"}:
        return "Not Placed"
    return str(val).strip()


def _standardize_yes_no(val: Any) -> str:
    if pd.isna(val):
        return "No"
    s = str(val).strip().lower()
    if s in {"yes", "y", "1", "true", "intern", "experienced"}:
        return "Yes"
    if s in {"no", "n", "0", "false", "none"}:
        return "No"
    return str(val).strip()


def clean_and_normalize(df: pd.DataFrame, mapping_result: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean dataset, standardise categories, and keep unplaced students' salary as NULL (FR5)."""
    clean_df = df.copy()
    cleaning_log: list[str] = []

    before_rows = len(clean_df)
    clean_df = clean_df.drop_duplicates().reset_index(drop=True)
    dups_removed = before_rows - len(clean_df)
    if dups_removed > 0:
        cleaning_log.append(f"Removed {dups_removed} duplicate rows.")

    # Trim string whitespace across object columns
    for col in clean_df.select_dtypes(include=["object", "string"]).columns:
        clean_df[col] = clean_df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)

    mappings = mapping_result["mappings"]
    target_col = mappings["target"]["column"] or "status"
    salary_col = mappings["salary"]["column"]
    workex_col = mappings["internships"]["column"]

    # Standardize target column to Placed / Not Placed
    if target_col in clean_df.columns:
        clean_df[target_col] = clean_df[target_col].apply(_standardize_status)
        null_targets = int(clean_df[target_col].isna().sum())
        if null_targets:
            clean_df = clean_df.dropna(subset=[target_col]).reset_index(drop=True)
            cleaning_log.append(f"Dropped {null_targets} rows with missing target status.")
        if target_col != "status":
            clean_df["status"] = clean_df[target_col]
            cleaning_log.append(f"Standardised target column '{target_col}' into 'status'.")

    # Standardize workex / internships
    if workex_col and workex_col in clean_df.columns:
        if pd.api.types.is_numeric_dtype(clean_df[workex_col]):
            # Convert numeric internship count (>0 => Yes) while preserving count column if named differently
            if workex_col != "workex":
                clean_df["workex"] = np.where(clean_df[workex_col].fillna(0) > 0, "Yes", "No")
                cleaning_log.append(f"Derived standardised 'workex' (Yes/No) from numeric '{workex_col}'.")
            else:
                clean_df["workex"] = clean_df["workex"].apply(_standardize_yes_no)
        else:
            clean_df[workex_col] = clean_df[workex_col].apply(_standardize_yes_no)
            if workex_col != "workex":
                clean_df["workex"] = clean_df[workex_col]

    # Map standard alias columns if custom names were used, preserving original columns too
    alias_pairs = [
        ("cgpa", "degree_p"),
        ("skills", "etest_p"),
        ("branch", "degree_t"),
        ("specialisation", "specialisation"),
        ("hsc_stream", "hsc_s"),
        ("gender", "gender"),
    ]
    for concept, canonical in alias_pairs:
        src_col = mappings.get(concept, {}).get("column")
        if src_col and src_col in clean_df.columns and canonical not in clean_df.columns:
            clean_df[canonical] = clean_df[src_col]
            cleaning_log.append(f"Mapped '{src_col}' to canonical column '{canonical}'.")

    # Impute missing numeric feature values (never salary!) and categorical nulls
    for col in clean_df.columns:
        if col in {salary_col, "salary", "status", target_col}:
            continue
        if clean_df[col].isna().any():
            missing_n = int(clean_df[col].isna().sum())
            if pd.api.types.is_numeric_dtype(clean_df[col]):
                median_val = float(clean_df[col].median())
                clean_df[col] = clean_df[col].fillna(median_val)
                cleaning_log.append(f"Imputed {missing_n} missing values in '{col}' with median ({median_val:.2f}).")
            else:
                mode_val = clean_df[col].mode(dropna=True)
                fill_val = str(mode_val.iloc[0]) if len(mode_val) else "Unknown"
                clean_df[col] = clean_df[col].fillna(fill_val)
                cleaning_log.append(f"Imputed {missing_n} missing values in '{col}' with mode ('{fill_val}').")

    # Critical Data Rule 4.3: Keep unplaced students' salary strictly NULL!
    if salary_col and salary_col in clean_df.columns:
        clean_df[salary_col] = pd.to_numeric(clean_df[salary_col], errors="coerce")
        if salary_col != "salary":
            clean_df["salary"] = clean_df[salary_col]
        clean_df.loc[clean_df["status"] != "Placed", "salary"] = np.nan
        unplaced_nulls = int((clean_df["status"] != "Placed").sum())
        cleaning_log.append(
            f"Enforced Critical Rule: salary kept NULL for all {unplaced_nulls} unplaced students."
        )

    # Ensure deterministic student_id starting from 1
    if "sl_no" in clean_df.columns:
        clean_df["sl_no"] = pd.to_numeric(clean_df["sl_no"], errors="coerce")
        if clean_df["sl_no"].isna().any() or clean_df["sl_no"].duplicated().any():
            clean_df["sl_no"] = range(1, len(clean_df) + 1)
        else:
            clean_df["sl_no"] = clean_df["sl_no"].astype(int)
    else:
        clean_df.insert(0, "sl_no", range(1, len(clean_df) + 1))

    report = {
        "rows_before": int(before_rows),
        "rows_after": int(len(clean_df)),
        "duplicates_removed": int(dups_removed),
        "actions": cleaning_log,
    }
    return clean_df, report


def load_to_sqlite(clean_df: pd.DataFrame, db_path: Path) -> dict[str, Any]:
    """Load cleaned data into a 3NF normalised SQLite schema plus analytical view (FR6)."""
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA foreign_keys = ON;")

        # 3NF Normalized Relational Tables: students, academics, placements
        conn.executescript(
            """
            CREATE TABLE students (
                student_id INTEGER PRIMARY KEY,
                gender TEXT,
                workex TEXT
            );

            CREATE TABLE academics (
                academic_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL UNIQUE,
                ssc_p REAL,
                ssc_b TEXT,
                hsc_p REAL,
                hsc_b TEXT,
                hsc_s TEXT,
                degree_p REAL,
                degree_t TEXT,
                etest_p REAL,
                specialisation TEXT,
                mba_p REAL,
                FOREIGN KEY (student_id) REFERENCES students(student_id)
            );

            CREATE TABLE placements (
                placement_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL UNIQUE,
                status TEXT NOT NULL,
                salary REAL,
                FOREIGN KEY (student_id) REFERENCES students(student_id)
            );
            """
        )

        # Populate normalized tables
        student_rows = []
        academic_rows = []
        placement_rows = []

        def _val(row: pd.Series, col: str, default: Any = None) -> Any:
            if col not in row.index:
                return default
            v = row[col]
            if pd.isna(v):
                return None
            if isinstance(v, (np.floating, float)):
                return float(v)
            if isinstance(v, (np.integer, int)):
                return int(v)
            return str(v)

        for _, row in clean_df.iterrows():
            sid = int(row["sl_no"])
            student_rows.append((sid, _val(row, "gender"), _val(row, "workex")))
            academic_rows.append(
                (
                    sid,
                    _val(row, "ssc_p"),
                    _val(row, "ssc_b"),
                    _val(row, "hsc_p"),
                    _val(row, "hsc_b"),
                    _val(row, "hsc_s"),
                    _val(row, "degree_p"),
                    _val(row, "degree_t"),
                    _val(row, "etest_p"),
                    _val(row, "specialisation"),
                    _val(row, "mba_p"),
                )
            )
            placement_rows.append((sid, _val(row, "status", "Not Placed"), _val(row, "salary")))

        conn.executemany(
            "INSERT INTO students (student_id, gender, workex) VALUES (?, ?, ?)",
            student_rows,
        )
        conn.executemany(
            """
            INSERT INTO academics (
                student_id, ssc_p, ssc_b, hsc_p, hsc_b, hsc_s,
                degree_p, degree_t, etest_p, specialisation, mba_p
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            academic_rows,
        )
        conn.executemany(
            "INSERT INTO placements (student_id, status, salary) VALUES (?, ?, ?)",
            placement_rows,
        )

        # Create analytical view joining the 3 normalized tables
        conn.execute(
            """
            CREATE VIEW placement_records AS
            SELECT
                s.student_id AS sl_no,
                s.gender,
                a.ssc_p,
                a.ssc_b,
                a.hsc_p,
                a.hsc_b,
                a.hsc_s,
                a.degree_p,
                a.degree_t,
                s.workex,
                a.etest_p,
                a.specialisation,
                a.mba_p,
                p.status,
                p.salary
            FROM students s
            JOIN academics a ON s.student_id = a.student_id
            JOIN placements p ON s.student_id = p.student_id;
            """
        )

        # Also store any extra custom columns (if a non-standard CSV was uploaded) in uploaded_data
        standard_cols = {
            "sl_no", "gender", "ssc_p", "ssc_b", "hsc_p", "hsc_b", "hsc_s",
            "degree_p", "degree_t", "workex", "etest_p", "specialisation",
            "mba_p", "status", "salary",
        }
        extra_cols = [c for c in clean_df.columns if c not in standard_cols]
        if extra_cols:
            clean_df.to_sql("custom_dataset", conn, if_exists="replace", index=False)

        conn.commit()

        # Verify counts
        counts = {
            "students": conn.execute("SELECT COUNT(*) FROM students").fetchone()[0],
            "academics": conn.execute("SELECT COUNT(*) FROM academics").fetchone()[0],
            "placements": conn.execute("SELECT COUNT(*) FROM placements").fetchone()[0],
            "placement_records_view": conn.execute("SELECT COUNT(*) FROM placement_records").fetchone()[0],
        }
        schema_info = get_schema_info(conn)
    finally:
        conn.close()

    return {
        "db_path": str(db_path),
        "normalized_tables": ["students", "academics", "placements"],
        "analytical_view": "placement_records",
        "row_counts": counts,
        "schema": schema_info,
    }


def get_schema_info(conn: sqlite3.Connection) -> dict[str, list[dict[str, str]]]:
    """Return all tables and views with their column definitions."""
    objects = conn.execute(
        "SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    schema: dict[str, list[dict[str, str]]] = {}
    for name, obj_type in objects:
        cols = conn.execute(f'PRAGMA table_info("{name}")').fetchall()
        schema[name] = [
            {"name": c[1], "type": c[2] or "TEXT", "object_type": obj_type}
            for c in cols
        ]
    return schema
