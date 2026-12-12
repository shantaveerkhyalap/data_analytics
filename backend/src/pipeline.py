"""End-to-end automated pipeline from CSV ingestion to SQLite, ML, charts, and dashboard state."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.charts import generate_dashboard_charts
from src.config import ARTIFACTS_DIR, DEFAULT_DB_PATH, SAMPLE_DATASET_PATH
from src.ingestion import (
    clean_and_normalize,
    infer_column_mapping,
    load_to_sqlite,
    profile_dataset,
    validate_csv_bytes,
)
from src.llm_orchestrator import LLMOrchestrator
from src.ml_pipeline import (
    compute_factor_importance,
    train_placement_models,
    train_salary_model,
)
from src.report_export import generate_pdf_report
from src.sql_engine import SQLAuditLogger


class PipelineService:
    """Stateful coordinator managing dataset upload, pipeline execution, Q&A, and predictions."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self.audit_logger = SQLAuditLogger()
        self.llm = LLMOrchestrator()
        self.pending_df: pd.DataFrame | None = None
        self.pending_meta: dict[str, Any] = {}
        self.pending_profile: dict[str, Any] = {}
        self.pending_mapping: dict[str, Any] = {}
        self.dashboard_state: dict[str, Any] | None = None

    def stage_csv(
        self, file_bytes: bytes, filename: str, target_override: str | None = None
    ) -> dict[str, Any]:
        """Validate, profile, and infer column mapping for an uploaded CSV (FR1-FR4, AC7)."""
        df, errors, meta = validate_csv_bytes(file_bytes, filename)
        if df is None:
            return {"valid": False, "errors": errors, "meta": meta}

        profile = profile_dataset(df)
        mapping = infer_column_mapping(df, target_override=target_override)
        self.pending_df = df
        self.pending_meta = meta
        self.pending_profile = profile
        self.pending_mapping = mapping

        if errors and not target_override:
            return {
                "valid": False,
                "needs_target_selection": True,
                "errors": errors,
                "meta": meta,
                "profile": profile,
                "mapping": mapping,
            }

        return {
            "valid": True,
            "needs_target_selection": False,
            "errors": [],
            "meta": meta,
            "profile": profile,
            "mapping": mapping,
        }

    def execute_pipeline(
        self,
        df: pd.DataFrame | None = None,
        dataset_name: str | None = None,
        mapping_override: dict[str, str] | None = None,
        include_gender: bool = False,
    ) -> dict[str, Any]:
        """Run full automated pipeline: clean -> 3NF SQLite -> SQL -> ML -> charts -> dashboard (AC1)."""
        t0 = time.perf_counter()

        source_df = df if df is not None else self.pending_df
        if source_df is None:
            raise ValueError("No dataset staged or provided.")

        name = dataset_name or self.pending_meta.get("filename", "dataset.csv")
        profile = self.pending_profile if df is None and self.pending_profile else profile_dataset(source_df)
        mapping = self.pending_mapping if df is None and self.pending_mapping else infer_column_mapping(source_df)

        # Apply any user-confirmed mapping overrides
        if mapping_override:
            for concept, col_name in mapping_override.items():
                if concept in mapping["mappings"] and col_name in source_df.columns:
                    mapping["mappings"][concept]["column"] = col_name
                    mapping["mappings"][concept]["confidence"] = 1.0
                    mapping["mappings"][concept]["needs_confirmation"] = False
                    mapping["mappings"][concept]["reason"] = "User confirmed"

        clean_df, cleaning_report = clean_and_normalize(source_df, mapping)
        clean_csv_path = ARTIFACTS_DIR / "cleaned_placement_data.csv"
        clean_df.to_csv(clean_csv_path, index=False)

        db_info = load_to_sqlite(clean_df, self.db_path)

        # Reset audit log for this pipeline run and run all core read-only SQL analyses
        self.audit_logger.clear()
        sql_results = self.llm.run_core_analyses(self.db_path, self.audit_logger)

        # Factor importance & ML models
        factor_importance = compute_factor_importance(clean_df)
        ml_metrics = train_placement_models(clean_df, include_gender=include_gender)
        salary_regression = train_salary_model(clean_df, include_gender=include_gender)

        # Charts & grounded findings
        charts = generate_dashboard_charts(sql_results, factor_importance, ml_metrics)
        findings = self.llm.generate_grounded_findings(sql_results, factor_importance, ml_metrics)

        overall_row = sql_results.get("Q1_overall", {}).get("rows", [{}])[0]
        all_small_sample_warnings: list[str] = []
        for qres in sql_results.values():
            all_small_sample_warnings.extend(qres.get("small_sample_warnings", []))

        elapsed_sec = round(time.perf_counter() - t0, 2)

        # Build dropdown options for live predictor form
        predictor_options = {
            "degree_t": sorted(clean_df["degree_t"].dropna().unique().tolist()) if "degree_t" in clean_df.columns else ["Sci&Tech", "Comm&Mgmt", "Others"],
            "specialisation": sorted(clean_df["specialisation"].dropna().unique().tolist()) if "specialisation" in clean_df.columns else ["Mkt&Fin", "Mkt&HR"],
            "hsc_s": sorted(clean_df["hsc_s"].dropna().unique().tolist()) if "hsc_s" in clean_df.columns else ["Commerce", "Science", "Arts"],
            "workex": ["Yes", "No"],
        }

        state: dict[str, Any] = {
            "ready": True,
            "dataset_name": name,
            "pipeline_duration_sec": elapsed_sec,
            "kpis": {
                "total_students": overall_row.get("total_students", len(clean_df)),
                "placed_count": overall_row.get("placed_count", 0),
                "unplaced_count": overall_row.get("unplaced_count", 0),
                "placement_rate_pct": overall_row.get("placement_rate_pct", 0.0),
                "avg_placed_salary": overall_row.get("avg_placed_salary", 0),
                "min_placed_salary": overall_row.get("min_placed_salary", 0),
                "max_placed_salary": overall_row.get("max_placed_salary", 0),
                "best_model_name": ml_metrics["best_model_name"],
                "best_model_accuracy": ml_metrics["best_model"]["test_accuracy"],
                "best_model_f1": ml_metrics["best_model"]["f1_score"],
                "majority_baseline_accuracy": ml_metrics["majority_baseline_accuracy"],
            },
            "profile": profile,
            "mapping": mapping,
            "cleaning": cleaning_report,
            "db_info": db_info,
            "sql_results": sql_results,
            "sql_audit_log": self.audit_logger.get_all(),
            "small_sample_warnings": all_small_sample_warnings,
            "factor_importance": factor_importance,
            "ml_metrics": ml_metrics,
            "salary_regression": salary_regression,
            "charts": charts,
            "findings": findings,
            "predictor_options": predictor_options,
            "llm_status": self.llm.status(),
            "limitations": [
                f"Dataset contains {len(clean_df)} records from a single campus; results have statistical variance.",
                "Findings capture correlation/association in historical records, not causal proof.",
                "Salary analysis and regression strictly exclude unplaced students (salary = NULL).",
            ],
        }
        self.dashboard_state = state

        # Generate PDF report and save audit log
        generate_pdf_report(state)
        with open(ARTIFACTS_DIR / "sql_audit_log.json", "w", encoding="utf-8") as f:
            json.dump(self.audit_logger.get_all(), f, indent=2)

        return state

    def load_sample_dataset(self, include_gender: bool = False) -> dict[str, Any]:
        """One-click load of the Kaggle Campus Recruitment dataset and full pipeline run."""
        if not SAMPLE_DATASET_PATH.exists():
            raise FileNotFoundError(f"Sample dataset missing at {SAMPLE_DATASET_PATH}")
        raw_bytes = SAMPLE_DATASET_PATH.read_bytes()
        staged = self.stage_csv(raw_bytes, SAMPLE_DATASET_PATH.name)
        if not staged["valid"]:
            raise ValueError(f"Sample dataset validation failed: {staged['errors']}")
        return self.execute_pipeline(dataset_name=SAMPLE_DATASET_PATH.name, include_gender=include_gender)

    def ask(self, question: str) -> dict[str, Any]:
        """Run NL-to-SQL or safe read-only direct SQL query against loaded DB (UC2, FR15)."""
        if self.dashboard_state is None:
            raise ValueError("Please load or upload a dataset first.")
        schema_info = self.dashboard_state["db_info"]["schema"]
        result = self.llm.answer_question(
            question=question,
            db_path=self.db_path,
            schema_info=schema_info,
            audit_logger=self.audit_logger,
        )
        # Keep dashboard audit log synced
        self.dashboard_state["sql_audit_log"] = self.audit_logger.get_all()
        return result
