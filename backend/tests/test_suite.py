"""Automated verification suite covering AC1-AC7, Critical Data Rules, DBMS, ML, and API."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import app
from src.config import ARTIFACTS_DIR, DEFAULT_DB_PATH, SAMPLE_DATASET_PATH
from src.ml_pipeline import predict_student
from src.pipeline import PipelineService


def run_all_tests() -> None:
    print("Running Campus Placement Analytics & ML Verification Suite...")

    # AC1: Given Kaggle dataset, pipeline completes without manual intervention
    service = PipelineService(db_path=DEFAULT_DB_PATH)
    state = service.load_sample_dataset(include_gender=False)
    assert state["ready"] is True
    assert state["kpis"]["total_students"] == 215, f"Expected 215 rows, got {state['kpis']['total_students']}"
    assert state["pipeline_duration_sec"] < 60, "Pipeline exceeded 60s NFR"
    print(f"[PASS] AC1: Full pipeline completed automatically in {state['pipeline_duration_sec']}s")

    # AC2: Dashboard placement rate matches a manual SQLite check
    conn = sqlite3.connect(str(DEFAULT_DB_PATH))
    try:
        placed, total = conn.execute(
            "SELECT SUM(CASE WHEN status='Placed' THEN 1 ELSE 0 END), COUNT(*) FROM placement_records"
        ).fetchone()
        manual_rate = round(100.0 * placed / total, 2)
        assert state["kpis"]["placement_rate_pct"] == manual_rate
        # Also verify 3NF normalized tables
        s_cnt = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        a_cnt = conn.execute("SELECT COUNT(*) FROM academics").fetchone()[0]
        p_cnt = conn.execute("SELECT COUNT(*) FROM placements").fetchone()[0]
        assert s_cnt == a_cnt == p_cnt == 215
        # Critical data rule 4.3: unplaced students must have NULL salary
        non_null_unplaced_salary = conn.execute(
            "SELECT COUNT(*) FROM placements WHERE status != 'Placed' AND salary IS NOT NULL"
        ).fetchone()[0]
        assert non_null_unplaced_salary == 0
    finally:
        conn.close()
    print(f"[PASS] AC2 + DBMS 3NF + Critical Rule 4.3: Rate={manual_rate}% ({placed}/{total}), unplaced salaries=NULL")

    # AC3 & AC4: Model reports accuracy, F1, confusion matrix, and beats majority baseline (80-90% target)
    ml = state["ml_metrics"]
    best = ml["best_model"]
    assert "test_accuracy" in best and "f1_score" in best and "confusion_matrix" in best
    assert best["test_accuracy"] > ml["majority_baseline_accuracy"]
    assert best["test_accuracy"] >= 80.0, f"Expected >= 80% accuracy, got {best['test_accuracy']}%"
    assert "salary" in ml["excluded_for_leakage"]
    assert "salary" not in ml["features_used"]
    print(
        f"[PASS] AC3 & AC4: Best model={best['model_name']}, Acc={best['test_accuracy']}% "
        f"(Baseline={ml['majority_baseline_accuracy']}%), F1={best['f1_score']}"
    )

    # AC5: All grounded findings trace to a logged query or ML result
    logged_ids = {entry["query_id"] for entry in state["sql_audit_log"]}
    for finding in state["findings"]:
        qid = finding["query_id"]
        assert qid in logged_ids or qid == "ML_MODEL", f"Unlogged finding query_id: {qid}"
    print(f"[PASS] AC5: All {len(state['findings'])} findings trace to logged SQL queries ({len(logged_ids)} queries logged)")

    # AC6: Destructive SQL statements (DROP, DELETE, UPDATE) are rejected
    for bad_sql in ("DROP TABLE students;", "DELETE FROM placements;", "UPDATE placements SET status='Placed';"):
        res = service.ask(bad_sql)
        assert res["ok"] is False and res.get("blocked") is True, f"Failed to block: {bad_sql}"
    print("[PASS] AC6: Destructive SQL statements (DROP, DELETE, UPDATE) rejected cleanly")

    # AC7: CSV with no recognisable target column produces clear error and asks user to pick one
    bad_csv = b"col_a,col_b,col_c\n10,20,30\n11,21,31\n12,22,32\n13,23,33\n14,24,34\n15,25,35\n16,26,36\n17,27,37\n18,28,38\n19,29,39\n"
    staged = service.stage_csv(bad_csv, "no_target.csv")
    assert staged["valid"] is False and staged.get("needs_target_selection") is True
    assert len(staged["errors"]) > 0
    print("[PASS] AC7: Unrecognised target CSV rejected with clear error and candidate picker")

    # UC2 & UC3: NL-to-SQL and Live Student Prediction
    nl_res = service.ask("What is the placement rate by branch?")
    assert nl_res["ok"] is True and nl_res["row_count"] >= 2
    pred_strong = predict_student(
        {"degree_p": 80, "ssc_p": 84, "hsc_p": 82, "mba_p": 72, "etest_p": 88, "workex": "Yes", "degree_t": "Sci&Tech", "specialisation": "Mkt&Fin"}
    )
    assert pred_strong["prediction"] == "Placed" and pred_strong["placement_probability"] > 70
    assert pred_strong["salary_estimate"] is not None
    print(f"[PASS] UC2 & UC3: NL-to-SQL ok; Strong student predicted {pred_strong['prediction']} ({pred_strong['placement_probability']}%)")

    # FastAPI endpoints & Exports (FR16)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/health").json()["dashboard_ready"] is True
        assert client.get("/api/dashboard").json()["kpis"]["total_students"] == 215
        assert client.get("/api/export/pdf").status_code == 200
        assert client.get("/api/export/csv").status_code == 200
        assert client.get("/api/export/model").status_code == 200
        assert client.get("/api/export/audit-log").status_code == 200
        assert client.get("/architecture").status_code == 200
        assert client.get("/architecture-assets/system_architecture.png").status_code == 200
        assert client.get("/architecture-assets/class_diagram.png").status_code == 200
        assert client.get("/architecture-assets/architecture.md").status_code == 200

        # Test upload with target missing via HTTP
        up_resp = client.post(
            "/api/upload",
            files={"file": ("no_target.csv", bad_csv, "text/csv")},
            data={"auto_run": "true"},
        )
        assert up_resp.status_code == 200
        assert up_resp.json()["needs_target_selection"] is True

        # Test AC6 via HTTP /api/ask
        ask_drop = client.post("/api/ask", json={"question": "DROP TABLE placement_records;"})
        assert ask_drop.status_code == 200
        assert ask_drop.json()["ok"] is False and ask_drop.json()["blocked"] is True

        # Test prediction via HTTP /api/predict
        pred_http = client.post("/api/predict", json={"degree_p": 76, "ssc_p": 78, "hsc_p": 75, "mba_p": 68, "etest_p": 80, "workex": "Yes"})
        assert pred_http.status_code == 200
        assert "placement_probability" in pred_http.json()

    assert (ARTIFACTS_DIR / "placement_analytics_report.pdf").exists()
    assert (ARTIFACTS_DIR / "placement_model.joblib").exists()
    print("[PASS] All FastAPI endpoints, charts, PDF report, and joblib exports verified!")


if __name__ == "__main__":
    run_all_tests()
