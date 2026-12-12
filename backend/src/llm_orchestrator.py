"""LLM Orchestrator with Claude API / Ollama support and deterministic SQL-grounded fallback."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import requests

from src.config import MAX_LLM_RETRIES, SMALL_SAMPLE_THRESHOLD
from src.sql_engine import SQLAuditLogger, SQLValidationError, run_sql


# Core analytical SQL queries answering SRS Section 5.1 (using 3NF tables & placement_records view)
CORE_SQL_TEMPLATES: dict[str, dict[str, str]] = {
    "Q1_overall": {
        "question": "What is the overall placement rate and placed salary summary?",
        "sql": """
            SELECT
                COUNT(*) AS total_students,
                SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END) AS placed_count,
                SUM(CASE WHEN p.status = 'Not Placed' THEN 1 ELSE 0 END) AS unplaced_count,
                ROUND(100.0 * SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END) / COUNT(*), 2) AS placement_rate_pct,
                ROUND(AVG(CASE WHEN p.status = 'Placed' THEN p.salary END), 0) AS avg_placed_salary,
                ROUND(MIN(CASE WHEN p.status = 'Placed' THEN p.salary END), 0) AS min_placed_salary,
                ROUND(MAX(CASE WHEN p.status = 'Placed' THEN p.salary END), 0) AS max_placed_salary
            FROM placements p
        """.strip(),
    },
    "Q1_gender": {
        "question": "What is the placement rate by gender?",
        "sql": """
            SELECT
                s.gender,
                COUNT(*) AS total_students,
                SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END) AS placed_count,
                ROUND(100.0 * SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END) / COUNT(*), 2) AS placement_rate_pct
            FROM students s
            JOIN placements p ON s.student_id = p.student_id
            GROUP BY s.gender
            ORDER BY placement_rate_pct DESC
        """.strip(),
    },
    "Q1_branch_specialisation": {
        "question": "What is the placement rate by branch (degree_t) and specialisation?",
        "sql": """
            SELECT
                a.degree_t,
                a.specialisation,
                COUNT(*) AS total_students,
                SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END) AS placed_count,
                ROUND(100.0 * SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END) / COUNT(*), 2) AS placement_rate_pct
            FROM academics a
            JOIN placements p ON a.student_id = p.student_id
            GROUP BY a.degree_t, a.specialisation
            ORDER BY placement_rate_pct DESC, total_students DESC
        """.strip(),
    },
    "Q2_academic_placed_vs_unplaced": {
        "question": "What is the average CGPA/academic percentage of placed versus unplaced students?",
        "sql": """
            SELECT
                p.status,
                COUNT(*) AS total_students,
                ROUND(AVG(a.ssc_p), 2) AS avg_ssc_p,
                ROUND(AVG(a.hsc_p), 2) AS avg_hsc_p,
                ROUND(AVG(a.degree_p), 2) AS avg_degree_p,
                ROUND(AVG(a.mba_p), 2) AS avg_mba_p,
                ROUND(AVG(a.etest_p), 2) AS avg_etest_p
            FROM academics a
            JOIN placements p ON a.student_id = p.student_id
            GROUP BY p.status
        """.strip(),
    },
    "Q3_workex_impact": {
        "question": "How does work experience (internships) affect placement rate and salary?",
        "sql": """
            SELECT
                s.workex,
                COUNT(*) AS total_students,
                SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END) AS placed_count,
                ROUND(100.0 * SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END) / COUNT(*), 2) AS placement_rate_pct,
                ROUND(AVG(CASE WHEN p.status = 'Placed' THEN p.salary END), 0) AS avg_placed_salary
            FROM students s
            JOIN placements p ON s.student_id = p.student_id
            GROUP BY s.workex
            ORDER BY placement_rate_pct DESC
        """.strip(),
    },
    "Q4_etest_bands": {
        "question": "How does the employability test score (skills proxy) relate to placement?",
        "sql": """
            SELECT
                CASE
                    WHEN a.etest_p < 60 THEN '< 60%'
                    WHEN a.etest_p < 75 THEN '60% - 74.9%'
                    WHEN a.etest_p < 85 THEN '75% - 84.9%'
                    ELSE '85%+'
                END AS score_band,
                COUNT(*) AS total_students,
                SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END) AS placed_count,
                ROUND(100.0 * SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END) / COUNT(*), 2) AS placement_rate_pct,
                ROUND(AVG(CASE WHEN p.status = 'Placed' THEN p.salary END), 0) AS avg_placed_salary
            FROM academics a
            JOIN placements p ON a.student_id = p.student_id
            GROUP BY score_band
            ORDER BY MIN(a.etest_p) ASC
        """.strip(),
    },
    "Q5_salary_by_branch_spec": {
        "question": "How does salary vary by branch and specialisation among placed students?",
        "sql": """
            SELECT
                a.degree_t,
                a.specialisation,
                COUNT(*) AS placed_count,
                ROUND(AVG(p.salary), 0) AS avg_salary,
                ROUND(MIN(p.salary), 0) AS min_salary,
                ROUND(MAX(p.salary), 0) AS max_salary
            FROM academics a
            JOIN placements p ON a.student_id = p.student_id
            WHERE p.status = 'Placed' AND p.salary IS NOT NULL
            GROUP BY a.degree_t, a.specialisation
            ORDER BY avg_salary DESC
        """.strip(),
    },
    "Q5_salary_by_gender": {
        "question": "How does salary vary by gender among placed students?",
        "sql": """
            SELECT
                s.gender,
                COUNT(*) AS placed_count,
                ROUND(AVG(p.salary), 0) AS avg_salary,
                ROUND(MIN(p.salary), 0) AS min_salary,
                ROUND(MAX(p.salary), 0) AS max_salary
            FROM students s
            JOIN placements p ON s.student_id = p.student_id
            WHERE p.status = 'Placed' AND p.salary IS NOT NULL
            GROUP BY s.gender
            ORDER BY avg_salary DESC
        """.strip(),
    },
    "Q6_cgpa_bands": {
        "question": "How does Degree/CGPA band affect placement rate and salary?",
        "sql": """
            SELECT
                CASE
                    WHEN a.degree_p < 60 THEN '< 60%'
                    WHEN a.degree_p < 70 THEN '60% - 69.9%'
                    WHEN a.degree_p < 80 THEN '70% - 79.9%'
                    ELSE '80%+'
                END AS cgpa_band,
                COUNT(*) AS total_students,
                SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END) AS placed_count,
                ROUND(100.0 * SUM(CASE WHEN p.status = 'Placed' THEN 1 ELSE 0 END) / COUNT(*), 2) AS placement_rate_pct,
                ROUND(AVG(CASE WHEN p.status = 'Placed' THEN p.salary END), 0) AS avg_placed_salary
            FROM academics a
            JOIN placements p ON a.student_id = p.student_id
            GROUP BY cgpa_band
            ORDER BY MIN(a.degree_p) ASC
        """.strip(),
    },
}


class LLMOrchestrator:
    """Orchestrates SQL generation, grounded findings, and NL-to-SQL Q&A."""

    def __init__(self) -> None:
        self.provider: str = "deterministic"  # 'anthropic', 'ollama', or 'deterministic'
        self.anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
        self.anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
        self.ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1")
        if self.anthropic_api_key:
            self.provider = "anthropic"

    def configure(
        self,
        provider: str | None = None,
        anthropic_api_key: str | None = None,
        ollama_host: str | None = None,
        ollama_model: str | None = None,
    ) -> dict[str, Any]:
        if anthropic_api_key is not None:
            self.anthropic_api_key = anthropic_api_key.strip()
        if ollama_host is not None:
            self.ollama_host = ollama_host.strip()
        if ollama_model is not None:
            self.ollama_model = ollama_model.strip()
        if provider in {"deterministic", "anthropic", "ollama"}:
            self.provider = provider
        elif self.anthropic_api_key:
            self.provider = "anthropic"
        return self.status()

    def status(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "anthropic_configured": bool(self.anthropic_api_key),
            "ollama_host": self.ollama_host,
            "ollama_model": self.ollama_model,
            "fallback_active": self.provider == "deterministic",
        }

    def run_core_analyses(self, db_path: Path, audit_logger: SQLAuditLogger) -> dict[str, dict[str, Any]]:
        """Execute all core analytical SQL queries (with fallback guarantees)."""
        results: dict[str, dict[str, Any]] = {}
        for qid, meta in CORE_SQL_TEMPLATES.items():
            res = run_sql(
                sql=meta["sql"],
                db_path=db_path,
                audit_logger=audit_logger,
                query_id=qid,
                question=meta["question"],
            )
            results[qid] = res
        return results

    def generate_grounded_findings(
        self,
        sql_results: dict[str, dict[str, Any]],
        factor_importance: dict[str, Any],
        ml_metrics: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Generate plain-English insights strictly grounded in logged SQL query outputs (FR13, AC5)."""
        findings: list[dict[str, Any]] = []

        # 1. Overall placement rate & dataset scope (Q1_overall)
        q1_all = sql_results.get("Q1_overall", {}).get("rows", [])
        if q1_all:
            r = q1_all[0]
            findings.append(
                {
                    "title": "Overall Placement & Salary Baseline",
                    "query_id": "Q1_overall",
                    "text": (
                        f"Across {r['total_students']} students, {r['placed_count']} were placed "
                        f"({r['placement_rate_pct']}% placement rate) and {r['unplaced_count']} were not placed. "
                        f"Among placed students only, the mean salary is INR {int(r['avg_placed_salary']):,} "
                        f"(range INR {int(r['min_placed_salary']):,} to INR {int(r['max_placed_salary']):,})."
                    ),
                    "warnings": sql_results["Q1_overall"].get("small_sample_warnings", []),
                }
            )

        # 2. Academic scores / CGPA impact (Q2 + Q6_cgpa_bands)
        q2_rows = sql_results.get("Q2_academic_placed_vs_unplaced", {}).get("rows", [])
        placed_acad = next((x for x in q2_rows if x.get("status") == "Placed"), None)
        unplaced_acad = next((x for x in q2_rows if x.get("status") == "Not Placed"), None)
        if placed_acad and unplaced_acad:
            ssc_gap = round(float(placed_acad["avg_ssc_p"]) - float(unplaced_acad["avg_ssc_p"]), 2)
            hsc_gap = round(float(placed_acad["avg_hsc_p"]) - float(unplaced_acad["avg_hsc_p"]), 2)
            deg_gap = round(float(placed_acad["avg_degree_p"]) - float(unplaced_acad["avg_degree_p"]), 2)
            findings.append(
                {
                    "title": "Academic Scores (CGPA / Percentages) Strongly Separate Placed vs Unplaced",
                    "query_id": "Q2_academic_placed_vs_unplaced",
                    "text": (
                        f"Placed students scored notably higher across prior academics: "
                        f"10th grade avg {placed_acad['avg_ssc_p']}% vs {unplaced_acad['avg_ssc_p']}% ({ssc_gap:+.2f} pts), "
                        f"12th grade avg {placed_acad['avg_hsc_p']}% vs {unplaced_acad['avg_hsc_p']}% ({hsc_gap:+.2f} pts), "
                        f"and Degree/CGPA avg {placed_acad['avg_degree_p']}% vs {unplaced_acad['avg_degree_p']}% ({deg_gap:+.2f} pts)."
                    ),
                    "warnings": sql_results["Q2_academic_placed_vs_unplaced"].get("small_sample_warnings", []),
                }
            )

        # 3. Work experience / Internships (Q3_workex_impact)
        q3_rows = sql_results.get("Q3_workex_impact", {}).get("rows", [])
        wx_yes = next((x for x in q3_rows if str(x.get("workex")) == "Yes"), None)
        wx_no = next((x for x in q3_rows if str(x.get("workex")) == "No"), None)
        if wx_yes and wx_no:
            rate_diff = round(float(wx_yes["placement_rate_pct"]) - float(wx_no["placement_rate_pct"]), 2)
            sal_yes = int(wx_yes["avg_placed_salary"] or 0)
            sal_no = int(wx_no["avg_placed_salary"] or 0)
            findings.append(
                {
                    "title": "Internships / Work Experience Boost Placement Odds",
                    "query_id": "Q3_workex_impact",
                    "text": (
                        f"Students with work experience (n={wx_yes['total_students']}) achieved a "
                        f"{wx_yes['placement_rate_pct']}% placement rate vs {wx_no['placement_rate_pct']}% "
                        f"for students without experience (n={wx_no['total_students']}), a {rate_diff:+.2f} percentage-point difference. "
                        f"Placed students with experience earned an avg salary of INR {sal_yes:,} vs INR {sal_no:,}."
                    ),
                    "warnings": sql_results["Q3_workex_impact"].get("small_sample_warnings", []),
                }
            )

        # 4. Branch & Specialisation (Q1_branch_specialisation & Q5_salary_by_branch_spec)
        q1_bs = sql_results.get("Q1_branch_specialisation", {}).get("rows", [])
        q5_bs = sql_results.get("Q5_salary_by_branch_spec", {}).get("rows", [])
        if q1_bs:
            top_b = q1_bs[0]
            bot_b = q1_bs[-1]
            sal_top = q5_bs[0] if q5_bs else None
            sal_msg = (
                f" Highest avg placed salary was in {sal_top['degree_t']} / {sal_top['specialisation']} "
                f"(INR {int(sal_top['avg_salary']):,}, n={sal_top['placed_count']})."
                if sal_top
                else ""
            )
            findings.append(
                {
                    "title": "Branch & Specialisation Differences",
                    "query_id": "Q1_branch_specialisation",
                    "text": (
                        f"Highest placement rate appeared in {top_b['degree_t']} / {top_b['specialisation']} "
                        f"at {top_b['placement_rate_pct']}% (n={top_b['total_students']}), compared to "
                        f"{bot_b['degree_t']} / {bot_b['specialisation']} at {bot_b['placement_rate_pct']}% "
                        f"(n={bot_b['total_students']}).{sal_msg}"
                    ),
                    "warnings": (
                        sql_results["Q1_branch_specialisation"].get("small_sample_warnings", [])
                        + sql_results.get("Q5_salary_by_branch_spec", {}).get("small_sample_warnings", [])
                    ),
                }
            )

        # 5. Skills / Employability Test & Factor Ranking (Q4_etest_bands + correlations)
        corrs = factor_importance.get("placement_correlations", [])
        sal_corrs = factor_importance.get("salary_correlations", [])
        if corrs:
            top3_p = ", ".join(f"{c['label']} (r={c['correlation']:+.2f})" for c in corrs[:3])
            top2_s = ", ".join(f"{c['label']} (r={c['correlation']:+.2f})" for c in sal_corrs[:2]) if sal_corrs else "no strong linear academic predictor"
            findings.append(
                {
                    "title": "Placement vs Salary Drivers Differ (Correlation ≠ Causation)",
                    "query_id": "Q4_etest_bands",
                    "text": (
                        f"Placement status correlates most strongly with {top3_p}. "
                        f"In contrast, salary among placed students shows weaker linear correlation with grades "
                        f"(top: {top2_s}), indicating employer/role factors drive compensation beyond academic percentages. "
                        f"All relationships represent statistical associations on this single-campus dataset (n={ml_metrics.get('total_rows', 215)}), not causal proof."
                    ),
                    "warnings": sql_results.get("Q4_etest_bands", {}).get("small_sample_warnings", []),
                }
            )

        # 6. ML Model Summary
        best = ml_metrics.get("best_model", {})
        if best:
            findings.append(
                {
                    "title": "Predictive Model Performance vs Baseline",
                    "query_id": "ML_MODEL",
                    "text": (
                        f"{best['model_name']} achieved {best['test_accuracy']}% test accuracy "
                        f"(F1={best['f1_score']}, ROC-AUC={best['roc_auc']}, 5-fold CV={best['cv_accuracy_mean']}% ± {best['cv_accuracy_std']}%), "
                        f"beating the {ml_metrics['majority_baseline_accuracy']}% majority-class baseline without using salary (no leakage) "
                        f"and with gender excluded for fairness."
                    ),
                    "warnings": [],
                }
            )

        return findings

    def _call_llm_for_sql(self, question: str, schema_text: str, error_feedback: str = "") -> str | None:
        """Attempt SQL generation via configured LLM (Claude API or Ollama)."""
        system_prompt = (
            "You are a SQLite SQL expert for a campus placement analytics database.\n"
            "Write ONE valid read-only SQLite SELECT query that answers the user's question.\n"
            "Rules:\n"
            "1. Output ONLY raw SQL (no markdown fences, no explanation).\n"
            "2. SELECT or WITH only. Never use DROP, DELETE, UPDATE, INSERT, ALTER, PRAGMA.\n"
            "3. For salary questions, ALWAYS filter WHERE status = 'Placed' AND salary IS NOT NULL.\n"
            "4. Use the view `placement_records` or normalized tables (`students`, `academics`, `placements`).\n"
            f"Database Schema:\n{schema_text}\n"
        )
        user_msg = f"Question: {question}"
        if error_feedback:
            user_msg += f"\nPrevious SQL failed with error: {error_feedback}\nFix the SQL query."

        if self.provider == "anthropic" and self.anthropic_api_key:
            resp = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": self.anthropic_api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": self.anthropic_model,
                    "max_tokens": 400,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_msg}],
                },
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()
            text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
            return self._strip_code_fences(text)

        if self.provider == "ollama":
            resp = requests.post(
                f"{self.ollama_host.rstrip('/')}/api/generate",
                json={
                    "model": self.ollama_model,
                    "prompt": f"{system_prompt}\n{user_msg}",
                    "stream": False,
                },
                timeout=15,
            )
            resp.raise_for_status()
            text = resp.json().get("response", "")
            return self._strip_code_fences(text)

        return None

    @staticmethod
    def _strip_code_fences(text: str) -> str:
        cleaned = text.strip()
        cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        return cleaned.strip()

    @staticmethod
    def _rule_based_nl_to_sql(question: str) -> tuple[str, str]:
        """Schema-aware deterministic NL-to-SQL translator fallback (Section 7.5)."""
        q = question.lower().strip()

        # Check if user typed raw SQL directly
        if re.match(r"^(select|with|drop|delete|update|insert|alter|pragma)\b", q):
            return question.strip(), "Direct SQL input"

        # Detect grouping dimension
        group_col = None
        if any(w in q for w in ("branch", "degree_t", "degree type")):
            group_col = "degree_t"
        elif any(w in q for w in ("specialisation", "specialization", "mba spec", "mkt&fin", "mkt&hr")):
            group_col = "specialisation"
        elif any(w in q for w in ("gender", "male", "female", "men", "women")):
            group_col = "gender"
        elif any(w in q for w in ("workex", "work experience", "internship", "experience")):
            group_col = "workex"
        elif any(w in q for w in ("hsc_s", "12th stream", "stream", "commerce", "science", "arts")):
            group_col = "hsc_s"
        elif any(w in q for w in ("ssc_b", "10th board", "board")):
            group_col = "ssc_b"
        elif any(w in q for w in ("hsc_b", "12th board")):
            group_col = "hsc_b"

        # Detect threshold queries e.g. "degree_p > 75" or "cgpa above 70"
        thresh_match = re.search(
            r"(cgpa|degree_p|ssc_p|hsc_p|mba_p|etest_p|score|salary)\s*(?:>|above|greater than|>=|at least)\s*(\d+(?:\.\d+)?)",
            q,
        )
        if thresh_match:
            col_token = thresh_match.group(1)
            val = float(thresh_match.group(2))
            col_map = {
                "cgpa": "degree_p",
                "degree_p": "degree_p",
                "ssc_p": "ssc_p",
                "hsc_p": "hsc_p",
                "mba_p": "mba_p",
                "etest_p": "etest_p",
                "score": "etest_p",
                "salary": "salary",
            }
            col = col_map.get(col_token, "degree_p")
            if col == "salary":
                sql = (
                    f"SELECT sl_no, gender, degree_t, specialisation, degree_p, workex, etest_p, salary "
                    f"FROM placement_records WHERE status = 'Placed' AND salary >= {val} "
                    f"ORDER BY salary DESC LIMIT 50"
                )
            else:
                sql = (
                    f"SELECT '{col} >= {val}' AS filter_group, COUNT(*) AS total_students, "
                    f"SUM(CASE WHEN status = 'Placed' THEN 1 ELSE 0 END) AS placed_count, "
                    f"ROUND(100.0 * SUM(CASE WHEN status = 'Placed' THEN 1 ELSE 0 END) / COUNT(*), 2) AS placement_rate_pct, "
                    f"ROUND(AVG(CASE WHEN status = 'Placed' THEN salary END), 0) AS avg_placed_salary "
                    f"FROM placement_records WHERE {col} >= {val}"
                )
            return sql, f"Threshold query on {col} >= {val}"

        # Top salaries / highest paid
        if any(w in q for w in ("top", "highest", "max")) and "salary" in q and group_col is None:
            m = re.search(r"\b(\d+)\b", q)
            top_n = min(int(m.group(1)), 50) if m else 10
            sql = (
                f"SELECT sl_no, gender, degree_t, specialisation, degree_p, mba_p, etest_p, workex, salary "
                f"FROM placement_records WHERE status = 'Placed' AND salary IS NOT NULL "
                f"ORDER BY salary DESC LIMIT {top_n}"
            )
            return sql, f"Top {top_n} placed students by salary"

        # Salary query by group
        if any(w in q for w in ("salary", "package", "ctc", "pay", "compensation")):
            if group_col:
                sql = (
                    f"SELECT {group_col}, COUNT(*) AS placed_count, "
                    f"ROUND(AVG(salary), 0) AS avg_salary, "
                    f"ROUND(MIN(salary), 0) AS min_salary, "
                    f"ROUND(MAX(salary), 0) AS max_salary "
                    f"FROM placement_records WHERE status = 'Placed' AND salary IS NOT NULL "
                    f"GROUP BY {group_col} ORDER BY avg_salary DESC"
                )
                return sql, f"Salary breakdown by {group_col} (placed students only)"
            sql = (
                "SELECT degree_t, specialisation, COUNT(*) AS placed_count, "
                "ROUND(AVG(salary), 0) AS avg_salary, ROUND(MIN(salary), 0) AS min_salary, "
                "ROUND(MAX(salary), 0) AS max_salary "
                "FROM placement_records WHERE status = 'Placed' AND salary IS NOT NULL "
                "GROUP BY degree_t, specialisation ORDER BY avg_salary DESC"
            )
            return sql, "Salary breakdown by branch and specialisation (placed students only)"

        # Academic comparison (CGPA / grades)
        if any(w in q for w in ("cgpa", "degree_p", "ssc", "hsc", "mba", "grade", "percentage", "marks")) and group_col is None:
            sql = CORE_SQL_TEMPLATES["Q2_academic_placed_vs_unplaced"]["sql"]
            return sql, "Average academic percentages by placement status"

        # Employability test
        if any(w in q for w in ("skill", "etest", "employability", "aptitude", "test")):
            sql = CORE_SQL_TEMPLATES["Q4_etest_bands"]["sql"]
            return sql, "Placement rate and salary by employability test score band"

        # Grouped placement rate
        if group_col:
            sql = (
                f"SELECT {group_col}, COUNT(*) AS total_students, "
                f"SUM(CASE WHEN status = 'Placed' THEN 1 ELSE 0 END) AS placed_count, "
                f"ROUND(100.0 * SUM(CASE WHEN status = 'Placed' THEN 1 ELSE 0 END) / COUNT(*), 2) AS placement_rate_pct, "
                f"ROUND(AVG(CASE WHEN status = 'Placed' THEN salary END), 0) AS avg_placed_salary "
                f"FROM placement_records GROUP BY {group_col} ORDER BY placement_rate_pct DESC"
            )
            return sql, f"Placement rate and salary by {group_col}"

        # Overall fallback
        return CORE_SQL_TEMPLATES["Q1_overall"]["sql"], "Overall placement and salary summary"

    def answer_question(
        self,
        question: str,
        db_path: Path,
        schema_info: dict[str, list[dict[str, str]]],
        audit_logger: SQLAuditLogger,
    ) -> dict[str, Any]:
        """Answer a free-text NL question or read-only SQL query with retries (FR15, NFR Reliability)."""
        schema_text = "\n".join(
            f"- {tbl}({', '.join(c['name'] + ' ' + c['type'] for c in cols)})"
            for tbl, cols in schema_info.items()
        )

        # If input is directly a SQL statement (e.g. testing AC6 DROP TABLE), validate directly without fallback rewrite!
        q_stripped = question.strip()
        is_direct_sql = bool(re.match(r"^(select|with|drop|delete|update|insert|alter|pragma|create|truncate)\b", q_stripped, re.IGNORECASE))

        if is_direct_sql:
            try:
                res = run_sql(q_stripped, db_path, audit_logger=audit_logger, question="Direct SQL query")
                return {
                    "ok": True,
                    "mode": "direct_sql",
                    "sql": res["sql"],
                    "query_id": res["query_id"],
                    "columns": res["columns"],
                    "rows": res["rows"],
                    "row_count": res["row_count"],
                    "execution_ms": res["execution_ms"],
                    "small_sample_warnings": res["small_sample_warnings"],
                    "answer": f"Executed read-only query ({res['query_id']}); returned {res['row_count']} rows in {res['execution_ms']} ms.",
                    "chart_spec": self._auto_chart_spec(res, "Direct SQL Result"),
                }
            except SQLValidationError as exc:
                return {
                    "ok": False,
                    "blocked": True,
                    "error": str(exc),
                    "sql": q_stripped,
                }
            except Exception as exc:
                return {
                    "ok": False,
                    "blocked": False,
                    "error": f"SQL execution error: {exc}",
                    "sql": q_stripped,
                }

        # NL-to-SQL with up to MAX_LLM_RETRIES (3) retries if LLM is active
        last_error = ""
        used_provider = self.provider
        generated_sql = None
        intent_note = ""

        if self.provider in {"anthropic", "ollama"}:
            for attempt in range(MAX_LLM_RETRIES):
                try:
                    candidate_sql = self._call_llm_for_sql(question, schema_text, error_feedback=last_error)
                    if candidate_sql:
                        res = run_sql(candidate_sql, db_path, audit_logger=audit_logger, question=question)
                        return {
                            "ok": True,
                            "mode": f"llm_{self.provider}",
                            "attempts": attempt + 1,
                            "sql": res["sql"],
                            "query_id": res["query_id"],
                            "columns": res["columns"],
                            "rows": res["rows"],
                            "row_count": res["row_count"],
                            "execution_ms": res["execution_ms"],
                            "small_sample_warnings": res["small_sample_warnings"],
                            "answer": self._summarize_query_result(question, res),
                            "chart_spec": self._auto_chart_spec(res, question),
                        }
                except Exception as exc:
                    last_error = str(exc)

            # Fallback to deterministic parser if LLM fails all retries (SRS 7.5)
            used_provider = "deterministic_fallback"

        generated_sql, intent_note = self._rule_based_nl_to_sql(question)
        res = run_sql(generated_sql, db_path, audit_logger=audit_logger, question=question)
        return {
            "ok": True,
            "mode": used_provider,
            "intent": intent_note,
            "llm_retry_error": last_error or None,
            "sql": res["sql"],
            "query_id": res["query_id"],
            "columns": res["columns"],
            "rows": res["rows"],
            "row_count": res["row_count"],
            "execution_ms": res["execution_ms"],
            "small_sample_warnings": res["small_sample_warnings"],
            "answer": self._summarize_query_result(question, res),
            "chart_spec": self._auto_chart_spec(res, question),
        }

    @staticmethod
    def _summarize_query_result(question: str, res: dict[str, Any]) -> str:
        rows = res["rows"]
        if not rows:
            return f"Query {res['query_id']} executed successfully but returned 0 matching rows."
        if len(rows) == 1:
            kv = ", ".join(f"{k}={v}" for k, v in rows[0].items())
            return f"[{res['query_id']}] {kv}."
        first = rows[0]
        kv_top = ", ".join(f"{k}={v}" for k, v in list(first.items())[:5])
        warn_txt = f" Note: {len(res['small_sample_warnings'])} small-sample group(s) (<{SMALL_SAMPLE_THRESHOLD})." if res["small_sample_warnings"] else ""
        return f"[{res['query_id']}] Returned {len(rows)} rows in {res['execution_ms']} ms. Top row: {kv_top}.{warn_txt}"

    @staticmethod
    def _auto_chart_spec(res: dict[str, Any], title: str) -> dict[str, Any] | None:
        rows = res.get("rows", [])
        cols = res.get("columns", [])
        if not rows or len(rows) < 2 or len(cols) < 2:
            return None
        label_col = cols[0]
        numeric_col = None
        for preferred in ("placement_rate_pct", "avg_salary", "avg_placed_salary", "salary", "placed_count", "total_students"):
            if preferred in cols:
                numeric_col = preferred
                break
        if numeric_col is None:
            for c in cols[1:]:
                if isinstance(rows[0].get(c), (int, float)):
                    numeric_col = c
                    break
        if numeric_col is None:
            return None
        return {
            "type": "bar",
            "title": title[:70],
            "xlabel": label_col,
            "ylabel": numeric_col,
            "labels": [str(r.get(label_col, "")) for r in rows[:15]],
            "values": [float(r.get(numeric_col, 0) or 0) for r in rows[:15]],
        }
