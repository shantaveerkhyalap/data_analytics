"""PDF and CSV report exporter (FR16)."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from src.config import ARTIFACTS_DIR


def generate_pdf_report(dashboard_state: dict[str, Any], out_path: Path | None = None) -> Path:
    """Create a multi-page analytical PDF report grounded in executed SQL and ML results."""
    pdf_path = out_path or (ARTIFACTS_DIR / "placement_analytics_report.pdf")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    kpis = dashboard_state.get("kpis", {})
    findings = dashboard_state.get("findings", [])
    ml = dashboard_state.get("ml_metrics", {})
    sal_reg = dashboard_state.get("salary_regression", {})
    charts = dashboard_state.get("charts", [])

    with PdfPages(pdf_path) as pdf:
        # Page 1: Executive Summary & Grounded Findings
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)  # A4 portrait
        fig.patch.set_facecolor("#ffffff")
        ax = fig.add_axes([0.07, 0.05, 0.86, 0.90])
        ax.axis("off")

        y = 0.98
        ax.text(0.0, y, "Campus Placement Data Analytics Report", fontsize=18, fontweight="bold", color="#0f172a", va="top")
        y -= 0.032
        ax.text(
            0.0,
            y,
            f"Dataset: {dashboard_state.get('dataset_name', 'Campus Recruitment')} | "
            f"Rows: {kpis.get('total_students', 0)} | Seed: {ml.get('random_seed', 42)}",
            fontsize=9.5,
            color="#475569",
            va="top",
        )
        y -= 0.035

        # KPI Banner
        kpi_line = (
            f"Placement Rate: {kpis.get('placement_rate_pct', 0)}%   |   "
            f"Placed: {kpis.get('placed_count', 0)} / {kpis.get('total_students', 0)}   |   "
            f"Avg Salary: INR {int(kpis.get('avg_placed_salary', 0) or 0):,}   |   "
            f"Best Model Acc: {kpis.get('best_model_accuracy', 0)}% (Baseline: {kpis.get('majority_baseline_accuracy', 0)}%)"
        )
        ax.text(
            0.0,
            y,
            kpi_line,
            fontsize=9,
            fontweight="bold",
            color="#1e293b",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#eef2ff", edgecolor="#c7d2fe"),
            va="top",
        )
        y -= 0.06

        ax.text(0.0, y, "Key Findings (Grounded in Read-Only SQL Queries)", fontsize=12.5, fontweight="bold", color="#1e1b4b", va="top")
        y -= 0.03

        for f_item in findings:
            ax.text(0.0, y, f"• {f_item['title']} [{f_item['query_id']}]", fontsize=10, fontweight="bold", color="#0f172a", va="top")
            y -= 0.022
            wrapped = textwrap.fill(f_item["text"], width=98)
            line_count = wrapped.count("\n") + 1
            ax.text(0.02, y, wrapped, fontsize=8.8, color="#334155", va="top")
            y -= 0.019 * line_count + 0.015

        # Model Comparison Summary
        y -= 0.01
        ax.text(0.0, y, "Machine Learning Model Comparison", fontsize=12.5, fontweight="bold", color="#1e1b4b", va="top")
        y -= 0.028
        for m in ml.get("comparison", []):
            line = (
                f"{m['model_name']:<22} Test Acc: {m['test_accuracy']:>5.2f}%  |  "
                f"CV Acc: {m['cv_accuracy_mean']:>5.2f}% ± {m['cv_accuracy_std']:>4.2f}%  |  "
                f"F1: {m['f1_score']:.4f}  |  ROC-AUC: {m['roc_auc']:.4f}"
            )
            ax.text(0.01, y, line, fontsize=8.5, family="monospace", color="#1e293b", va="top")
            y -= 0.022

        if sal_reg.get("available"):
            y -= 0.012
            ax.text(
                0.01,
                y,
                f"Salary Regression (Placed Only, n={sal_reg['sample_size']}): {sal_reg['best_model_name']} | "
                f"R²={sal_reg['r2_score']} | MAE=INR {int(sal_reg['mae']):,}",
                fontsize=8.8,
                color="#334155",
                va="top",
            )
            y -= 0.025

        ax.text(
            0.0,
            0.02,
            "Honesty & Ethics Notice: Statistical associations do not establish causation. "
            "Salary is excluded from placement predictors to prevent leakage; gender is excluded for fairness.",
            fontsize=7.8,
            color="#64748b",
            style="italic",
            va="bottom",
        )

        pdf.savefig(fig)
        plt.close(fig)

        # Page 2+: Analytical Charts (2 per page)
        chart_paths = [ARTIFACTS_DIR / "charts" / Path(c["image_url"]).name for c in charts if c.get("image_url")]
        for idx in range(0, len(chart_paths), 2):
            fig_c = plt.figure(figsize=(8.27, 11.69), dpi=150)
            fig_c.patch.set_facecolor("#ffffff")
            pair = chart_paths[idx : idx + 2]
            for pos, cpath in enumerate(pair):
                if not cpath.exists():
                    continue
                ax_img = fig_c.add_axes([0.06, 0.52 - pos * 0.47, 0.88, 0.42])
                img = mpimg.imread(str(cpath))
                ax_img.imshow(img)
                ax_img.axis("off")
            pdf.savefig(fig_c)
            plt.close(fig_c)

    return pdf_path
