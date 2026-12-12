"""Chart generator producing high-DPI Matplotlib PNGs and structured chart specs (FR8)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import CHARTS_DIR


PALETTE = {
    "primary": "#4f46e5",
    "secondary": "#0ea5e9",
    "emerald": "#10b981",
    "amber": "#f59e0b",
    "rose": "#f43f5e",
    "slate": "#475569",
    "muted": "#94a3b8",
    "bg": "#ffffff",
    "grid": "#e2e8f0",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
    }
)


def make_chart(chart_spec: dict[str, Any], filename: str, output_dir: Path = CHARTS_DIR) -> str:
    """Render a chart from a structured specification and return its saved PNG path (SRS 7.2)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / filename
    chart_type = chart_spec.get("type", "bar")
    title = chart_spec.get("title", "Analysis Chart")
    xlabel = chart_spec.get("xlabel", "")
    ylabel = chart_spec.get("ylabel", "")

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    if chart_type == "bar":
        labels = chart_spec.get("labels", [])
        values = chart_spec.get("values", [])
        colors = chart_spec.get("colors", [PALETTE["primary"]] * len(labels))
        bars = ax.bar(labels, values, color=colors, width=0.56, zorder=3)
        ax.set_axisbelow(True)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (max(values) * 0.02 if values else 1),
                f"{val:.1f}" if isinstance(val, float) else str(val),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#1e293b",
            )
        if values:
            ax.set_ylim(0, max(values) * 1.18)
        if len(labels) > 4:
            plt.xticks(rotation=15, ha="right")

    elif chart_type == "grouped_bar":
        labels = chart_spec.get("labels", [])
        series = chart_spec.get("series", [])
        x = np.arange(len(labels))
        n_series = max(len(series), 1)
        width = 0.72 / n_series
        palette_list = [PALETTE["emerald"], PALETTE["rose"], PALETTE["secondary"], PALETTE["amber"]]
        max_v = 0.0
        for i, s in enumerate(series):
            vals = s.get("values", [])
            max_v = max(max_v, max(vals) if vals else 0)
            offset = (i - (n_series - 1) / 2) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                label=s.get("name", f"Series {i+1}"),
                color=s.get("color", palette_list[i % len(palette_list)]),
                zorder=3,
            )
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (max_v * 0.015 if max_v else 1),
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#1e293b",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        if max_v > 0:
            ax.set_ylim(0, max_v * 1.18)
        ax.legend(frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", fontsize=8.5)

    elif chart_type == "horizontal_bar":
        labels = chart_spec.get("labels", [])
        values = chart_spec.get("values", [])
        colors = chart_spec.get("colors", [PALETTE["primary"]] * len(labels))
        y_pos = np.arange(len(labels))
        bars = ax.barh(y_pos, values, color=colors, height=0.58, zorder=3)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.invert_yaxis()
        max_v = max([abs(v) for v in values], default=1)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_width() + max_v * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}" if isinstance(val, float) else str(val),
                va="center",
                ha="left",
                fontsize=8.5,
                fontweight="bold",
                color="#1e293b",
            )
        ax.set_xlim(0, max_v * 1.22)

    elif chart_type == "confusion_matrix":
        cm = np.array(chart_spec.get("matrix", [[0, 0], [0, 0]]))
        labels = chart_spec.get("labels", ["Not Placed", "Placed"])
        im = ax.imshow(cm, cmap="Blues", aspect="auto")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        thresh = cm.max() / 2.0 if cm.size else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=13,
                    fontweight="bold",
                    color="white" if cm[i, j] > thresh else "#0f172a",
                )
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0f172a", pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.5, color="#334155")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5, color="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def generate_dashboard_charts(
    sql_results: dict[str, dict[str, Any]],
    factor_importance: dict[str, Any],
    ml_metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build all core analytical charts and save PNG files (FR8)."""
    charts: list[dict[str, Any]] = []

    # 1. Placement Rate by Branch & Specialisation
    branch_rows = sql_results.get("Q1_branch_specialisation", {}).get("rows", [])
    if branch_rows:
        labels = [
            f"{r.get('degree_t', '')} / {r.get('specialisation', '')}".strip(" /")
            for r in branch_rows
        ]
        rates = [float(r.get("placement_rate_pct", 0)) for r in branch_rows]
        spec = {
            "id": "chart_branch_placement",
            "type": "bar",
            "title": "Placement Rate (%) by Branch & Specialisation",
            "xlabel": "Branch / Specialisation",
            "ylabel": "Placement Rate (%)",
            "labels": labels,
            "values": rates,
            "colors": [PALETTE["primary"], PALETTE["secondary"], PALETTE["emerald"], PALETTE["amber"], "#8b5cf6", "#ec4899"][: len(labels)],
            "query_id": "Q1_branch_specialisation",
        }
        path = make_chart(spec, "01_placement_by_branch.png")
        spec["image_url"] = f"/artifacts/charts/{Path(path).name}"
        charts.append(spec)

    # 2. Average Academic Percentages: Placed vs Unplaced
    acad_rows = sql_results.get("Q2_academic_placed_vs_unplaced", {}).get("rows", [])
    if acad_rows:
        placed_r = next((r for r in acad_rows if r.get("status") == "Placed"), {})
        unplaced_r = next((r for r in acad_rows if r.get("status") == "Not Placed"), {})
        labels = ["10th (ssc_p)", "12th (hsc_p)", "Degree/CGPA (degree_p)", "MBA (mba_p)"]
        placed_vals = [
            float(placed_r.get("avg_ssc_p", 0) or 0),
            float(placed_r.get("avg_hsc_p", 0) or 0),
            float(placed_r.get("avg_degree_p", 0) or 0),
            float(placed_r.get("avg_mba_p", 0) or 0),
        ]
        unplaced_vals = [
            float(unplaced_r.get("avg_ssc_p", 0) or 0),
            float(unplaced_r.get("avg_hsc_p", 0) or 0),
            float(unplaced_r.get("avg_degree_p", 0) or 0),
            float(unplaced_r.get("avg_mba_p", 0) or 0),
        ]
        spec = {
            "id": "chart_academic_scores",
            "type": "grouped_bar",
            "title": "Average Academic Scores: Placed vs Not Placed",
            "xlabel": "Academic Stage",
            "ylabel": "Average Percentage (%)",
            "labels": labels,
            "series": [
                {"name": "Placed", "values": placed_vals, "color": PALETTE["emerald"]},
                {"name": "Not Placed", "values": unplaced_vals, "color": PALETTE["rose"]},
            ],
            "query_id": "Q2_academic_placed_vs_unplaced",
        }
        path = make_chart(spec, "02_academic_placed_vs_unplaced.png")
        spec["image_url"] = f"/artifacts/charts/{Path(path).name}"
        charts.append(spec)

    # 3. Work Experience (Internships) Impact on Placement Rate & Salary
    wx_rows = sql_results.get("Q3_workex_impact", {}).get("rows", [])
    if wx_rows:
        labels = [f"WorkExp: {r.get('workex', '')} (n={r.get('total_students', 0)})" for r in wx_rows]
        rates = [float(r.get("placement_rate_pct", 0) or 0) for r in wx_rows]
        spec = {
            "id": "chart_workex_placement",
            "type": "bar",
            "title": "Internships / Work Experience Impact on Placement Rate",
            "xlabel": "Work Experience",
            "ylabel": "Placement Rate (%)",
            "labels": labels,
            "values": rates,
            "colors": [PALETTE["emerald"], PALETTE["amber"]][: len(labels)],
            "query_id": "Q3_workex_impact",
        }
        path = make_chart(spec, "03_workex_impact.png")
        spec["image_url"] = f"/artifacts/charts/{Path(path).name}"
        charts.append(spec)

    # 4. Employability Test Score Bands vs Placement Rate
    etest_rows = sql_results.get("Q4_etest_bands", {}).get("rows", [])
    if etest_rows:
        labels = [f"{r.get('score_band', '')} (n={r.get('total_students', 0)})" for r in etest_rows]
        rates = [float(r.get("placement_rate_pct", 0) or 0) for r in etest_rows]
        spec = {
            "id": "chart_etest_bands",
            "type": "bar",
            "title": "Skills / Employability Test Score vs Placement Rate",
            "xlabel": "Employability Test Band (etest_p)",
            "ylabel": "Placement Rate (%)",
            "labels": labels,
            "values": rates,
            "colors": [PALETTE["secondary"]] * len(labels),
            "query_id": "Q4_etest_bands",
        }
        path = make_chart(spec, "04_etest_vs_placement.png")
        spec["image_url"] = f"/artifacts/charts/{Path(path).name}"
        charts.append(spec)

    # 5. Average Salary by Branch & Specialisation (Placed Only)
    sal_rows = sql_results.get("Q5_salary_by_branch_spec", {}).get("rows", [])
    if sal_rows:
        labels = [
            f"{r.get('degree_t', '')} / {r.get('specialisation', '')}".strip(" /")
            for r in sal_rows
        ]
        avgs = [round(float(r.get("avg_salary", 0) or 0) / 1000, 1) for r in sal_rows]
        spec = {
            "id": "chart_salary_breakdown",
            "type": "bar",
            "title": "Average Salary (INR Thousands) by Branch & Specialisation (Placed Only)",
            "xlabel": "Branch / Specialisation",
            "ylabel": "Avg Salary (INR '000)",
            "labels": labels,
            "values": avgs,
            "colors": [PALETTE["primary"], PALETTE["emerald"], PALETTE["secondary"], PALETTE["amber"], "#8b5cf6", "#ec4899"][: len(labels)],
            "query_id": "Q5_salary_by_branch_spec",
        }
        path = make_chart(spec, "05_salary_by_branch.png")
        spec["image_url"] = f"/artifacts/charts/{Path(path).name}"
        charts.append(spec)

    # 6. Top Factor Importance (Placement)
    corrs = factor_importance.get("placement_correlations", [])[:7]
    if corrs:
        spec = {
            "id": "chart_factor_importance",
            "type": "horizontal_bar",
            "title": "Top Factors Correlated with Placement (|r|)",
            "xlabel": "Absolute Correlation |r| with Placement Status",
            "ylabel": "",
            "labels": [c["label"] for c in corrs],
            "values": [c["abs_correlation"] for c in corrs],
            "colors": [PALETTE["primary"] if c["correlation"] >= 0 else PALETTE["rose"] for c in corrs],
            "query_id": "Q6_factor_rankings",
        }
        path = make_chart(spec, "06_factor_importance.png")
        spec["image_url"] = f"/artifacts/charts/{Path(path).name}"
        charts.append(spec)

    # 7. Confusion Matrix for Best Model
    best = ml_metrics.get("best_model", {})
    cm_info = best.get("confusion_matrix", {})
    if cm_info.get("matrix"):
        spec = {
            "id": "chart_confusion_matrix",
            "type": "confusion_matrix",
            "title": f"Confusion Matrix — {best.get('model_name', 'Best Model')} (Test Set)",
            "xlabel": "Predicted Label",
            "ylabel": "Actual Label",
            "labels": cm_info.get("labels", ["Not Placed", "Placed"]),
            "matrix": cm_info["matrix"],
            "query_id": "ML_MODEL",
        }
        path = make_chart(spec, "07_confusion_matrix.png")
        spec["image_url"] = f"/artifacts/charts/{Path(path).name}"
        charts.append(spec)

    return charts
