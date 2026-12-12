"""Generate high-DPI PNG images for System Architecture and Class Diagram inside docs/."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


DOCS_DIR = Path(__file__).resolve().parent


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    face: str = "#ffffff",
    edge: str = "#4f46e5",
    header_face: str = "#eef2ff",
    title_color: str = "#1e1b4b",
    fontsize_title: float = 9.5,
    fontsize_body: float = 7.8,
) -> None:
    outer = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        linewidth=1.5,
        edgecolor=edge,
        facecolor=face,
        zorder=2,
    )
    ax.add_patch(outer)

    header_h = min(0.055, h * 0.30)
    header = FancyBboxPatch(
        (x, y + h - header_h),
        w,
        header_h,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        linewidth=1.0,
        edgecolor=edge,
        facecolor=header_face,
        zorder=3,
    )
    ax.add_patch(header)

    ax.text(
        x + w / 2,
        y + h - header_h / 2,
        title,
        ha="center",
        va="center",
        fontsize=fontsize_title,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    if body:
        ax.text(
            x + 0.012,
            y + h - header_h - 0.018,
            body,
            ha="left",
            va="top",
            fontsize=fontsize_body,
            color="#334155",
            family="DejaVu Sans",
            linespacing=1.35,
            zorder=4,
        )


def _draw_arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str = "",
    color: str = "#475569",
    style: str = "->",
    linestyle: str = "-",
) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle=style, color=color, lw=1.4, linestyle=linestyle, shrinkA=2, shrinkB=2),
        zorder=5,
    )
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(
            mx,
            my + 0.012,
            label,
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#1e293b",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.6),
            zorder=6,
        )


def render_system_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(13.5, 8.2), dpi=180)
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.965,
        "System Architecture — Campus Placement Data Analytics & ML Pipeline",
        ha="center",
        va="top",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
    )

    # Layer 1: Frontend
    _draw_box(
        ax,
        0.04,
        0.77,
        0.92,
        0.145,
        "Frontend Presentation Layer (frontend/)",
        "• frontend/index.html + frontend/css/styles.css: Single-page responsive executive dashboard\n"
        "• frontend/js/app.js: Interactive SVG charts, CSV upload & mapping modal, Live Student Predictor, NL-to-SQL Console",
        edge="#0ea5e9",
        header_face="#e0f2fe",
        title_color="#0c4a6e",
    )

    # Layer 2: FastAPI
    _draw_box(
        ax,
        0.04,
        0.56,
        0.92,
        0.135,
        "FastAPI Web Server & REST API Layer (backend/app.py)",
        "• Routes: /api/load-sample, /api/upload, /api/confirm-mapping, /api/dashboard, /api/ask, /api/predict, /api/retrain, /api/export/*\n"
        "• Static Mounts: /css -> frontend/css, /js -> frontend/js, /artifacts -> artifacts/, /architecture-assets -> docs/",
        edge="#4f46e5",
        header_face="#eef2ff",
        title_color="#1e1b4b",
    )

    # Layer 3: Core Services
    _draw_box(
        ax,
        0.04,
        0.29,
        0.28,
        0.20,
        "PipelineService (pipeline.py)",
        "• stage_csv()\n• execute_pipeline()\n• load_sample_dataset()\n• ask()\nCoordinates ingestion, SQL,\nML, charts & PDF state.",
        edge="#6366f1",
        header_face="#eef2ff",
    )
    _draw_box(
        ax,
        0.36,
        0.29,
        0.28,
        0.20,
        "LLM & NL-to-SQL (llm_orchestrator.py)",
        "• Claude API / Ollama / Fallback\n• 9 Core Analytical Queries\n• Grounded Plain-English Insights\n• Up to 3 SQL Error Retries\n• Traceable Query IDs (AC5)",
        edge="#8b5cf6",
        header_face="#f3e8ff",
    )
    _draw_box(
        ax,
        0.68,
        0.29,
        0.28,
        0.20,
        "ML & Visualization (ml_pipeline.py, charts.py)",
        "• Factor Correlations (Placement & Salary)\n• LR / DT / RF (5-Fold CV, seed=42)\n• Salary Regression (Placed Only)\n• Live Student Predictor\n• High-DPI Charts & Multi-Page PDF",
        edge="#10b981",
        header_face="#d1fae5",
        title_color="#065f46",
    )

    # Layer 4: Persistence & Guardrails
    _draw_box(
        ax,
        0.04,
        0.04,
        0.28,
        0.18,
        "Ingestion & 3NF Loader (ingestion.py)",
        "• CSV validation & target detection\n• Profiling & confidence mapping\n• Cleaning (NULL salary if unplaced)\n• Loads students, academics, placements",
        edge="#f59e0b",
        header_face="#fef3c7",
        title_color="#78350f",
    )
    _draw_box(
        ax,
        0.36,
        0.04,
        0.28,
        0.18,
        "Guardrailed SQLite (sql_engine.py + db/)",
        "• Read-only URI (?mode=ro)\n• Blocks DROP/DELETE/UPDATE\n• Caps rows (500) & time (5s)\n• Flags small samples (n < 10)\n• SQLAuditLogger -> audit JSON",
        edge="#e11d48",
        header_face="#ffe4e6",
        title_color="#881337",
    )
    _draw_box(
        ax,
        0.68,
        0.04,
        0.28,
        0.18,
        "Artifacts & Exports (artifacts/)",
        "• placement_model.joblib & salary_model.joblib\n• placement_analytics_report.pdf\n• cleaned_placement_data.csv\n• charts/*.png & model_metrics.json",
        edge="#475569",
        header_face="#e2e8f0",
        title_color="#0f172a",
    )

    # Arrows
    _draw_arrow(ax, 0.50, 0.77, 0.50, 0.70, "HTTP / JSON + Static Assets")
    _draw_arrow(ax, 0.25, 0.56, 0.18, 0.50, "Orchestrate")
    _draw_arrow(ax, 0.32, 0.39, 0.36, 0.39, "SQL + Insights")
    _draw_arrow(ax, 0.64, 0.39, 0.68, 0.39, "Train & Chart")
    _draw_arrow(ax, 0.18, 0.29, 0.18, 0.23, "Validate & Load")
    _draw_arrow(ax, 0.32, 0.13, 0.36, 0.13, "3NF DB")
    _draw_arrow(ax, 0.50, 0.29, 0.50, 0.23, "SELECT Only")
    _draw_arrow(ax, 0.82, 0.29, 0.82, 0.23, "Save Exports")

    out_path = DOCS_DIR / "system_architecture.png"
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def render_class_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(14.0, 8.8), dpi=180)
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.968,
        "Class & Module Diagram — Campus Placement Analytics Backend",
        ha="center",
        va="top",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
    )

    # Row 1: Top (y=0.66..0.92)
    _draw_box(
        ax,
        0.03,
        0.67,
        0.28,
        0.24,
        "Pydantic Schemas (app.py)",
        "ConfirmMappingRequest(target, override)\n"
        "RetrainRequest(include_gender: bool)\n"
        "AskRequest(question: str)\n"
        "PredictRequest(degree_p, ssc_p, hsc_p,\n"
        "  mba_p, etest_p, workex, degree_t, ...)\n"
        "LLMConfigRequest(provider, keys, host)",
        edge="#0ea5e9",
        header_face="#e0f2fe",
        title_color="#0c4a6e",
        fontsize_body=7.4,
    )

    _draw_box(
        ax,
        0.36,
        0.65,
        0.28,
        0.26,
        "class PipelineService",
        "+ db_path: Path\n"
        "+ audit_logger: SQLAuditLogger\n"
        "+ llm: LLMOrchestrator\n"
        "+ pending_df / profile / mapping\n"
        "+ dashboard_state: dict?\n"
        "──────────────────────────\n"
        "+ stage_csv() / execute_pipeline()\n"
        "+ load_sample_dataset() / ask()",
        edge="#4f46e5",
        header_face="#eef2ff",
        fontsize_body=7.5,
    )

    _draw_box(
        ax,
        0.69,
        0.65,
        0.28,
        0.26,
        "class LLMOrchestrator",
        "+ provider: str\n"
        "+ anthropic_api_key / model\n"
        "+ ollama_host / model\n"
        "──────────────────────────\n"
        "+ configure() / status()\n"
        "+ run_core_analyses(db, logger)\n"
        "+ generate_grounded_findings(...)\n"
        "+ answer_question(q, db, schema)",
        edge="#8b5cf6",
        header_face="#f3e8ff",
        fontsize_body=7.4,
    )

    # Row 2: Middle (y=0.35..0.57)
    _draw_box(
        ax,
        0.03,
        0.34,
        0.28,
        0.23,
        "<<module>> ingestion.py",
        "+ validate_csv_bytes(bytes, name)\n"
        "+ detect_target_column(df)\n"
        "+ profile_dataset(df)\n"
        "+ infer_column_mapping(df, target)\n"
        "+ clean_and_normalize(df, map)\n"
        "+ load_to_sqlite(clean_df, db_path)",
        edge="#f59e0b",
        header_face="#fef3c7",
        title_color="#78350f",
        fontsize_body=7.4,
    )

    _draw_box(
        ax,
        0.36,
        0.34,
        0.28,
        0.23,
        "<<module>> ml_pipeline.py",
        "+ compute_factor_importance(df)\n"
        "+ train_placement_models(df)\n"
        "+ train_salary_model(df)\n"
        "+ predict_student(payload)\n"
        "- _aggregate_feature_importance()\n"
        "- _build_feature_lists()",
        edge="#10b981",
        header_face="#d1fae5",
        title_color="#065f46",
        fontsize_body=7.4,
    )

    _draw_box(
        ax,
        0.69,
        0.34,
        0.28,
        0.23,
        "<<module>> sql_engine.py",
        "+ validate_sql(sql, schema_info)\n"
        "+ run_sql(sql, db, logger, qid, q)\n"
        "- _strip_sql_comments_and_strings()\n"
        "- _detect_small_samples(cols, rows)",
        edge="#e11d48",
        header_face="#ffe4e6",
        title_color="#881337",
        fontsize_body=7.4,
    )

    # Row 3: Bottom (y=0.04..0.24)
    _draw_box(
        ax,
        0.03,
        0.04,
        0.44,
        0.21,
        "<<modules>> charts.py & report_export.py",
        "charts.py:\n"
        "  + make_chart(chart_spec, filename, output_dir) -> str\n"
        "  + generate_dashboard_charts(sql_res, factor_imp, ml) -> list\n"
        "report_export.py:\n"
        "  + generate_pdf_report(dashboard_state, out_path) -> Path",
        edge="#475569",
        header_face="#e2e8f0",
        title_color="#0f172a",
        fontsize_body=7.5,
    )

    _draw_box(
        ax,
        0.53,
        0.04,
        0.44,
        0.21,
        "class SQLAuditLogger & SQLValidationError",
        "SQLAuditLogger:\n"
        "  + entries: list[dict]\n"
        "  + clear() / record(entry) / get_all()\n"
        "SQLValidationError(ValueError):\n"
        "  Raised when validate_sql() blocks unsafe SQL or invalid schema.",
        edge="#e11d48",
        header_face="#ffe4e6",
        title_color="#881337",
        fontsize_body=7.5,
    )

    # Clean non-overlapping UML-style arrows routed strictly through gutters
    _draw_arrow(ax, 0.31, 0.79, 0.36, 0.79, "requests")
    _draw_arrow(ax, 0.64, 0.79, 0.69, 0.79, "owns (1:1)")
    _draw_arrow(ax, 0.39, 0.65, 0.25, 0.57, "uses", linestyle="--")
    _draw_arrow(ax, 0.50, 0.65, 0.50, 0.57, "trains ML", linestyle="--")
    _draw_arrow(ax, 0.83, 0.65, 0.83, 0.57, "runs SQL", linestyle="--")
    _draw_arrow(ax, 0.83, 0.34, 0.83, 0.25, "logs / raises", linestyle="--")
    # Clean gutter path from PipelineService to SQLAuditLogger (x=0.665 gutter)
    ax.plot([0.64, 0.665, 0.665], [0.69, 0.69, 0.26], color="#475569", lw=1.4, linestyle="--", zorder=5)
    _draw_arrow(ax, 0.665, 0.27, 0.665, 0.25, "owns audit", linestyle="--")

    # Clean gutter path from PipelineService to charts/report_export (x=0.335 gutter)
    ax.plot([0.36, 0.335, 0.335], [0.69, 0.69, 0.26], color="#475569", lw=1.4, linestyle="--", zorder=5)
    _draw_arrow(ax, 0.335, 0.27, 0.335, 0.25, "renders PDF/PNG", linestyle="--")

    out_path = DOCS_DIR / "class_diagram.png"
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p1 = render_system_architecture()
    p2 = render_class_diagram()
    print(f"Generated: {p1}")
    print(f"Generated: {p2}")
