"""FastAPI backend serving the Campus Placement Data Analytics & ML Dashboard."""

from __future__ import annotations

from contextlib import asynccontextmanager
import sys
from pathlib import Path
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.config import ARTIFACTS_DIR, DOCS_DIR, FRONTEND_DIR, SAMPLE_DATASET_PATH
from src.ml_pipeline import predict_student
from src.pipeline import PipelineService


pipeline_service = PipelineService()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Auto-load Kaggle Campus Recruitment dataset at startup so the dashboard is immediately live."""
    if SAMPLE_DATASET_PATH.exists():
        try:
            pipeline_service.load_sample_dataset(include_gender=False)
        except Exception as exc:
            print(f"[Startup warning] Could not preload sample dataset: {exc}")
    yield


app = FastAPI(
    title="Campus Placement Data Analytics & ML Dashboard",
    version="1.0.0",
    lifespan=lifespan,
)

FRONTEND_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")
app.mount("/artifacts", StaticFiles(directory=str(ARTIFACTS_DIR)), name="artifacts")
app.mount("/architecture-assets", StaticFiles(directory=str(DOCS_DIR)), name="architecture_assets")


@app.get("/architecture", response_class=HTMLResponse)
def serve_architecture_page() -> HTMLResponse:
    html = """<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>System Architecture & Class Diagram</title>
<style>body{font-family:system-ui,sans-serif;background:#f8fafc;color:#0f172a;margin:24px auto;max-width:1280px;padding:0 16px;}
.card{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:20px;margin-bottom:20px;}
img{max-width:100%;height:auto;border:1px solid #e2e8f0;border-radius:8px;}</style></head>
<body><h1>System Architecture & Class Diagram</h1>
<p><a href="/">← Back to Dashboard</a> · <a href="/architecture-assets/architecture.md" target="_blank">View Mermaid Markdown (architecture.md)</a></p>
<div class="card"><h2>System Architecture</h2><img src="/architecture-assets/system_architecture.png" alt="System Architecture" /></div>
<div class="card"><h2>Class & Module Diagram</h2><img src="/architecture-assets/class_diagram.png" alt="Class Diagram" /></div>
</body></html>"""
    return HTMLResponse(html)


class ConfirmMappingRequest(BaseModel):
    target_column: str | None = None
    mapping_override: dict[str, str] = {}
    include_gender: bool = False


class RetrainRequest(BaseModel):
    include_gender: bool = False


class AskRequest(BaseModel):
    question: str


class PredictRequest(BaseModel):
    degree_p: float = 68.0
    ssc_p: float = 70.0
    hsc_p: float = 70.0
    mba_p: float = 63.0
    etest_p: float = 72.0
    workex: str = "Yes"
    degree_t: str = "Sci&Tech"
    specialisation: str = "Mkt&Fin"
    hsc_s: str = "Commerce"
    ssc_b: str = "Central"
    hsc_b: str = "Central"
    gender: str = "M"


class LLMConfigRequest(BaseModel):
    provider: str = "deterministic"
    anthropic_api_key: str | None = None
    ollama_host: str | None = None
    ollama_model: str | None = None


@app.get("/", response_class=HTMLResponse)
def serve_index() -> HTMLResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>Dashboard UI not found</h1>", status_code=404)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "dashboard_ready": pipeline_service.dashboard_state is not None,
        "llm": pipeline_service.llm.status(),
    }


@app.get("/api/dashboard")
def get_dashboard() -> dict[str, Any]:
    if pipeline_service.dashboard_state is None:
        return {"ready": False, "message": "Upload a CSV or load the sample Kaggle dataset."}
    return pipeline_service.dashboard_state


@app.post("/api/load-sample")
def load_sample(include_gender: bool = False) -> dict[str, Any]:
    try:
        return pipeline_service.load_sample_dataset(include_gender=include_gender)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/upload")
async def upload_csv(
    file: UploadFile = File(...),
    auto_run: bool = Form(True),
    target_column: str | None = Form(None),
    include_gender: bool = Form(False),
) -> dict[str, Any]:
    content = await file.read()
    staged = pipeline_service.stage_csv(
        file_bytes=content,
        filename=file.filename or "uploaded.csv",
        target_override=target_column or None,
    )
    if not staged["valid"]:
        return {
            "status": "validation_error",
            "needs_target_selection": staged.get("needs_target_selection", False),
            "errors": staged["errors"],
            "meta": staged.get("meta", {}),
            "profile": staged.get("profile"),
            "mapping": staged.get("mapping"),
        }

    needs_confirm = staged["mapping"]["needs_confirmation"]
    if auto_run and not needs_confirm:
        state = pipeline_service.execute_pipeline(
            dataset_name=file.filename or "uploaded.csv",
            include_gender=include_gender,
        )
        return {"status": "completed", "dashboard": state}

    return {
        "status": "needs_mapping_confirmation",
        "meta": staged["meta"],
        "profile": staged["profile"],
        "mapping": staged["mapping"],
    }


@app.post("/api/confirm-mapping")
def confirm_mapping(req: ConfirmMappingRequest) -> dict[str, Any]:
    if pipeline_service.pending_df is None:
        raise HTTPException(status_code=400, detail="No uploaded dataset is staged.")
    if req.target_column:
        pipeline_service.pending_mapping = pipeline_service.pending_mapping or {}
        if "mappings" in pipeline_service.pending_mapping:
            pipeline_service.pending_mapping["mappings"]["target"]["column"] = req.target_column
            pipeline_service.pending_mapping["mappings"]["target"]["confidence"] = 1.0
    state = pipeline_service.execute_pipeline(
        mapping_override=req.mapping_override,
        include_gender=req.include_gender,
    )
    return {"status": "completed", "dashboard": state}


@app.post("/api/retrain")
def retrain(req: RetrainRequest) -> dict[str, Any]:
    if pipeline_service.pending_df is None and SAMPLE_DATASET_PATH.exists():
        return pipeline_service.load_sample_dataset(include_gender=req.include_gender)
    return pipeline_service.execute_pipeline(include_gender=req.include_gender)


@app.post("/api/ask")
def ask_question(req: AskRequest) -> dict[str, Any]:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question or SQL query cannot be empty.")
    try:
        return pipeline_service.ask(req.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    try:
        return predict_student(req.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/llm-config")
def configure_llm(req: LLMConfigRequest) -> dict[str, Any]:
    status = pipeline_service.llm.configure(
        provider=req.provider,
        anthropic_api_key=req.anthropic_api_key,
        ollama_host=req.ollama_host,
        ollama_model=req.ollama_model,
    )
    if pipeline_service.dashboard_state is not None:
        pipeline_service.dashboard_state["llm_status"] = status
    return status


@app.get("/api/export/pdf")
def export_pdf() -> FileResponse:
    pdf_path = ARTIFACTS_DIR / "placement_analytics_report.pdf"
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="PDF report not generated yet.")
    return FileResponse(str(pdf_path), media_type="application/pdf", filename="placement_analytics_report.pdf")


@app.get("/api/export/csv")
def export_csv() -> FileResponse:
    csv_path = ARTIFACTS_DIR / "cleaned_placement_data.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="Cleaned CSV not generated yet.")
    return FileResponse(str(csv_path), media_type="text/csv", filename="cleaned_placement_data.csv")


@app.get("/api/export/model")
def export_model() -> FileResponse:
    model_path = ARTIFACTS_DIR / "placement_model.joblib"
    if not model_path.exists():
        raise HTTPException(status_code=404, detail="Model file not generated yet.")
    return FileResponse(str(model_path), media_type="application/octet-stream", filename="placement_model.joblib")


@app.get("/api/export/audit-log")
def export_audit_log() -> FileResponse:
    log_path = ARTIFACTS_DIR / "sql_audit_log.json"
    if not log_path.exists():
        raise HTTPException(status_code=404, detail="SQL audit log not generated yet.")
    return FileResponse(str(log_path), media_type="application/json", filename="sql_audit_log.json")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
