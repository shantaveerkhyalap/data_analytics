"""Central configuration and guardrail constants for the Placement Analytics pipeline."""

from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
BASE_DIR = BACKEND_DIR.parent
DATA_DIR = BASE_DIR / "data"
DB_DIR = BASE_DIR / "db"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
CHARTS_DIR = ARTIFACTS_DIR / "charts"
FRONTEND_DIR = BASE_DIR / "frontend"
DOCS_DIR = BASE_DIR / "docs"

SAMPLE_DATASET_PATH = DATA_DIR / "Placement_Data_Full_Class.csv"
DEFAULT_DB_PATH = DB_DIR / "placement.db"

RANDOM_SEED = 42
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB upload cap (NFR Security)
MIN_DATASET_ROWS = 10
MAX_SQL_ROWS = 500
SQL_TIMEOUT_SECONDS = 5.0
SMALL_SAMPLE_THRESHOLD = 10  # Guardrail 7.3: flag groups with < 10 students
MAX_LLM_RETRIES = 3  # NFR Reliability: retry SQL/code failures up to 3 times

# Ensure runtime directories exist
for _dir in (DATA_DIR, DB_DIR, ARTIFACTS_DIR, CHARTS_DIR, DOCS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
