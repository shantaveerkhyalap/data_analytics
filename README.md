# Campus Placement Data Analytics & ML Pipeline

An end-to-end **DBMS + Machine Learning** web application organized cleanly into **backend** and **frontend** folders. It analyses the Kaggle Campus Recruitment dataset (`Placement_Data_Full_Class.csv`, 215 students) or any uploaded placement CSV, loads it into a **3NF normalized SQLite database**, executes **guardrailed read-only SQL**, generates interactive visual analytics and high-DPI Matplotlib charts, trains and compares **scikit-learn** classification & salary regression models, and serves a single-page interactive dashboard.

## Project Structure

```text
Placement_project/
├── backend/
│   ├── app.py                   # FastAPI server & REST API entrypoint
│   ├── requirements.txt         # Python dependencies
│   ├── src/
│   │   ├── config.py            # Paths, reproducible seed (42), security/guardrail limits
│   │   ├── ingestion.py         # CSV validation, profiling, column mapping, cleaning, 3NF SQLite loader
│   │   ├── sql_engine.py        # Read-only SQL validator, small-sample warnings, audit logger
│   │   ├── ml_pipeline.py       # Factor correlations, ML classification, salary regression, inference
│   │   ├── charts.py            # High-DPI Matplotlib chart generator
│   │   ├── llm_orchestrator.py  # Claude API / Ollama / deterministic SQL-grounded orchestrator & NL-to-SQL
│   │   ├── report_export.py     # Multi-page PDF report generator
│   │   └── pipeline.py          # Automated end-to-end pipeline coordinator
│   └── tests/
│       └── test_suite.py        # Automated verification suite (AC1–AC7)
├── frontend/
│   ├── index.html               # Single-page dashboard UI
│   ├── css/
│   │   └── styles.css           # Dashboard styling
│   └── js/
│       └── app.js               # Interactive SVG charts, predictor, NL-to-SQL & API integration
├── data/
│   └── Placement_Data_Full_Class.csv
├── db/
│   └── placement.db
├── artifacts/                   # Generated charts, PDF report, models (.joblib), audit log
└── README.md
```

## Running Locally

```powershell
py -3.12 backend/app.py
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## Running Automated Tests

```powershell
py -3.12 backend/tests/test_suite.py
```
