# System Architecture, Class Diagram & 3NF Schema

This document describes the architecture, object-oriented class/module structure, and relational database design of the **Campus Placement Data Analytics & ML Pipeline**.

- Rendered System Architecture PNG: [system_architecture.png](./system_architecture.png)
- Rendered Class Diagram PNG: [class_diagram.png](./class_diagram.png)

---

## 1. System Architecture

```mermaid
flowchart TB
    subgraph Client["Frontend (frontend/)"]
        UI["index.html + styles.css"]
        JS["app.js (SVG Charts, Predictor, NL-to-SQL Console, Upload Flow)"]
        UI <--> JS
    end

    subgraph API["FastAPI Server (backend/app.py)"]
        ROUTES["REST Endpoints (/api/upload, /api/load-sample, /api/dashboard, /api/ask, /api/predict, /api/export/*)"]
        STATIC["Static Mounts (/css, /js, /artifacts, /architecture-assets)"]
    end

    subgraph Core["Orchestration & LLM Layer (backend/src/)"]
        PIPE["PipelineService (pipeline.py)"]
        LLM["LLMOrchestrator (llm_orchestrator.py)\nClaude API / Ollama / Deterministic Fallback"]
        AUDIT["SQLAuditLogger (sql_engine.py)"]
    end

    subgraph DataDBMS["Ingestion & 3NF DBMS"]
        ING["ingestion.py\nValidate, Profile, Map, Clean"]
        SQL["sql_engine.py\nRead-Only Validator & Executor (?mode=ro)"]
        DB[("SQLite DB (db/placement.db)\nstudents, academics, placements\n+ placement_records view")]
    end

    subgraph MLCharts["ML, Charts & Export"]
        ML["ml_pipeline.py\nFactor Correlations, LR / DT / RF, Salary Ridge/RF"]
        CH["charts.py\nMatplotlib High-DPI PNGs"]
        PDF["report_export.py\nPdfPages Multi-Page PDF"]
    end

    ART[("Artifacts (artifacts/)\n*.joblib, *.png, *.pdf, *.csv, *.json")]

    JS <-->|"HTTP / JSON"| ROUTES
    UI -->|"GET Assets"| STATIC
    ROUTES --> PIPE
    PIPE --> ING
    ING -->|"3NF Load"| DB
    PIPE --> LLM
    LLM -->|"Validated SELECT"| SQL
    SQL -->|"Read-Only URI"| DB
    SQL --> AUDIT
    PIPE --> ML
    PIPE --> CH
    PIPE --> PDF
    ML --> ART
    CH --> ART
    PDF --> ART
    AUDIT --> ART
```

---

## 2. Class Diagram

```mermaid
classDiagram
    class ConfirmMappingRequest {
        +str? target_column
        +dict~str,str~ mapping_override
        +bool include_gender
    }

    class RetrainRequest {
        +bool include_gender
    }

    class AskRequest {
        +str question
    }

    class PredictRequest {
        +float degree_p
        +float ssc_p
        +float hsc_p
        +float mba_p
        +float etest_p
        +str workex
        +str degree_t
        +str specialisation
        +str hsc_s
        +str ssc_b
        +str hsc_b
        +str gender
    }

    class LLMConfigRequest {
        +str provider
        +str? anthropic_api_key
        +str? ollama_host
        +str? ollama_model
    }

    class PipelineService {
        +Path db_path
        +SQLAuditLogger audit_logger
        +LLMOrchestrator llm
        +DataFrame? pending_df
        +dict pending_meta
        +dict pending_profile
        +dict pending_mapping
        +dict? dashboard_state
        +stage_csv(file_bytes, filename, target_override) dict
        +execute_pipeline(df, dataset_name, mapping_override, include_gender) dict
        +load_sample_dataset(include_gender) dict
        +ask(question) dict
    }

    class LLMOrchestrator {
        +str provider
        +str anthropic_api_key
        +str anthropic_model
        +str ollama_host
        +str ollama_model
        +configure(provider, anthropic_api_key, ollama_host, ollama_model) dict
        +status() dict
        +run_core_analyses(db_path, audit_logger) dict
        +generate_grounded_findings(sql_results, factor_importance, ml_metrics) list
        +answer_question(question, db_path, schema_info, audit_logger) dict
        -_call_llm_for_sql(question, schema_text, error_feedback) str?
        -_rule_based_nl_to_sql(question) tuple
    }

    class SQLAuditLogger {
        +list~dict~ entries
        +clear() void
        +record(entry) void
        +get_all() list~dict~
    }

    class SQLValidationError {
        <<ValueError>>
    }

    class IngestionModule {
        <<module: ingestion.py>>
        +validate_csv_bytes(file_bytes, filename) tuple
        +detect_target_column(df) tuple
        +profile_dataset(df) dict
        +infer_column_mapping(df, target_override) dict
        +clean_and_normalize(df, mapping_result) tuple
        +load_to_sqlite(clean_df, db_path) dict
        +get_schema_info(conn) dict
    }

    class SQLEngineModule {
        <<module: sql_engine.py>>
        +validate_sql(sql, schema_info) str
        +run_sql(sql, db_path, audit_logger, query_id, question) dict
    }

    class MLPipelineModule {
        <<module: ml_pipeline.py>>
        +compute_factor_importance(clean_df) dict
        +train_placement_models(clean_df, include_gender) dict
        +train_salary_model(clean_df, include_gender) dict
        +predict_student(payload) dict
    }

    class ChartsAndExportModules {
        <<modules: charts.py & report_export.py>>
        +make_chart(chart_spec, filename, output_dir) str
        +generate_dashboard_charts(sql_results, factor_importance, ml_metrics) list
        +generate_pdf_report(dashboard_state, out_path) Path
    }

    PipelineService *-- SQLAuditLogger : owns
    PipelineService *-- LLMOrchestrator : owns
    PipelineService ..> IngestionModule : validates & loads 3NF
    PipelineService ..> MLPipelineModule : trains & evaluates
    PipelineService ..> ChartsAndExportModules : renders charts & PDF
    LLMOrchestrator ..> SQLEngineModule : executes read-only SQL
    SQLEngineModule ..> SQLAuditLogger : logs queries
    SQLEngineModule ..> SQLValidationError : raises on unsafe SQL
    PredictRequest ..> MLPipelineModule : input to predict_student
    ConfirmMappingRequest ..> PipelineService : confirms mapping
    AskRequest ..> PipelineService : triggers ask
    LLMConfigRequest ..> LLMOrchestrator : updates provider
```

---

## 3. 3NF Relational Database Schema (ER Diagram)

```mermaid
erDiagram
    STUDENTS ||--|| ACADEMICS : "has (1:1)"
    STUDENTS ||--|| PLACEMENTS : "receives (1:1)"

    STUDENTS {
        INTEGER student_id PK
        TEXT gender
        TEXT workex
    }

    ACADEMICS {
        INTEGER academic_id PK
        INTEGER student_id FK
        REAL ssc_p
        TEXT ssc_b
        REAL hsc_p
        TEXT hsc_b
        TEXT hsc_s
        REAL degree_p
        TEXT degree_t
        REAL etest_p
        TEXT specialisation
        REAL mba_p
    }

    PLACEMENTS {
        INTEGER placement_id PK
        INTEGER student_id FK
        TEXT status
        REAL salary "NULL when Not Placed"
    }
```
