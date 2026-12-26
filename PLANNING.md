# PLANNING.md — multimodal-gemini-agent

## What this is

An enterprise FastAPI service that ingests visual documents (charts, architecture diagrams, real multi-page PDFs rendered to PNG via `pymupdf`) and answers grounded questions via a bounded **LangGraph `StateGraph`** multimodal agent over **Google Gemini** (`google-genai`: `gemini-2.5-flash` + `gemini-embedding-001` 768-dim) and **MongoDB Atlas Vector Search** (`$vectorSearch` + pure-Python BM25/RRF hybrid fusion).

All routes (`/ingest`, `/ask`, `/health`, `/readyz`), the bounded LangGraph agent (`app/services/agent.py`), visual rendering & persistence (`app/services/visual_store.py`), hybrid retrieval (`app/services/embedding.py`, `app/services/atlas.py`), production guardrails (`401`/`413`/`415`/`429`/`502`/`504`, `MAX_PDF_PAGES=20`, `<untrusted_context>` framing, No-Source-No-Output abstention), Docker `mongodb-atlas-local` profile, and 16-case offline/live evaluation harness (`app/eval.py`) are implemented and verified.

## Architecture

```mermaid
flowchart TB
    subgraph HTTP["FastAPI HTTP Layer (app/main.py, app/routers/)"]
        MW["Middleware: HMAC Auth (401) • Rate Limit (429) • OWASP Headers • Telemetry"]
        ING["POST /ingest (app/routers/ingest.py)\nMIME Allowlist (415) • 10MB Cap (413) • 20-Page Cap (400)"]
        ASK["POST /ask (app/routers/ask.py)\nAskRequest Validation • Base64 Cap • 502/504 Mapping"]
        HLTH["GET /health & GET /readyz"]
    end

    subgraph Agent["Bounded LangGraph StateGraph (app/services/agent.py)"]
        RET["retrieve_hybrid"]
        GRD["grade_evidence\n(Pure Score + Wall-Clock Check)"]
        REW["rewrite_query\n(max_rewrites=2)"]
        VIS["inspect_visuals\n(max_visual_inspections=2)"]
        SYN["synthesize_answer"]
        VER["verify_citations\n(No-Source-No-Output Watchdog)"]
    end

    subgraph Core["Deterministic Pure Core & Visual Store"]
        REN["visual_store.py\nrender_visual_pages() (pymupdf)\nVisualAssetStore (memory/disk)"]
        SAN["gemini.sanitize_untrusted_text()"]
        EMB["embedding.py\ncosine_similarity() • lexical_bm25_rank()\nreciprocal_rank_fusion()"]
        VSP["atlas.py\nvector_search_pipeline() • ensure_vector_index()"]
    end

    subgraph Ext["Providers (Live Cloud/Docker vs. Offline Mock)"]
        GAPI[("Google Gemini API\n(2.5-flash + gemini-embedding-001 768d)")]
        MATL[("MongoDB Atlas / Atlas Local\n(mongodb-atlas-local:8.0.6 $vectorSearch)")]
        MEM[("Deterministic Offline Mode\n(768d Feature-Hash + In-Memory Store)")]
    end

    MW --> ING & ASK & HLTH
    ING --> REN --> SAN --> VSP
    ASK --> RET --> GRD
    GRD -- "weak score & rewrites left" --> REW --> RET
    GRD -- "sufficient" --> VIS --> SYN --> VER
    GRD -- "exhausted / empty / timeout" --> VER
    RET --> EMB & VSP
    VIS --> REN & GAPI
    SYN --> GAPI & MEM
    VSP --> MATL & MEM
```

### Module Responsibilities

| Module | Path | Purpose | Status |
|---|---|---|---|
| FastAPI app & middleware | `app/main.py` | Auth, rate limiter, OWASP headers, telemetry, `/health`, `/readyz` (incl. `agent_engine`, `visual_store_mode`). | Implemented |
| LangGraph multimodal agent | `app/services/agent.py` | Bounded 6-node `StateGraph`, pure `grade_evidence_score`, pure `verify_grounded_citations`, graceful degradation, budgets. | Implemented |
| Visual renderer & store | `app/services/visual_store.py` | `pymupdf` PDF-to-PNG (150 DPI, 20-page cap), SVG rasterization, traversal-safe `VisualAssetStore` (memory/disk). | Implemented |
| Hybrid math & RRF | `app/services/embedding.py` | Pure `tokenize`, `cosine_similarity`, `rank_by_similarity`, `lexical_bm25_rank`, `reciprocal_rank_fusion`. | Implemented |
| Atlas service | `app/services/atlas.py` | Pure `$vectorSearch` pipeline, score normalization, `ensure_vector_index`, idempotent upsert, `search_hybrid`. | Implemented |
| Gemini service | `app/services/gemini.py` | `google-genai` 768-dim `gemini-embedding-001`, bounded retries/timeouts, `caption_image`, `rewrite_query`, `inspect_visuals`, `answer`. | Implemented |
| Routers | `app/routers/ingest.py`, `ask.py` | Thin HTTP boundary validation and service orchestration (zero direct SDK/LangGraph imports). | Implemented |
| Schemas | `app/models/schemas.py` | Frozen Pydantic DTOs (`IngestRequest`, `IngestResponse`, `AskRequest`, `AskResponse`, `AgentStepTrace`). | Implemented |
| Evaluation harness | `app/eval.py` | 16-case golden + rewrite + adversarial/abstention benchmark (`Recall@3`, `MRR`, `NDCG@3`, offline & `--live`). | Implemented |
| Tests | `tests/` | 73 offline unit/integration tests (94%+ coverage) + `@pytest.mark.live` verification. | Implemented |
