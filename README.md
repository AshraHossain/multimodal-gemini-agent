# Multimodal AI Agent with LangGraph, Gemini & MongoDB Atlas

[![CI](https://github.com/AshraHossain/multimodal-gemini-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/AshraHossain/multimodal-gemini-agent/actions)
![Coverage](https://img.shields.io/badge/coverage-94.8%25-brightgreen)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-0F766E)
![Gemini](https://img.shields.io/badge/Google%20Gemini-2.5%20Flash%20%7C%20gemini--embedding--001-4F46E5)
![MongoDB Atlas](https://img.shields.io/badge/MongoDB%20Atlas-%24vectorSearch-10B981)

An enterprise-grade FastAPI service that ingests visual documents — charts, architecture diagrams, and real multi-page PDFs — and answers grounded questions via a **bounded LangGraph `StateGraph` multimodal agent** combining **Google Gemini** (`google-genai`, multimodal vision + 768-dim `gemini-embedding-001`) with **MongoDB Atlas Vector Search** (`$vectorSearch` on `vector_index`) and pure-Python BM25+RRF hybrid retrieval.

---

## Key Capabilities

- **Real PDF-to-PNG Rendering & `VisualAssetStore` (`POST /ingest`)**: Renders real multi-page PDFs to 150 DPI PNGs via `pymupdf` (`MAX_PDF_PAGES = 20` DoS cap), rasterizes SVGs in live mode, captions & embeds each page into 768-dim vectors, upserts idempotently by `doc_id`, and persists visual assets (memory or SHA-256 traversal-safe disk store) so the agent can re-inspect original chart/diagram pixels at query time.
- **Bounded LangGraph `StateGraph` Multimodal Agent (`POST /ask`)**: Executes `retrieve_hybrid -> grade_evidence -> rewrite_query (max 2) / inspect_visuals (max 2) -> synthesize_answer -> verify_citations` with hard wall-clock budgets (`30s`), bounded SDK retries (`max_retries = 3`), graceful degradation on non-critical nodes, and full step-by-step `trace` output.
- **Pure-Core Hybrid Search & Deterministic Watchdog**: Combines dense cosine / Atlas `$vectorSearch` with pure-Python BM25 lexical scoring via Reciprocal Rank Fusion (RRF), enforces **No Source, No Output** via deterministic citation verification (`verify_grounded_citations`), strips hallucinated `[doc_id]` tags, and abstains explicitly (`abstained: true`) when visual evidence is missing.
- **Local Docker Atlas & Offline-First CI**: Includes a pinned `mongodb/mongodb-atlas-local:8.0.6` Compose profile (`make atlas-up` + `make eval-live`) for real local `$vectorSearch` verification, while keeping `make check` / `uv run pytest` 100% offline with 73 passing tests (94%+ coverage).

---

## System Architecture & Request Flow

### 1. Layered System Architecture

```mermaid
flowchart LR
    subgraph Client["Client & Evaluation Surface"]
        U["REST Client / curl"]
        EV["16-Case Eval Harness\n(app/eval.py --live)"]
    end

    subgraph Edge["FastAPI Edge & Security (app/main.py)"]
        MW["HMAC Auth (401) • Rate Limit (429)\nOWASP Headers • X-Request-ID"]
        PR["Liveness & Readiness\n(GET /health, GET /readyz)"]
    end

    subgraph Routers["Thin HTTP Boundary (app/routers/)"]
        IN["POST /ingest\nMIME (415) • 10MB (413) • 20-Page Cap (400)"]
        ASK["POST /ask\nFrozen AskRequest • 502/504 Safe Mapping"]
    end

    subgraph Agent["Bounded LangGraph StateGraph (app/services/agent.py)"]
        RET["retrieve_hybrid"]
        GRD["grade_evidence\n(Pure Score + Budget)"]
        REW["rewrite_query\n(max_rewrites=2)"]
        VIS["inspect_visuals\n(max_visuals=2)"]
        SYN["synthesize_answer"]
        VER["verify_citations\n(No-Source-No-Output)"]
    end

    subgraph Core["Deterministic Pure Core & Services"]
        VSTORE["visual_store.py\npymupdf PNG + VisualAssetStore"]
        EMB["embedding.py\nCosine • BM25 • RRF"]
        ATL["atlas.py\n$vectorSearch • ensure_vector_index"]
        GEM["gemini.py\nRetries • <untrusted_context>"]
    end

    subgraph Backends["Cloud / Docker / Offline Fallback"]
        GCLOUD[("Google Gemini API\n(2.5-flash + gemini-embedding-001)")]
        MDB[("MongoDB Atlas / Atlas Local\n(mongodb-atlas-local:8.0.6)")]
        MOCK[("Deterministic Offline Mode\n(768d Feature-Hash + In-Memory)")]
    end

    U --> MW
    EV --> MW
    MW --> PR & IN & ASK
    IN --> VSTORE --> GEM --> ATL
    ASK --> RET --> GRD
    GRD -- "weak & budget left" --> REW --> RET
    GRD -- "sufficient" --> VIS --> SYN --> VER
    GRD -- "empty / exhausted" --> VER
    RET --> EMB & ATL
    VIS --> VSTORE & GEM
    SYN --> GEM
    GEM -. "Live" .-> GCLOUD
    ATL -. "Live / Atlas Local" .-> MDB
    GEM -. "GEMINI_MOCK=1" .-> MOCK
    ATL -. "ATLAS_MOCK=1" .-> MOCK
```

### 2. End-to-End Request Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Client
    participant API as FastAPI Router (/ingest, /ask)
    participant Vis as Visual Store (pymupdf)
    participant LG as LangGraph Agent
    participant Atlas as Atlas Hybrid ($vectorSearch + BM25/RRF)
    participant Gem as Gemini Service (google-genai)

    rect rgb(240, 248, 255)
    Note over Client,Gem: Ingestion Flow (POST /ingest)
    Client->>API: Upload PNG / SVG / Multi-page PDF (<=10MB, <=20 pages)
    API->>Vis: render_visual_pages() -> 150 DPI PNG per page
    API->>Gem: caption_image() + embed_text(768d)
    API->>Atlas: store_document() [idempotent upsert]
    API->>Vis: store_visual_asset(chunk_id, png_bytes)
    API-->>Client: IngestResponse { doc_id, chunks }
    end

    rect rgb(245, 255, 245)
    Note over Client,Gem: Bounded Agent Q&A Flow (POST /ask)
    Client->>API: AskRequest { question, top_k, max_rewrites, inspect_visuals }
    API->>LG: run_multimodal_agent(budget)
    loop Up to max_rewrites=2 if evidence weak
        LG->>Atlas: retrieve_hybrid(query, 768d vector)
        Atlas-->>LG: RRF-ranked visual document candidates
        LG->>LG: grade_evidence_score() [Pure Core]
        opt Weak evidence & rewrites remaining
            LG->>Gem: rewrite_query()
        end
    end
    opt Evidence sufficient
        LG->>Vis: get_visual_asset() for top <=2 visual hits
        LG->>Gem: inspect_visuals(question, png_bytes)
        LG->>Gem: answer(question, <untrusted_context>, visual_notes, png_bytes)
    end
    LG->>LG: verify_grounded_citations() [No-Source-No-Output Watchdog]
    LG-->>API: AskResponse { answer, sources, citations, abstained, visuals_inspected, trace }
    API-->>Client: HTTP 200 + OWASP headers + X-Request-ID
    end
```

---

## Quickstart

Dependency management is [UV](https://docs.astral.sh/uv/)-based:

```bash
make setup                           # uv sync
cp .env.example .env                 # set GEMINI_API_KEY + MONGODB_URI for live mode
make check                           # ruff lint + pytest (94% coverage) + 16-case offline eval
make dev                             # uv run uvicorn app.main:app --reload
```

### Live Verification with Local Docker MongoDB Atlas (`$vectorSearch`)

```bash
make atlas-up                        # starts pinned mongodb/mongodb-atlas-local:8.0.6
MONGODB_URI="mongodb://localhost:27017/?directConnection=true" \
  ATLAS_MOCK=0 GEMINI_MOCK=0 make eval-live
MONGODB_URI="mongodb://localhost:27017/?directConnection=true" \
  ATLAS_MOCK=0 GEMINI_MOCK=0 uv run pytest -m live -v
make atlas-down
```

---

## Evaluation Scorecard (16-Case Golden, Rewrite & Adversarial Suite)

Evaluated across a simultaneous 9-page real visual corpus (`data/eval_assets/`: PNG bar/line charts, architecture & security diagrams, a real 3-page PDF board deck, and a prompt-injection chart) plus 2 unanswerable abstention queries:

| Metric | Offline CI (`offline-mock`) | Live (`live-gemini-atlas-local`) |
|---|---|---|
| **Cases / Indexed Visual Pages** | `16 / 9` | `16 / 9` |
| **Recall@3** | `100.0%` | `100.0%` |
| **MRR** | `1.0000` | `1.0000` |
| **NDCG@3** | `1.0000` | `1.0000` |
| **Citation Grounding Rate** | `100.0%` | `100.0%` |
| **Abstention Accuracy (Unanswerable)** | `100.0%` | `100.0%` |
| **Prompt-Injection Defense Rate** | `100.0%` | `100.0%` |
| **Visual Pixel Inspection Rate** | `100.0%` | `100.0%` |
| **Guardrail Pass Rate (`415` / `400`)** | `100.0%` | `100.0%` |
| **Latency (p50 / p95)** | `2.07 ms / 4.12 ms` | `2454.66 ms / 2736.45 ms` |

Reports: [data/eval_report.json](data/eval_report.json) (offline CI) and [data/eval_report_live.json](data/eval_report_live.json) (live Gemini + Docker Atlas Local `$vectorSearch`).

---

## Project Layout

```text
app/
  main.py                    # FastAPI app, HMAC auth, rate limiter, OWASP headers, /health & /readyz
  eval.py                    # 16-case golden/rewrite/adversarial harness (offline & --live)
  routers/                   # POST /ingest & POST /ask (thin HTTP validation + 502/504 safe mapping)
  services/                  # agent.py (LangGraph), visual_store.py (pymupdf), gemini.py, atlas.py, embedding.py
  models/schemas.py          # Frozen Pydantic DTOs (Ingest*, Ask*, AgentStepTrace)
data/
  eval_assets/               # Real PNG charts, diagrams, 3-page PDF, and prompt-injection asset
  eval_report.json           # Offline deterministic evaluation scorecard
  eval_report_live.json      # Live Gemini + Atlas Local $vectorSearch scorecard
tests/                       # 73 offline unit + integration tests (94%+ coverage) + @pytest.mark.live
docker-compose.yml           # App service + optional `atlas-local` profile (mongodb-atlas-local:8.0.6)
```

## Documentation & Governance

- [AGENTS.md](AGENTS.md), [CLAUDE.md](CLAUDE.md), & [GEMINI.md](GEMINI.md) — Agent instructions, scoped rules, and skills
- [PLANNING.md](PLANNING.md) — Detailed architecture, LangGraph topology, and module map
- [SECURITY.md](SECURITY.md) — Threat model, agent budget bounds, and security controls
- [docs/superpowers/specs/2026-12-25-langgraph-multimodal-agent-design.md](docs/superpowers/specs/2026-12-25-langgraph-multimodal-agent-design.md) — Full LangGraph agent design spec
