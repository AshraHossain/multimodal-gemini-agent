# AGENTS.md — multimodal-gemini-agent

Portable agent instructions for **Antigravity (Gemini)**, **Claude Code**, and other coding agents working in this repository.

## What this project is

A FastAPI service that ingests visual documents (charts, diagrams, multi-page PDFs rendered via `pymupdf`) and answers grounded questions through a bounded **LangGraph `StateGraph`** multimodal agent combining **Google Gemini** (`google-genai`, multimodal vision + `gemini-embedding-001` at 768 dims) with **MongoDB Atlas Vector Search** (`$vectorSearch` on `vector_index`) and pure-Python BM25+RRF hybrid ranking.

When `GEMINI_API_KEY` or `MONGODB_URI` are unconfigured (or `GEMINI_MOCK=1` / `ATLAS_MOCK=1`), the service layer uses deterministic offline policies, in-memory visual asset storage, and local hybrid ranking.

## Verified Commands

```bash
make setup                                                   # uv sync (install locked dependencies)
make check                                                   # ruff lint + pytest (>=80% cov) + 16-case offline eval
make dev                                                     # uv run uvicorn app.main:app --reload
make atlas-up                                                # start local Docker mongodb-atlas-local:8.0.6
make eval-live                                               # run 16-case live Gemini (+ Atlas Local) eval
make atlas-down                                              # stop local Docker atlas-local container
uv run pytest                                                # run offline unit + integration tests (73 pass)
uv run pytest --cov=app --cov-report=term-missing            # run suite with coverage gate (94%+ coverage)
uv run pytest -m live                                        # run live Gemini/Atlas tests (requires live keys)
uv run python -m app.eval                                    # offline 16-case benchmark -> data/eval_report.json
uv run ruff check . && uv run ruff format --check app/ tests/
```

## Architecture & Layout

```text
app/
  main.py                    # FastAPI entrypoint, auth/rate-limit/OWASP middleware, /health & /readyz
  eval.py                    # 16-case golden + rewrite + adversarial eval harness (offline & --live)
  models/schemas.py          # Frozen Pydantic DTOs: Ingest*, Ask*, AgentStepTrace
  routers/ingest.py          # POST /ingest (MIME/size/page-cap guardrails, render -> caption -> embed -> store)
  routers/ask.py             # POST /ask (base64/size validation -> LangGraph agent -> 502/504 safe mapping)
  services/visual_store.py   # pymupdf PDF-to-PNG / SVG rasterization + pluggable VisualAssetStore
  services/embedding.py      # Pure cosine, BM25 lexical scoring, RRF fusion, and to_vector delegate
  services/atlas.py          # Pure $vectorSearch pipeline, ensure_vector_index, upsert, search_hybrid
  services/gemini.py         # google-genai wrapper with bounded retries/timeouts + rewrite/inspect/answer
  services/agent.py          # Bounded LangGraph StateGraph + pure grading & No-Source-No-Output watchdog
data/
  eval_assets/               # Real PNG charts, architecture diagrams, 3-page PDF, prompt-injection chart
  eval_report.json           # Offline deterministic evaluation scorecard
  eval_report_live.json      # Live Gemini (+ Atlas Local) evaluation scorecard
tests/                       # Offline unit & integration suites (73 tests) + @pytest.mark.live
PLANNING.md                  # Architecture reference, LangGraph topology, and module map
SECURITY.md                  # Threat model and security controls
TASK.md                      # Tracked backlog and completed milestones
```

## Repo-Specific Rules (Do Not Break)

1. **Single Schema Source**: All HTTP request/response shapes live in `app/models/schemas.py` with `ConfigDict(frozen=True)`. Never accept or return ad-hoc unvalidated dicts in routers.
2. **Thin Routers, Isolated SDKs**: `app/routers/` only validate HTTP/MIME/size/base64 inputs and orchestrate `app/services/` calls. Never import `google.genai`, `pymongo`, `langgraph`, or `pymupdf` inside `app/routers/`.
3. **Pure Math & Watchdogs Stay Pure**: `atlas.vector_search_pipeline`, `embedding.cosine_similarity`, `embedding.rank_by_similarity`, `embedding.lexical_bm25_rank`, `embedding.reciprocal_rank_fusion`, `agent.grade_evidence_score`, and `agent.verify_grounded_citations` must remain deterministic and side-effect-free.
4. **Offline-First Test Suite**: Default `uv run pytest` must pass 100% offline with `GEMINI_MOCK=1` and `ATLAS_MOCK=1`. Live external calls must be marked `@pytest.mark.live`.

## Scoped Rules & Repo Skills

- **Path-scoped rules**: `.agents/rules/` (mirrored to `.claude/rules/`): `routers.md`, `services.md`, `models-and-tests.md`.
- **Repo-specific skills**: `.agents/skills/` (linked to `.claude/skills/`): `add-multimodal-endpoint`, `atlas-vector-index`.
