# CLAUDE.md — Multimodal AI Agent with Gemini

Read [AGENTS.md](AGENTS.md) for the shared project overview, architecture map, verified commands, and core invariants.

## What this repo is

A Python 3.11+ FastAPI service that ingests visual documents (`POST /ingest`, `pymupdf` PDF-to-PNG rendering + `VisualAssetStore`) and answers grounded multimodal questions (`POST /ask`) via a bounded **LangGraph `StateGraph`** agent over **Google Gemini** (`google-genai`, `gemini-2.5-flash` + `gemini-embedding-001` 768-dim) and **MongoDB Atlas Vector Search** (`$vectorSearch` + pure-Python BM25/RRF hybrid fusion).

## Quick Commands

```bash
make setup            # uv sync
make check            # ruff lint + pytest (>=80% cov, 94%+) + 16-case offline eval
make atlas-up         # start pinned Docker mongodb/mongodb-atlas-local:8.0.6
make eval-live        # run 16-case live Gemini (+ Atlas Local) evaluation
make dev              # uv run uvicorn app.main:app --reload
uv run pytest -m live # live Gemini + Atlas smoke test
```

## Non-Negotiable Rules

- Keep `app/models/schemas.py` as the sole frozen Pydantic DTO source (`ConfigDict(frozen=True)`).
- Keep `app/routers/` free of `google.genai`, `pymongo`, `langgraph`, and `pymupdf` imports.
- Keep pure math (`embedding.py`, `atlas.vector_search_pipeline`, `agent.grade_evidence_score`, `agent.verify_grounded_citations`) side-effect-free and deterministic.
- Keep default `uv run pytest` 100% offline (`GEMINI_MOCK=1`, `ATLAS_MOCK=1`).
- See [PLANNING.md](PLANNING.md) for architecture and [SECURITY.md](SECURITY.md) for guardrails.
