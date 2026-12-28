# TASK.md — multimodal-gemini-agent

Priority task list. See [PLANNING.md](PLANNING.md) for architecture context and [docs/superpowers/specs/2026-12-25-langgraph-multimodal-agent-design.md](docs/superpowers/specs/2026-12-25-langgraph-multimodal-agent-design.md) for the v0.3 agent design spec.

## Completed

- [x] **Upgrade to bounded LangGraph `StateGraph` agent (`app/services/agent.py`)** — 6-node graph (`retrieve_hybrid -> grade_evidence -> rewrite_query / inspect_visuals -> synthesize_answer -> verify_citations`) with `AgentBudget` (`max_rewrites=2`, `max_visual_inspections=2`, `wall_clock_timeout_s=30.0`), graceful non-critical degradation, and deterministic **No Source, No Output** citation watchdog + abstention gate.
- [x] **Real PDF-to-PNG rendering & `VisualAssetStore` (`app/services/visual_store.py`)** — renders real multi-page PDFs at 150 DPI via `pymupdf` (`MAX_PDF_PAGES=20` DoS cap), rasterizes SVGs for live Gemini Vision, and persists visual assets in memory or SHA-256 traversal-safe disk storage (`VISUAL_STORE_DIR`).
- [x] **Pure-core hybrid retrieval & idempotent Atlas support (`app/services/embedding.py`, `app/services/atlas.py`)** — pure BM25 lexical scoring + Reciprocal Rank Fusion (RRF), upsert-by-`doc_id`, Atlas `vectorSearchScore` normalization to `[-1, 1]`, and idempotent `ensure_vector_index()`.
- [x] **Live Gemini reliability & alignment (`app/services/gemini.py`)** — unified 768-dim `gemini-embedding-001`, dropped deprecated `google-generativeai`, added bounded exponential-backoff retries (`MAX_SDK_RETRIES=3`) + timeouts, and implemented `rewrite_query()` and `inspect_visuals()`.
- [x] **Local Docker Atlas Compose profile (`docker-compose.yml`, `Makefile`)** — pinned `mongodb/mongodb-atlas-local:8.0.6` under `profiles: ["atlas-local"]` with `HEALTHCHECK` and `make atlas-up` / `make atlas-down` / `make eval-live`.
- [x] **16-case golden, rewrite, and adversarial eval harness (`app/eval.py`, `data/eval_assets/`)** — real PNG charts, architecture diagrams, 3-page PDF, and prompt-injection chart evaluated with `Recall@3`, `MRR`, `NDCG@3`, citation grounding, abstention accuracy, and `--live` mode isolated in `MONGODB_EVAL_COLLECTION`.
- [x] **Full offline test suite & security hardening** — 73 passing offline tests (94%+ coverage), timing-safe API auth, sliding-window rate limiting, OWASP headers, `502`/`504` sanitized router error mapping, Bandit `"S"` linting.
