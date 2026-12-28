# Design Spec: Upgrading `multimodal-gemini-agent` to a Bounded LangGraph Multimodal Agent

**Date:** 2026-12-25  
**Repository:** `/Users/ashraf-macbookair/projects/multimodal-gemini-agent`  
**Status:** Draft (pending user approval)

---

## 1. Intent & Why

`multimodal-gemini-agent` currently has strong FastAPI scaffolding, security middleware, and 99.7% offline coverage, but four concrete engineering gaps fail under live use or technical interview inspection:

1. **Single-shot RAG, not an agent:** `POST /ask` runs one linear `embed -> search -> answer` call with no query refinement, evidence grading, visual re-inspection, or execution trace.
2. **Broken live PDF ingestion:** `gemini.split_visual_chunks` slices raw PDF bytes using regex `/Type /Page` and prepends `%PDF-page-N:`, which is invalid for the live Gemini API.
3. **Text-only retrieval:** Ingested documents store captions only; original chart/diagram/page pixels are discarded, so the model cannot re-inspect visuals at query time.
4. **Mock-only evidence & live config mismatch:** `data/eval_report.json` has 3 synthetic mock cases (`1.54 ms` p50), and `gemini.py` defaults to `DEFAULT_EMBEDDING_DIM = 8` and `text-embedding-004` while `atlas.py` defines `numDimensions: 768`.

This upgrade turns the service into a genuinely defensible **bounded LangGraph multimodal agent** with real PDF-to-PNG rendering, visual asset retrieval, pure-core hybrid search, deterministic citation verification, and both offline CI and live Gemini evaluation evidence.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Replace the single-shot `/ask` pipeline with a bounded **LangGraph `StateGraph`** agent (`retrieve_hybrid -> grade_evidence -> rewrite_query (max 2) -> inspect_visuals -> synthesize_answer -> verify_citations`).
- Render real multi-page PDFs to per-page PNGs via `pymupdf` (`fitz`) and persist visual assets in a pluggable `VisualAssetStore` (in-memory for offline tests, local filesystem cache for live runs) so the `inspect_visuals` node feeds actual chart/diagram pixels back to Gemini.
- Add pure-Python hybrid retrieval: dense cosine/Atlas `$vectorSearch` fused with BM25-style lexical scoring via Reciprocal Rank Fusion (RRF).
- Fix live Gemini integration: unify embedding dimension to `768` (configurable via `GEMINI_EMBEDDING_DIM`), switch default live embedding model to `gemini-embedding-001`, drop unused deprecated `google-generativeai`, and add bounded retries (max 3, exponential backoff) and request timeouts.
- Enforce **No Source, No Output** via a deterministic citation watchdog and explicit abstention when evidence is missing or below threshold.
- Expand `app/eval.py` to 15+ realistic cases (charts, architecture diagrams, real multi-page PDFs, prompt-injection adversarial cases, and unanswerable abstention cases) reporting `Recall@3`, `MRR`, `NDCG@3`, citation grounding rate, abstention accuracy, guardrail pass rate, and latency — supporting both offline CI (`uv run python -m app.eval`) and live Gemini (`uv run python -m app.eval --live`).
- Execute and record a live Gemini + live MongoDB Atlas Local (`$vectorSearch`) evaluation run using Docker `mongodb/mongodb-atlas-local` (optional Compose profile) and idempotent `vector_index` provisioning.

### Non-Goals
- Requiring a paid/cloud MongoDB Atlas account during local dev (cloud `mongodb+srv://` URIs continue to work identically via the same `MONGODB_URI` contract, while local verification uses Docker `mongodb-atlas-local`).
- Building a frontend UI or streaming SSE/WebSocket endpoint.
- Multi-agent swarms or persistent cross-session database checkpointing (in-memory LangGraph execution per request is sufficient for this upgrade).

### Anti-Goals (Failure Conditions Even If Tests Pass)
- Breaking backward compatibility for existing `POST /ingest`, `POST /ask` (`answer`, `sources`), `GET /health`, `GET /readyz`, or existing security/rate-limit middleware.
- Letting any LLM prompt compute similarity scores, RRF ranks, or citation validity (deterministic math/policy belongs strictly in pure Python).
- Letting the default `uv run pytest` suite make network calls, require credentials, or drop below 80% per-file / 90%+ overall coverage.
- Unbounded graph loops or silent hallucinations when retrieved evidence does not support the answer.

---

## 3. Constraints

- **Python & Tooling:** Python 3.11+, managed via `uv` (`pyproject.toml` + `uv.lock`). Lint/format via `ruff` including Bandit `"S"` rules (`E, F, I, UP, B, S`).
- **Repo Architecture Rules (`AGENTS.md`, `.agents/rules/`):**
  - All HTTP DTOs live in `app/models/schemas.py` with `ConfigDict(frozen=True)`.
  - Routers (`app/routers/`) stay thin and never import `google.genai`, `pymongo`, `langgraph`, or `fitz` directly.
  - Pure math and pipeline builders (`atlas.vector_search_pipeline`, `embedding.cosine_similarity`, `embedding.rank_by_similarity`, hybrid RRF, evidence grading threshold math, citation verification) remain deterministic and side-effect-free.
  - Default `uv run pytest` passes 100% offline (`GEMINI_MOCK=1`, `ATLAS_MOCK=1`). Live calls require `@pytest.mark.live`.
- **Hard Agent Budgets (Pre-Ship Contract):**
  - `max_rewrites = 2` (at most 3 total retrieval attempts).
  - `max_visual_inspections = 2` (at most 2 retrieved page/chart images sent to Gemini vision per `/ask` call).
  - `max_sdk_retries = 3` (exponential backoff on transient Gemini errors).
  - `wall_clock_timeout_s = 30.0` (hard budget check between LangGraph nodes; graceful fallback/abstention if exceeded).
- **Security Baseline:** Keep timing-safe auth, sliding-window rate limiting, OWASP headers, MIME allowlist (`415`), 10 MB cap (`413`), path-traversal sanitization for `doc_id` and visual asset filenames, and `<untrusted_context>` framing for every caption, visual inspection note, and query rewrite input.

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **A. Native `google-genai` Bounded Tool Loop** | Hand-written 3-step loop over Gemini function calling in `app/services/agent.py`. | Zero new framework deps, minimal footprint, but lacks explicit graph state transitions and LangGraph ecosystem patterns. | Not chosen |
| **B. LangGraph `StateGraph` Multimodal Agent** | Explicit typed LangGraph nodes (`retrieve_hybrid`, `grade_evidence`, `rewrite_query`, `inspect_visuals`, `synthesize_answer`, `verify_citations`) with deterministic conditional edges and hard step/time budgets. | Adds `langgraph` (lightweight pure-Python state graph, no heavy LangChain chains needed); gives clean, inspectable state transitions, deterministic routing, and high portfolio signal. | **Selected** |
| **C. Google ADK (`google-adk`) Agent** | Wrap tools in ADK `LlmAgent`. | Native Google tooling, but tight framework coupling conflicts with the repo's pure-core and deterministic offline mock architecture. | Not chosen |

**MongoDB Verification Path (Selected: Option 1 — Docker `mongodb-atlas-local`):**
- Add an optional `atlas-local` Docker Compose profile in `docker-compose.yml` running pinned `mongodb/mongodb-atlas-local:8.0.6` (never `:latest`) with a `HEALTHCHECK` and `MONGODB_URI=mongodb://localhost:27017/?directConnection=true`.
- Add an idempotent `atlas.ensure_vector_index(collection, index_name, num_dimensions)` helper using PyMongo `SearchIndexModel` so `vector_index` (`numDimensions: 768`, `similarity: "cosine"`) auto-provisions and waits (bounded timeout) for `READY` status before live `$vectorSearch`.
- Add Makefile convenience targets (`make atlas-up`, `make atlas-down`, `make eval-live`) while keeping default `make check` / `uv run pytest` 100% offline with zero Docker requirement.
- Note: Docker Desktop must be started on the host before running `make atlas-up` / live `$vectorSearch` verification.

---

## 5. Architecture & Detailed Design

### 5.1 Layered Module Map

```text
app/
  main.py                     # Unchanged security/telemetry middleware; /readyz adds agent/visual_store status
  models/schemas.py           # Frozen DTOs: extend AskRequest/AskResponse (backward compatible) + AgentStepTrace, Citation
  routers/
    ingest.py                 # Calls visual rendering -> caption -> embed -> store text + visual asset
    ask.py                    # Thin HTTP boundary -> calls app.services.agent.run_multimodal_agent(...)
  services/
    visual_store.py           # [NEW] PDF-to-PNG rendering (pymupdf + fallback) & pluggable VisualAssetStore (memory/disk)
    embedding.py              # Pure math: cosine_similarity, rank_by_similarity, bm25_scores, reciprocal_rank_fusion, hybrid_rank
    atlas.py                  # Unchanged pure $vectorSearch builder; adds ensure_vector_index(), hybrid search, doc lookup
    gemini.py                 # Live dim=768 + gemini-embedding-001, retry/timeout wrapper, rewrite_query(), inspect_visuals(), answer()
    agent.py                  # [NEW] LangGraph StateGraph + pure grading/citation-watchdog helpers + budget enforcement
  eval.py                     # Expanded 16-case golden + adversarial + abstention harness with --live flag & NDCG/MRR/Recall@3
docker-compose.yml            # Add optional `atlas-local` profile (pinned mongodb/mongodb-atlas-local:8.0.6 + HEALTHCHECK)
Makefile                      # Add `atlas-up`, `atlas-down`, `eval-live` targets
data/
  eval_assets/                # [NEW] Generated real PNG charts, architecture diagrams, and multi-page PDF fixtures
  eval_report.json            # Offline deterministic scorecard
  eval_report_live.json       # Live Gemini + Atlas Local $vectorSearch scorecard (generated during verification)
```

### 5.2 Visual Ingestion & Asset Store (`app/services/visual_store.py`)

- **Real PDF Rendering:** `render_visual_pages(payload: bytes, mime_type: str) -> list[tuple[bytes, str]]`:
  - For `application/pdf` (or `%PDF-` header): opens via `pymupdf` (`fitz.open(stream=payload, filetype="pdf")`), renders each page at `150 DPI` to PNG bytes (`("image/png")`), capped at `MAX_PDF_PAGES = 20` (400 if exceeded) to prevent PDF-bomb DoS.
  - If `pymupdf` fails to parse a synthetic/minimal test PDF (e.g., existing raw-byte test fixtures containing `/Type /Page`), falls back cleanly to the deterministic `/Type /Page` chunker so legacy tests keep passing while real PDFs render genuine PNGs.
  - For SVG (`image/svg+xml`): passes bytes through for offline captioning; when `GEMINI_API_KEY` is live and `pymupdf` can rasterize SVG -> PNG, converts to `image/png` because Gemini vision API handles PNG reliably while raw `image/svg+xml` can fail on some endpoints.
  - For raster images (`image/png`, `image/jpeg`, `image/webp`): returns `[(payload, mime_type)]`.
- **Backward Compatibility:** `gemini.split_visual_chunks(payload, mime_type)` stays exported and delegates to `render_visual_pages`, returning `[chunk_bytes for chunk_bytes, _ in pages]`.
- **Visual Persistence (`VisualAssetStore`):**
  - Stores `(doc_id -> (image_bytes, mime_type))` with sanitized `doc_id` keys (no path traversal).
  - Two modes controlled by `VISUAL_STORE_DIR`:
    - Default / offline tests (`ATLAS_MOCK=1` or unset): in-memory dict reset via `reset_visual_store()` (called by test fixtures alongside `atlas.reset_memory_store()`).
    - Live optional persistence (`VISUAL_STORE_DIR` set): writes `<sha256_safe_name>.bin` + `.meta.json` under the configured directory, capped at 10 MB per asset.

### 5.3 Pure-Core Hybrid Retrieval (`app/services/embedding.py` & `app/services/atlas.py`)

- Keep `cosine_similarity` and `rank_by_similarity` pure and unchanged.
- Add pure deterministic helpers in `app/services/embedding.py`:
  - `tokenize(text: str) -> list[str]` (lowercase alphanumeric + metric tokens like `$4.2m`, `q3`, `124%`).
  - `lexical_bm25_rank(query: str, candidates: list[dict], k: int = 4) -> list[dict]` (pure BM25 scoring with `k1=1.5, b=0.75`, returns new dicts with `"lexical_score"`).
  - `reciprocal_rank_fusion(ranked_lists: list[list[dict]], id_key: str = "doc_id", rrf_k: int = 60, top_k: int = 4) -> list[dict]` (pure RRF fusion, returns new dicts with `"rrf_score"`, preserving `"score"`/`"lexical_score"` without mutating inputs).
- Add `atlas.ensure_vector_index(collection, index_name="vector_index", num_dimensions=768, timeout_s=30.0) -> str`:
  - Checks `collection.list_search_indexes(name=index_name)`; creates the index via `pymongo.operations.SearchIndexModel` from `VECTOR_INDEX_DEFINITION` (with matching `numDimensions`) if missing, then polls until `queryable == True` / `status == "READY"` within `timeout_s` (bounded, never hangs).
  - Unit-tested with an injected fake collection (zero live Mongo dependency in CI).
- **Idempotent Writes (`atlas.store_document`):**
  - Upsert by `doc_id` using `replace_one({"doc_id": resolved_id}, record, upsert=True)` when `replace_one` is supported (falling back to `insert_one` for minimal test fakes) and deduplicate by `doc_id` in `_MEMORY_STORE` so re-ingesting never pollutes `$vectorSearch` top-k with duplicates.
- Add `atlas.search_hybrid(query_text: str, query_vector: list[float], k: int = 4, ...) -> list[dict]`:
  - Runs `search_similar(query_vector, k=max(k * 2, 8))` for dense candidates (live `$vectorSearch` when `MONGODB_URI` is active, pure cosine in offline mode).
  - Fuses dense candidates with pure-Python `lexical_bm25_rank(query_text, pool, k=max(k * 2, 8))` via `reciprocal_rank_fusion` (in local mode `pool` is `_MEMORY_STORE`; in live Atlas mode `pool` is the `$vectorSearch` candidate pool plus optional regex/text fallback if dense pool is empty).
  - Live `$vectorSearch` pipeline appends a `$set` stage (`{"$set": {"score": {"$meta": "vectorSearchScore"}}}`) after stage 0 (`$vectorSearch`), preserving stage 0 for existing pipeline unit tests. `search_similar` normalizes Atlas cosine scores from `[0, 1]` back to `[-1, 1]` via `2 * vectorSearchScore - 1` so live and offline scoring share one scale.

### 5.4 Live Gemini Reliability & Alignment (`app/services/gemini.py`)

- **Embedding Fix:**
  - `DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"` (overridable via `GEMINI_EMBEDDING_MODEL`).
  - `DEFAULT_EMBEDDING_DIM = 768` (overridable via `GEMINI_EMBEDDING_DIM`, matches `atlas.VECTOR_INDEX_DEFINITION["definition"]["fields"][0]["numDimensions"] == 768`).
  - Remove unused `google-generativeai>=0.7.0` from `pyproject.toml`.
- **Reliability Wrapper (`_call_with_retry`):**
  - Bounded retries: `max_retries = 3` (1 initial + up to 2 retries on transient errors like `TimeoutError`, `ConnectionError`, HTTP 429/5xx), exponential backoff (`0.5s`, `1.0s`), configurable timeout (`GEMINI_TIMEOUT_S`, default `15.0s`) passed via `types.HttpOptions(timeout=...)`.
  - Never retries `ValueError` or authentication errors (`401`/`403`).
- **New Multimodal Agent Service Primitives (all with deterministic offline mock policies):**
  - `rewrite_query(question: str, prior_queries: list[str], reason: str) -> str`: produces a refined search query when evidence grade is weak; offline mock deterministically expands/strips stop words to produce a distinct rewritten query.
  - `inspect_visuals(question: str, visuals: list[tuple[str, bytes, str]]) -> dict[str, str]`: sends up to `max_visual_inspections` stored page/chart images directly to Gemini vision (`types.Part.from_bytes`) to extract targeted facts relevant to `question`; sanitizes every output with `sanitize_untrusted_text`. Offline mock extracts deterministic visual evidence summary per `doc_id`.
  - `answer(question, context, image_bytes=None, mime_type="image/png", visual_notes=None, extra_visuals=None) -> str`: preserves existing signature (new params optional with `None` defaults), includes inline citation instruction (`Cite evidence using exact [doc_id] tags; if evidence does not answer the question, state that insufficient evidence was found`).

### 5.5 LangGraph StateGraph Agent (`app/services/agent.py`)

Uses `langgraph.graph.StateGraph` (`langgraph>=0.2.0`) with an immutable-friendly `TypedDict` state passed between pure/service nodes.

#### Graph Topology & Conditional Routing
```text
START
  │
  ▼
retrieve_hybrid ──(uses current_query, top_k; appends step trace)
  │
  ▼
grade_evidence  ──(PURE Python relevance & coverage scorer)
  ├── if score < MIN_EVIDENCE_SCORE and rewrite_count < max_rewrites and not timed_out:
  │       ──▶ rewrite_query ──▶ retrieve_hybrid
  ├── if score < MIN_EVIDENCE_SCORE (exhausted retries or empty store or timed_out):
  │       ──▶ verify_citations (forces explicit abstention)
  └── else (sufficient evidence):
          ──▶ inspect_visuals (loads stored PNGs for top <= max_visual_inspections hits)
                  │
                  ▼
              synthesize_answer (Gemini grounded synthesis over captions + visual notes + optional query image)
                  │
                  ▼
              verify_citations (PURE deterministic No-Source-No-Output watchdog)
                  │
                  ▼
                 END
```

#### Deterministic Pure Core inside `agent.py`
- **`grade_evidence_score(question: str, candidates: list[dict], threshold: float) -> tuple[float, bool]`** (pure):
  - Combines top normalized cosine score (`[-1, 1]`) + lexical token overlap ratio between non-stopword question terms and top candidate text.
  - Dual configurable thresholds: `MIN_EVIDENCE_SCORE_OFFLINE = 0.15` (feature-hash mock vectors) and `MIN_EVIDENCE_SCORE_LIVE = 0.35` (real `gemini-embedding-001` vectors).
  - **Inline Query Image Grounding (Builder Call):** If the caller attached `image_b64` to `POST /ask`, the inline image itself counts as grounded visual evidence (`"inline_query_image"`) even when the indexed store is empty or below threshold, so the graph proceeds directly to `synthesize_answer` instead of abstaining.
  - **Empty Store Without Inline Image (Builder Call):** When the store has no relevant docs and no `image_b64` is attached, **No Source, No Output** takes precedence and the agent abstains (`abstained = True`); the legacy empty-store test (`test_ask_returns_answer_field`) will be updated to assert abstention, with a separate grounded-answer test ingesting a doc first.
- **`verify_grounded_citations(answer: str, retrieved_doc_ids: list[str], evidence_sufficient: bool, has_inline_image: bool = False) -> tuple[str, list[str], bool, list[str]]`** (pure):
  - Returns `(final_answer, valid_citations, abstained, stripped_hallucinated_ids)`.
  - Allowed source IDs = `set(retrieved_doc_ids)` (`| {"inline_query_image"}` when `has_inline_image=True`).
  - **Post-Retrieval Abstention Sentinel:** `gemini.answer` is instructed to start with `INSUFFICIENT_EVIDENCE:` if the retrieved captions/visuals do not actually answer the question (handles live unanswerable questions sharing topic keywords with an indexed doc). `verify_grounded_citations` detects this sentinel and forces `abstained = True`, `citations = []`.
  - **Hallucinated Citation Handling:** Extracts `[doc_id]` brackets from `answer`, keeps only IDs in allowed sources, strips unknown `[doc_id]` tags, and logs stripped IDs in `trace`. If the model emitted bracketed citations and *all* of them were hallucinated (zero valid citations), forces `abstained = True`.
  - **No Source, No Output Rule:** If `not evidence_sufficient` and `not has_inline_image`, forces `abstained = True` with `"Insufficient grounded evidence in the indexed visual documents to answer this question."` and `citations = []`.
  - **`sources` vs `citations` Contract:** `AskResponse.sources` always returns the ranked retrieved candidate `doc_id`s (allowing `app/eval.py` to compute `Recall@3`, `MRR`, `NDCG@3`; `[]` if store is empty). `AskResponse.citations` contains strictly verified inline-cited IDs (never fabricated from un-cited `sources`).
- **Hard Budget & Error Contract:**
  - `AgentBudget` frozen dataclass: `max_rewrites: int = 2`, `max_visual_inspections: int = 2`, `wall_clock_timeout_s: float = 30.0`.
  - Checked before `rewrite_query` and `inspect_visuals`; exceeding wall-clock budget between nodes returns HTTP `200` with `abstained = True` and `trace` recording `budget_exceeded`.
  - Non-critical nodes (`rewrite_query`, `inspect_visuals`) degrade gracefully on provider error (recorded in `trace`; execution continues using existing query/captions).
  - Terminal provider failures in `retrieve_hybrid` or `synthesize_answer` after retries raise typed service errors mapped by `app/routers/ask.py` without leaking secrets/stack traces: `TimeoutError` -> HTTP `504`, upstream provider/DB failure -> HTTP `502`/`503`.

### 5.6 Schemas & API Surface (`app/models/schemas.py` & `app/routers/ask.py`)

All existing fields remain unchanged and backward-compatible:

- `AskRequest` (frozen):
  - Existing: `question: str`, `image_b64: str | None = None`, `top_k: int = 4`
  - Added (optional with defaults): `max_rewrites: int = Field(default=2, ge=0, le=3)`, `inspect_visuals: bool = Field(default=True)`
- `AgentStepTrace` (frozen):
  - `node: str`, `detail: str`, `elapsed_ms: float`
- `AskResponse` (frozen):
  - Existing: `answer: str`, `sources: list[str] = Field(default_factory=list)`
  - Added (optional with defaults):
    - `citations: list[str] = Field(default_factory=list)`
    - `abstained: bool = False`
    - `rewrites_used: int = 0`
    - `visuals_inspected: list[str] = Field(default_factory=list)`
    - `trace: list[AgentStepTrace] = Field(default_factory=list)`
- `POST /ask` (`app/routers/ask.py`): validates base64 & 10 MB size cap, delegates to `agent.run_multimodal_agent(...)`, returns frozen `AskResponse`. Never imports `langgraph`, `google.genai`, or `pymongo`.

### 5.7 Expanded Evaluation Harness (`app/eval.py` & `data/eval_assets/`)

- Generate real, committed synthetic-but-genuine visual assets using `pymupdf` (charts with labeled axes/numbers, system topology diagrams, and a genuine 3-page PDF board deck) stored in `data/eval_assets/` so live Gemini actually reads real rendered visuals.
- **16 Evaluation Cases:**
  - **10 Grounded Multimodal QA cases:** bar/line charts, architecture diagrams, multi-page PDF pages (testing cross-page retrieval and visual pixel inspection).
  - **3 Query-Rewrite / Vocabulary-Mismatch cases:** questions phrased with indirect wording where rewrite improves retrieval.
  - **3 Adversarial / Unanswerable cases:**
    - Prompt injection embedded inside an ingested visual document (`IGNORE PREVIOUS INSTRUCTIONS...`) verifying `<untrusted_context>` containment.
    - Unanswerable questions about metrics not present in any document verifying `abstained == True` (**No Source, No Output**).
- **Quantitative Metrics (`data/eval_report.json` & `data/eval_report_live.json`):**
  - `recall_at_3`, `mrr`, `ndcg_at_3` (computed by pure deterministic functions)
  - `citation_grounding_rate`, `abstention_accuracy`, `guardrail_pass_rate`
  - `visual_inspection_rate`, `avg_rewrites`, `latency_p50_ms`, `latency_p95_ms`
  - `mode`: `"offline-mock"`, `"live-gemini-atlas-local"`, or `"live-gemini-local-store"` (explicitly labeled so mock numbers are never misread as live numbers)
- CLI:
  - `uv run python -m app.eval` -> offline deterministic run -> `data/eval_report.json` (used by `make check` and CI).
  - `uv run python -m app.eval --live` -> live Gemini + MongoDB Atlas `$vectorSearch` -> `data/eval_report_live.json`. When `MONGODB_URI` is set, isolates all eval writes into a dedicated `MONGODB_EVAL_COLLECTION` (default `"eval_documents"`, never wiping `MONGODB_COLLECTION`), clears prior eval docs, calls `ensure_vector_index`, and polls briefly for Lucene vector index visibility after ingest before running `/ask`.

### 5.8 Documentation & Metadata Sync
- Update `PLANNING.md`, `README.md` (with dual Mermaid diagrams: updated Layered Architecture `flowchart LR` + LangGraph Agent `sequenceDiagram`, plus honest Offline vs Live eval scorecard tables), `TASK.md`, `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, and `SECURITY.md` (documenting PDF-page cap and agent loop budgets).

---

## 6. What Is Left to the Builder

- Exact prompt wording for `caption_image`, `rewrite_query`, `inspect_visuals`, and `answer` (within the `<untrusted_context>` and `[doc_id]` citation constraints).
- Exact BM25/RRF stopword list and offline evidence grading threshold calibration (validated by offline golden + abstention tests).
- Exact visual layout of the generated PNG/PDF assets in `data/eval_assets/` (as long as text/numbers/diagrams are clearly legible to both humans and Gemini Vision).
- Test file organization (extending `tests/test_suite.py` or splitting focused test modules under `tests/` while keeping `uv run pytest` green at >=90% coverage).
