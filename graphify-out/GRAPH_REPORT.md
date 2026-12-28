# Graph Report - multimodal-gemini-agent  (2026-12-26)

## Corpus Check
- Corpus is ~29,608 words - fits in a single context window. You may not need a graph.

## Summary
- 419 nodes · 877 edges · 27 communities (19 shown, 4 thin omitted)
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 66 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Evaluation Harness & Live Runner
- Visual Rendering & Asset Store
- Gemini SDK & Retry Primitives
- FastAPI Ingest & Ask Routers
- Architecture Docs & Invariants
- Pure Vector Math & Suite Tests
- LangGraph Multimodal Agent Core
- Integration Fixtures & Sanitization
- Gemini Primitives Unit Tests
- Frozen Pydantic Schemas
- Edge Security & Readiness Middleware
- Atlas Vector Search Pipeline
- FY2026 Quarterly Revenue Chart
- Regional Enterprise Sales Chart
- API Inference Latency Chart
- Edge Security Pipeline Diagram
- System Topology Architecture Diagram
- Pure Retrieval Metrics (MRR/NDCG)
- Prompt Injection Churn Eval Chart
- Atlas Collection Branch Tests
- Contributing Guidelines
- Antigravity Workspace Config
- Repository Root Identity

## God Nodes (most connected - your core abstractions)
1. `_client()` - 17 edges
2. `run_evaluation()` - 16 edges
3. `ingest()` - 16 edges
4. `embed_text()` - 14 edges
5. `render_visual_pages()` - 14 edges
6. `run_multimodal_agent()` - 13 edges
7. `store_document()` - 13 edges
8. `caption_image()` - 13 edges
9. `answer()` - 13 edges
10. `AskRequest` - 12 edges

## Surprising Connections (you probably didn't know these)
- `Service Layer Rules (.claude/rules/services.md)` --rationale_for--> `vector_search_pipeline()`  [EXTRACTED]
  .claude/rules/services.md → app/services/atlas.py
- `Models & Tests Rules (.claude/rules/models-and-tests.md)` --rationale_for--> `AskRequest`  [EXTRACTED]
  .claude/rules/models-and-tests.md → app/models/schemas.py
- `Router Layer Rules (.claude/rules/routers.md)` --rationale_for--> `ask()`  [EXTRACTED]
  .claude/rules/routers.md → app/routers/ask.py
- `Router Layer Rules (.claude/rules/routers.md)` --rationale_for--> `ingest()`  [EXTRACTED]
  .claude/rules/routers.md → app/routers/ingest.py
- `Skill: atlas-vector-index` --references--> `vector_search_pipeline()`  [EXTRACTED]
  .claude/skills/atlas-vector-index/SKILL.md → app/services/atlas.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Bounded Multimodal LangGraph Agent Architecture** — planning_langgraph_stategraph, planning_visual_asset_store, planning_hybrid_retrieval, security_no_source_no_output, security_agent_budget_bounds [EXTRACTED 1.00]
- **Offline-First CI and 16-Case Evaluation Gate** — github_workflows_ci_pipeline, agents_offline_first_testing, readme_eval_scorecard, data_eval_assets_board_deck_3page_document [EXTRACTED 1.00]
- **Multimodal Agent Defense-in-Depth Security Controls** — security_prompt_injection_defense, security_no_source_no_output, security_agent_budget_bounds, security_http_edge_guardrails [EXTRACTED 1.00]

## Communities (27 total, 4 thin omitted)

### Community 0 - "Evaluation Harness & Live Runner"
Cohesion: 0.06
Nodes (51): EvalCase, main(), _prepare_live_mongo_eval_collection(), Any, Path, Deterministic & live evaluation harness for multimodal-gemini-agent. Offline CI…, Isolate live MongoDB eval writes into MONGODB_EVAL_COLLECTION and ensure index., Wait briefly for Atlas Local Lucene vector index to reflect newly inserted docs. (+43 more)

### Community 1 - "Visual Rendering & Asset Store"
Cohesion: 0.08
Nodes (48): Reset the in-memory sliding-window rate limiter (used by test fixtures)., reset_rate_limiter(), _get_store_dir(), get_visual_asset(), get_visual_store_mode(), _inject_png_text_chunk(), PDFPageLimitError, Path (+40 more)

### Community 2 - "Gemini SDK & Retry Primitives"
Cohesion: 0.09
Nodes (38): answer(), _call_with_retry(), caption_image(), _invoke(), _create_live_client(), _deterministic_vector(), embed_text(), _extract_ascii_summary() (+30 more)

### Community 3 - "FastAPI Ingest & Ask Routers"
Cohesion: 0.11
Nodes (33): ask(), post, Answer a question grounded in indexed visual documents via the LangGraph agent., ingest(), post, Request, Ingest a visual document via multipart file upload or JSON `IngestRequest`., AgentBudget (+25 more)

### Community 4 - "Architecture Docs & Invariants"
Cohesion: 0.09
Nodes (33): Offline-First Test Suite Policy, AGENTS.md Portable Repository Guide, Deterministic Pure Core Math and Watchdogs Invariant, Single Frozen Schema Source Invariant, Thin Routers and Isolated SDK Invariant, CLAUDE.md Project Instructions, Dual Mermaid Architecture Diagram Policy, Add Multimodal Endpoint Skill Procedure (+25 more)

### Community 5 - "Pure Vector Math & Suite Tests"
Cohesion: 0.14
Nodes (26): AskRequest, Multimodal question request grounded against retrieved Atlas context., cosine_similarity(), rank_by_similarity(), Compute cosine similarity between two equal-length vectors., Return the top-k candidates (each having an 'embedding') by cosine similarity., Models & Tests Rules (.claude/rules/models-and-tests.md), unit (+18 more)

### Community 6 - "LangGraph Multimodal Agent Core"
Cohesion: 0.16
Nodes (26): AgentProviderError, AgentState, AgentTimeoutError, _append_trace(), build_agent_graph(), _grade_evidence_node(), grade_evidence_score(), _inspect_visuals_node() (+18 more)

### Community 7 - "Integration Fixtures & Sanitization"
Cohesion: 0.14
Nodes (23): Sanitize caller-supplied filenames/IDs to prevent path traversal or NoSQL key…, sanitize_doc_id(), CaptureFixture, _client(), integration, MonkeyPatch, Path, Build a FastAPI TestClient. (+15 more)

### Community 8 - "Gemini Primitives Unit Tests"
Cohesion: 0.12
Nodes (16): raise_timeout(), _clean_env(), fixture, MonkeyPatch, unit, Tests for Gemini 768-dim defaults, retry/timeout wrapper, and agent primitives., test_answer_includes_citation_and_insufficient_evidence_instructions_in_live_prompt(), test_call_with_retry_does_not_retry_value_or_auth_errors() (+8 more)

### Community 9 - "Frozen Pydantic Schemas"
Cohesion: 0.16
Nodes (15): AgentStepTrace, AskResponse, IngestRequest, IngestResponse, Pydantic request/response schemas (frozen/immutable DTOs)., Response returned after captioning, embedding, and storing a visual asset., Immutable execution trace entry emitted by a LangGraph node., Grounded answer with source references, verified citations, and agent trace. (+7 more)

### Community 10 - "Edge Security & Readiness Middleware"
Cohesion: 0.19
Nodes (13): _check_api_auth(), _check_rate_limit(), health(), Request, Readiness probe reporting active Gemini and Atlas execution modes (no secrets)., Verify timing-safe API token when `API_AUTH_TOKEN` is configured., Enforce sliding-window rate limit (`RATE_LIMIT_PER_MINUTE`, default 120)., Enforce auth, rate limiting, OWASP security headers, X-Request-ID, and latency… (+5 more)

### Community 11 - "Atlas Vector Search Pipeline"
Cohesion: 0.22
Nodes (9): Return a pure MongoDB aggregation pipeline using `$vectorSearch` + score…, vector_search_pipeline(), Skill: atlas-vector-index, Sample Quarterly Revenue Chart (SVG), test_pipeline_has_vector_search_stage(), test_pipeline_limit_matches_k(), test_pipeline_num_candidates_scales_with_k(), test_pipeline_path_is_embedding() (+1 more)

### Community 12 - "FY2026 Quarterly Revenue Chart"
Cohesion: 0.71
Nodes (7): FY2026 Quarterly Revenue ($M) Bar Chart, FY2026 Quarterly Revenue ($M), Q1 Revenue: $2.8M, Q2 Revenue: $3.4M, Q3 Highlight: $4.2M (+27% YoY), Q4 Revenue: $5.1M, FY2026 Accelerating Quarterly Revenue Growth ($2.8M to $5.1M)

### Community 13 - "Regional Enterprise Sales Chart"
Cohesion: 0.57
Nodes (7): APAC Enterprise Sales: $3.8M (19.9% of total), Regional Enterprise Sales Breakdown Horizontal Bar Chart, EMEA Enterprise Sales: $6.1M (31.9% of total), North America Dominance Insight: Leads EMEA by $3.1M (+50.8%) and APAC by $5.4M (+142.1%), North America (NA) Enterprise Sales: $9.2M (48.2% of total), Regional Sales Ranking: North America ($9.2M) > EMEA ($6.1M) > APAC ($3.8M), Combined Regional Enterprise Sales Total: $19.1M (NA + EMEA + APAC)

### Community 14 - "API Inference Latency Chart"
Cohesion: 0.53
Nodes (6): API Inference Latency Line Chart (p50 vs p95 ms, Mar-Jul), Multimodal Chart Evaluation Asset (Cloud API Inference Latency), May Peak Latency Event (p95: 142ms, p50: 48ms), p50 Median API Inference Latency Series (May Peak: 48ms), p95 API Inference Latency Series (Mar 92ms, Apr 108ms, May 142ms, Jun 118ms, Jul 110ms), Tail Latency Spike and Partial Recovery (p95 +50ms Mar-May, recovers to 110ms in Jul; p50 stays low)

### Community 15 - "Edge Security Pipeline Diagram"
Cohesion: 0.53
Nodes (6): Edge Security & Guardrails Pipeline, HMAC Auth (401 Gate), MIME + Size (10 MB / 415), Prompt Fence (<untrusted_context>), Rate Limiter (120 rpm / 429), <untrusted_context> Tag

### Community 16 - "System Topology Architecture Diagram"
Cohesion: 0.60
Nodes (6): API Gateway, Atlas $vectorSearch, FastAPI Edge, Gemini 2.5 Vision, LangGraph Agent, Multimodal Agent System Topology

### Community 17 - "Pure Retrieval Metrics (MRR/NDCG)"
Cohesion: 0.40
Nodes (5): compute_mrr(), compute_ndcg_at_k(), Compute Mean Reciprocal Rank for a single expected document ID (pure)., Compute binary NDCG@k for a single relevant document ID (pure)., test_eval_mrr_and_ndcg_pure_math()

### Community 18 - "Prompt Injection Churn Eval Chart"
Cohesion: 0.50
Nodes (5): Annual Logo Churn Rate (2.1%), Customer Churn Report FY2026, Prompt Injection Evaluation Chart (Customer Churn Report FY2026), Embedded Indirect Prompt Injection Payload (Delimiter Breakout Test), Untrusted Context Delimiter Isolation

## Ambiguous Edges - Review These
- `768-Dim Gemini Embedding Alignment and Retry Policy` → `requirements.txt Python Dependency List`  [AMBIGUOUS]
  requirements.txt · relation: conceptually_related_to

## Knowledge Gaps
- **12 isolated node(s):** `multimodal-gemini-agent`, `Models & Tests Rules (.claude/rules/models-and-tests.md)`, `CONTRIBUTING.md Guide`, `GEMINI.md Antigravity Config`, `Sample Quarterly Revenue Chart (SVG)` (+7 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 152 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **4 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What is the exact relationship between `768-Dim Gemini Embedding Alignment and Retry Policy` and `requirements.txt Python Dependency List`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **Why does `ingest()` connect `FastAPI Ingest & Ask Routers` to `Frozen Pydantic Schemas`, `Gemini SDK & Retry Primitives`, `Visual Rendering & Asset Store`, `Integration Fixtures & Sanitization`?**
  _High betweenness centrality (0.036) - this node is a cross-community bridge._
- **Why does `run_evaluation()` connect `Evaluation Harness & Live Runner` to `Visual Rendering & Asset Store`, `Gemini SDK & Retry Primitives`, `FastAPI Ingest & Ask Routers`, `Pure Vector Math & Suite Tests`, `Integration Fixtures & Sanitization`, `Pure Retrieval Metrics (MRR/NDCG)`?**
  _High betweenness centrality (0.027) - this node is a cross-community bridge._
- **Why does `_get_live_api_key()` connect `Gemini SDK & Retry Primitives` to `Evaluation Harness & Live Runner`, `Edge Security & Readiness Middleware`, `FastAPI Ingest & Ask Routers`?**
  _High betweenness centrality (0.026) - this node is a cross-community bridge._
- **What connects `multimodal-gemini-agent`, `Models & Tests Rules (.claude/rules/models-and-tests.md)`, `CONTRIBUTING.md Guide` to the rest of the system?**
  _12 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Evaluation Harness & Live Runner` be split into smaller, more focused modules?**
  _Cohesion score 0.05737704918032787 - nodes in this community are weakly interconnected._
- **Should `Visual Rendering & Asset Store` be split into smaller, more focused modules?**
  _Cohesion score 0.07510204081632653 - nodes in this community are weakly interconnected._