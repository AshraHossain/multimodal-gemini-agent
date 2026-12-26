"""Bounded LangGraph StateGraph multimodal agent and deterministic verification core."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.models.schemas import AgentStepTrace, AskResponse
from app.services import atlas, embedding, gemini, visual_store

MIN_EVIDENCE_SCORE_OFFLINE: float = 0.25
MIN_EVIDENCE_SCORE_LIVE: float = 0.35
ABSTENTION_MESSAGE: str = (
    "Insufficient grounded evidence in the indexed visual documents to answer this question."
)

_CITATION_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9._#/-]{0,127})\]")
_IGNORED_BRACKET_TAGS: frozenset[str] = frozenset({"REDACTED_TAG"})
_GRADE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "our",
        "summarize",
        "tell",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


@dataclass(frozen=True)
class AgentBudget:
    """Hard execution bounds enforced across LangGraph state transitions."""

    max_rewrites: int = 2
    max_visual_inspections: int = 2
    wall_clock_timeout_s: float = 30.0


class AgentProviderError(RuntimeError):
    """Raised when a terminal upstream AI or vector store call fails after retries."""


class AgentTimeoutError(TimeoutError):
    """Raised when a terminal upstream AI or vector store call times out."""


class AgentState(TypedDict, total=False):
    """Typed state flowing between LangGraph nodes."""

    question: str
    current_query: str
    prior_queries: list[str]
    top_k: int
    image_bytes: bytes | None
    mime_type: str
    has_inline_image: bool
    inspect_visuals_enabled: bool
    max_rewrites: int
    max_visual_inspections: int
    wall_clock_timeout_s: float
    started_at: float
    evidence_threshold: float
    candidates: list[dict[str, Any]]
    retrieved_doc_ids: list[str]
    evidence_score: float
    evidence_sufficient: bool
    budget_exceeded: bool
    rewrite_count: int
    visual_notes: dict[str, str]
    visuals_inspected: list[str]
    extra_visuals: list[tuple[str, bytes, str]]
    draft_answer: str
    final_answer: str
    citations: list[str]
    abstained: bool
    trace: list[dict[str, Any]]


def grade_evidence_score(
    question: str,
    candidates: list[dict[str, Any]],
    threshold: float = MIN_EVIDENCE_SCORE_OFFLINE,
) -> tuple[float, bool]:
    """Deterministically grade retrieval relevance combining cosine score and lexical overlap."""
    if not candidates:
        return (0.0, False)

    q_terms = {tok for tok in embedding.tokenize(question) if tok not in _GRADE_STOPWORDS}
    top_dense = max(0.0, min(1.0, float(candidates[0].get("score", 0.0))))

    if not q_terms:
        score = round(top_dense, 4)
        return (score, score >= threshold)

    best_overlap = 0.0
    for cand in candidates[:2]:
        haystack = f"{cand.get('doc_id', '')} {cand.get('text', '')}"
        cand_terms = set(embedding.tokenize(haystack))
        overlap = len(q_terms & cand_terms) / len(q_terms)
        if overlap > best_overlap:
            best_overlap = overlap

    combined = round((0.5 * top_dense) + (0.5 * best_overlap), 4)
    return (combined, combined >= threshold)


def verify_grounded_citations(
    answer: str,
    retrieved_doc_ids: list[str],
    evidence_sufficient: bool,
    has_inline_image: bool = False,
) -> tuple[str, list[str], bool, list[str]]:
    """Enforce No-Source-No-Output, strip hallucinated tags, and detect abstention sentinels."""
    if not evidence_sufficient and not has_inline_image:
        return (ABSTENTION_MESSAGE, [], True, [])

    stripped_text = answer.strip()
    if stripped_text.lower().startswith("insufficient_evidence:"):
        return (ABSTENTION_MESSAGE, [], True, [])

    allowed: set[str] = set(retrieved_doc_ids)
    if has_inline_image:
        allowed.add("inline_query_image")

    raw_tags = [
        m.group(1)
        for m in _CITATION_RE.finditer(stripped_text)
        if m.group(1) not in _IGNORED_BRACKET_TAGS
    ]
    valid: list[str] = []
    hallucinated: list[str] = []
    for tag in raw_tags:
        if tag in allowed:
            if tag not in valid:
                valid.append(tag)
        elif tag not in hallucinated:
            hallucinated.append(tag)

    cleaned = stripped_text
    for bad in hallucinated:
        cleaned = cleaned.replace(f"[{bad}]", "")
    cleaned = re.sub(r"\s{2,}", " ", cleaned).replace(" .", ".").strip()

    if raw_tags and not valid:
        return (ABSTENTION_MESSAGE, [], True, hallucinated)

    return (cleaned or ABSTENTION_MESSAGE, valid, not bool(cleaned), hallucinated)


def _append_trace(
    state: AgentState,
    node: str,
    detail: str,
    t0: float,
) -> list[dict[str, Any]]:
    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
    entry = {"node": node, "detail": detail[:512], "elapsed_ms": max(0.0, elapsed)}
    return [*state.get("trace", []), entry]


def _retrieve_hybrid_node(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    query = state["current_query"]
    top_k = state["top_k"]
    try:
        query_vector = embedding.to_vector(query)
        candidates = atlas.search_hybrid(query, query_vector, k=top_k)
    except TimeoutError as exc:
        raise AgentTimeoutError("Retrieval timed out") from exc
    except Exception as exc:
        raise AgentProviderError("Retrieval backend failed") from exc

    doc_ids = [
        str(c.get("doc_id", c.get("id", ""))) for c in candidates if c.get("doc_id") or c.get("id")
    ]
    return {
        "candidates": candidates,
        "retrieved_doc_ids": doc_ids,
        "trace": _append_trace(
            state, "retrieve_hybrid", f"query='{query[:80]}' hits={len(doc_ids)}", t0
        ),
    }


def _grade_evidence_node(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    elapsed_wall = time.monotonic() - state["started_at"]
    if elapsed_wall >= state["wall_clock_timeout_s"]:
        return {
            "evidence_score": 0.0,
            "evidence_sufficient": False,
            "budget_exceeded": True,
            "trace": _append_trace(
                state,
                "grade_evidence",
                f"budget_exceeded elapsed={elapsed_wall:.2f}s",
                t0,
            ),
        }

    threshold = state["evidence_threshold"]
    candidates = state.get("candidates", [])
    s_orig, ok_orig = grade_evidence_score(state["question"], candidates, threshold=threshold)
    s_curr, ok_curr = grade_evidence_score(state["current_query"], candidates, threshold=threshold)
    best_score = max(s_orig, s_curr)
    sufficient = ok_orig or ok_curr
    return {
        "evidence_score": best_score,
        "evidence_sufficient": sufficient,
        "budget_exceeded": False,
        "trace": _append_trace(
            state,
            "grade_evidence",
            f"score={best_score:.3f} threshold={threshold:.2f} sufficient={sufficient}",
            t0,
        ),
    }


def _rewrite_query_node(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    prior = list(state.get("prior_queries", [state["question"]]))
    rewrite_count = state.get("rewrite_count", 0) + 1
    try:
        rewritten = gemini.rewrite_query(
            state["question"],
            prior_queries=prior,
            reason=f"score={state.get('evidence_score', 0.0):.3f}",
        )
        detail = f"rewrite#{rewrite_count}='{rewritten[:80]}'"
    except Exception:
        rewritten = f"{state['question']} metrics {rewrite_count}"
        detail = f"rewrite#{rewrite_count} degraded_fallback"
    return {
        "current_query": rewritten,
        "prior_queries": [*prior, rewritten],
        "rewrite_count": rewrite_count,
        "trace": _append_trace(state, "rewrite_query", detail, t0),
    }


def _inspect_visuals_node(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    if not state.get("inspect_visuals_enabled", True):
        return {
            "visual_notes": {},
            "visuals_inspected": [],
            "extra_visuals": [],
            "trace": _append_trace(state, "inspect_visuals", "disabled", t0),
        }

    max_vis = state.get("max_visual_inspections", 2)
    visuals_to_check: list[tuple[str, bytes, str]] = []
    for doc_id in state.get("retrieved_doc_ids", []):
        if len(visuals_to_check) >= max_vis:
            break
        asset = visual_store.get_visual_asset(doc_id)
        if asset is not None:
            visuals_to_check.append((doc_id, asset[0], asset[1]))

    if not visuals_to_check:
        return {
            "visual_notes": {},
            "visuals_inspected": [],
            "extra_visuals": [],
            "trace": _append_trace(state, "inspect_visuals", "no_stored_visuals", t0),
        }

    try:
        notes = gemini.inspect_visuals(state["question"], visuals_to_check)
        inspected_ids = list(notes.keys())
        detail = f"inspected={inspected_ids}"
    except Exception:
        notes = {}
        inspected_ids = []
        visuals_to_check = []
        detail = "degraded_to_captions_only"

    return {
        "visual_notes": notes,
        "visuals_inspected": inspected_ids,
        "extra_visuals": visuals_to_check,
        "trace": _append_trace(state, "inspect_visuals", detail, t0),
    }


def _synthesize_answer_node(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    candidates = state.get("candidates", [])
    context_chunks = [
        f"[{c.get('doc_id', c.get('id', 'doc'))}] {c.get('text', '')}"
        for c in candidates
        if c.get("text")
    ]
    source_ids = list(state.get("retrieved_doc_ids", []))
    try:
        draft = gemini.answer(
            question=state["question"],
            context=context_chunks,
            image_bytes=state.get("image_bytes"),
            mime_type=state.get("mime_type", "image/png"),
            visual_notes=state.get("visual_notes"),
            extra_visuals=state.get("extra_visuals"),
            source_ids=source_ids,
        )
    except TimeoutError as exc:
        raise AgentTimeoutError("Answer synthesis timed out") from exc
    except Exception as exc:
        raise AgentProviderError("Answer synthesis failed") from exc

    return {
        "draft_answer": draft,
        "trace": _append_trace(state, "synthesize_answer", f"chars={len(draft)}", t0),
    }


def _verify_citations_node(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    if state.get("budget_exceeded", False):
        return {
            "final_answer": ABSTENTION_MESSAGE,
            "citations": [],
            "abstained": True,
            "trace": _append_trace(state, "verify_citations", "abstained=True budget_exceeded", t0),
        }

    final_ans, citations, abstained, stripped = verify_grounded_citations(
        answer=state.get("draft_answer", ""),
        retrieved_doc_ids=state.get("retrieved_doc_ids", []),
        evidence_sufficient=state.get("evidence_sufficient", False),
        has_inline_image=state.get("has_inline_image", False),
    )
    detail = f"abstained={abstained} citations={len(citations)}"
    if stripped:
        detail += f" hallucinated_citations_stripped={stripped}"
    return {
        "final_answer": final_ans,
        "citations": citations,
        "abstained": abstained,
        "trace": _append_trace(state, "verify_citations", detail, t0),
    }


def _route_after_grade(state: AgentState) -> str:
    if state.get("budget_exceeded", False):
        return "verify_citations"
    if state.get("evidence_sufficient", False):
        return "inspect_visuals"
    if state.get("has_inline_image", False):
        return "synthesize_answer"
    if state.get("candidates") and state.get("rewrite_count", 0) < state.get("max_rewrites", 2):
        return "rewrite_query"
    return "verify_citations"


def build_agent_graph() -> Any:
    """Compile and return the bounded LangGraph StateGraph for multimodal Q&A."""
    builder: StateGraph[AgentState] = StateGraph(AgentState)
    builder.add_node("retrieve_hybrid", _retrieve_hybrid_node)
    builder.add_node("grade_evidence", _grade_evidence_node)
    builder.add_node("rewrite_query", _rewrite_query_node)
    builder.add_node("inspect_visuals", _inspect_visuals_node)
    builder.add_node("synthesize_answer", _synthesize_answer_node)
    builder.add_node("verify_citations", _verify_citations_node)

    builder.add_edge(START, "retrieve_hybrid")
    builder.add_edge("retrieve_hybrid", "grade_evidence")
    builder.add_conditional_edges(
        "grade_evidence",
        _route_after_grade,
        {
            "inspect_visuals": "inspect_visuals",
            "synthesize_answer": "synthesize_answer",
            "rewrite_query": "rewrite_query",
            "verify_citations": "verify_citations",
        },
    )
    builder.add_edge("rewrite_query", "retrieve_hybrid")
    builder.add_edge("inspect_visuals", "synthesize_answer")
    builder.add_edge("synthesize_answer", "verify_citations")
    builder.add_edge("verify_citations", END)
    return builder.compile()


_COMPILED_GRAPH = build_agent_graph()


def run_multimodal_agent(
    question: str,
    top_k: int = 4,
    image_bytes: bytes | None = None,
    mime_type: str = "image/png",
    budget: AgentBudget | None = None,
    inspect_visuals: bool = True,
) -> AskResponse:
    """Execute the bounded LangGraph multimodal agent and return a frozen AskResponse."""
    resolved_budget = budget or AgentBudget()
    is_live = gemini._get_live_api_key() is not None
    threshold = MIN_EVIDENCE_SCORE_LIVE if is_live else MIN_EVIDENCE_SCORE_OFFLINE

    initial_state: AgentState = {
        "question": question,
        "current_query": question,
        "prior_queries": [question],
        "top_k": top_k,
        "image_bytes": image_bytes or None,
        "mime_type": mime_type,
        "has_inline_image": bool(image_bytes),
        "inspect_visuals_enabled": inspect_visuals,
        "max_rewrites": resolved_budget.max_rewrites,
        "max_visual_inspections": resolved_budget.max_visual_inspections,
        "wall_clock_timeout_s": resolved_budget.wall_clock_timeout_s,
        "started_at": time.monotonic(),
        "evidence_threshold": threshold,
        "rewrite_count": 0,
        "visual_notes": {},
        "visuals_inspected": [],
        "extra_visuals": [],
        "trace": [],
    }
    final_state: AgentState = _COMPILED_GRAPH.invoke(initial_state)

    trace_items = [
        AgentStepTrace(
            node=str(step["node"]),
            detail=str(step["detail"]),
            elapsed_ms=float(step["elapsed_ms"]),
        )
        for step in final_state.get("trace", [])
    ]
    return AskResponse(
        answer=str(final_state.get("final_answer", ABSTENTION_MESSAGE)),
        sources=list(final_state.get("retrieved_doc_ids", [])),
        citations=list(final_state.get("citations", [])),
        abstained=bool(final_state.get("abstained", False)),
        rewrites_used=int(final_state.get("rewrite_count", 0)),
        visuals_inspected=list(final_state.get("visuals_inspected", [])),
        trace=trace_items,
    )
