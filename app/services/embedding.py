"""Pure deterministic embedding math, BM25 lexical scoring, and RRF fusion helpers.

``to_vector`` delegates to the Gemini embedding service. All similarity, lexical,
and ranking functions below are pure, deterministic, and side-effect-free.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.%][a-z0-9]+)*%?")


def tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric and financial/metric tokens (pure helper)."""
    return _TOKEN_RE.findall(text.lower())


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError("vectors must be the same length")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def rank_by_similarity(
    query: list[float],
    candidates: list[dict[str, Any]],
    k: int = 4,
) -> list[dict[str, Any]]:
    """Return the top-k candidates (each having an 'embedding') by cosine similarity."""
    scored: list[dict[str, Any]] = []
    for c in candidates:
        score = cosine_similarity(query, c["embedding"])
        scored.append({**c, "score": score})
    scored.sort(key=lambda c: c["score"], reverse=True)
    return scored[:k]


def lexical_bm25_rank(
    query: str,
    candidates: list[dict[str, Any]],
    k: int = 4,
    text_key: str = "text",
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict[str, Any]]:
    """Rank candidates using pure BM25 lexical scoring without mutating inputs."""
    if not candidates or k <= 0:
        return []
    query_terms = tokenize(query)
    if not query_terms:
        return [{**c, "lexical_score": 0.0} for c in candidates[:k]]

    doc_tokens = [tokenize(str(c.get(text_key, ""))) for c in candidates]
    n_docs = len(candidates)
    avgdl = sum(len(toks) for toks in doc_tokens) / max(n_docs, 1)

    df: Counter[str] = Counter()
    for toks in doc_tokens:
        for term in set(toks):
            df[term] += 1

    scored: list[dict[str, Any]] = []
    for cand, toks in zip(candidates, doc_tokens, strict=True):
        tf = Counter(toks)
        dl = len(toks)
        score = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        scored.append({**cand, "lexical_score": round(score, 6)})

    scored.sort(key=lambda c: c["lexical_score"], reverse=True)
    return scored[:k]


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    id_key: str = "doc_id",
    rrf_k: int = 60,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Fuse multiple ranked candidate lists via Reciprocal Rank Fusion (pure)."""
    if not ranked_lists or top_k <= 0:
        return []

    merged: dict[str, dict[str, Any]] = {}
    rrf_scores: dict[str, float] = {}

    for ranked in ranked_lists:
        for rank_idx, item in enumerate(ranked, start=1):
            key = str(item.get(id_key, item.get("id", f"idx-{rank_idx}")))
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / (rrf_k + rank_idx))
            if key not in merged:
                merged[key] = {**item}
            else:
                updated = {**merged[key]}
                for field in ("score", "lexical_score"):
                    if field in item and field not in updated:
                        updated[field] = item[field]
                merged[key] = updated

    fused = [{**doc, "rrf_score": round(rrf_scores[key], 6)} for key, doc in merged.items()]
    fused.sort(
        key=lambda d: (
            d["rrf_score"],
            float(d.get("lexical_score", 0.0)),
            float(d.get("score", 0.0)),
        ),
        reverse=True,
    )
    return fused[:top_k]


def to_vector(text: str) -> list[float]:
    """Delegate to the Gemini embedding service."""
    from app.services.gemini import embed_text

    return embed_text(text)
