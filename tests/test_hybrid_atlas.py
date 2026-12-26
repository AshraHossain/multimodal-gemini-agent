"""Tests for pure BM25/RRF hybrid retrieval, idempotent Atlas upsert, and vector index setup."""

from __future__ import annotations

from typing import Any

import pytest

from app.services import atlas
from app.services.embedding import (
    lexical_bm25_rank,
    reciprocal_rank_fusion,
    tokenize,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_MOCK", "1")
    monkeypatch.setenv("ATLAS_MOCK", "1")
    atlas.reset_memory_store()


@pytest.mark.unit
def test_tokenize_preserves_financial_and_metric_tokens():
    tokens = tokenize("Q3 Revenue: $4.2M (+27% YoY) in p95=142ms")
    assert "q3" in tokens
    assert "revenue" in tokens
    assert "4.2m" in tokens
    assert "27%" in tokens


@pytest.mark.unit
def test_lexical_bm25_ranks_exact_match_first_without_mutating_inputs():
    cands = [
        {"doc_id": "d1", "text": "Cloud latency p95 measured at 142ms"},
        {"doc_id": "d2", "text": "Q3 Revenue hit $4.2M with 27% YoY growth"},
        {"doc_id": "d3", "text": "Security middleware enforces 120 rpm rate limit"},
    ]
    snapshot = [dict(c) for c in cands]
    ranked = lexical_bm25_rank("What was Q3 revenue $4.2M?", cands, k=2)
    assert len(ranked) == 2
    assert ranked[0]["doc_id"] == "d2"
    assert ranked[0]["lexical_score"] > ranked[1]["lexical_score"]
    assert cands == snapshot


@pytest.mark.unit
def test_reciprocal_rank_fusion_merges_dense_and_lexical_ranks():
    dense = [
        {"doc_id": "a", "text": "alpha", "score": 0.9},
        {"doc_id": "b", "text": "beta", "score": 0.8},
    ]
    lexical = [
        {"doc_id": "b", "text": "beta", "lexical_score": 4.2},
        {"doc_id": "c", "text": "gamma", "lexical_score": 2.0},
    ]
    fused = reciprocal_rank_fusion([dense, lexical], top_k=3)
    assert fused[0]["doc_id"] == "b"
    assert "rrf_score" in fused[0]
    assert fused[0]["score"] == 0.8
    assert fused[0]["lexical_score"] == 4.2
    assert "rrf_score" not in dense[0]


@pytest.mark.unit
def test_store_document_upserts_duplicate_doc_id_in_memory_and_mongo():
    atlas.store_document("old caption", [1.0, 0.0], doc_id="chart-1")
    atlas.store_document("updated caption", [0.0, 1.0], doc_id="chart-1")
    results = atlas.search_hybrid("updated caption", [0.0, 1.0], k=5)
    assert len(results) == 1
    assert results[0]["doc_id"] == "chart-1"
    assert results[0]["text"] == "updated caption"

    class UpsertCollection:
        def __init__(self) -> None:
            self.docs: dict[str, dict[str, Any]] = {}

        def replace_one(
            self, filt: dict[str, Any], doc: dict[str, Any], upsert: bool = False
        ) -> None:
            assert upsert is True
            self.docs[filt["doc_id"]] = doc

    coll = UpsertCollection()
    atlas.store_document("v1", [1.0, 0.0], doc_id="c1", collection=coll)
    atlas.store_document("v2", [0.0, 1.0], doc_id="c1", collection=coll)
    assert len(coll.docs) == 1
    assert coll.docs["c1"]["text"] == "v2"


@pytest.mark.unit
def test_atlas_score_normalization_and_search_similar():
    assert atlas.normalize_atlas_score(0.5) == pytest.approx(0.0)
    assert atlas.normalize_atlas_score(1.0) == pytest.approx(1.0)
    assert atlas.normalize_atlas_score(0.0) == pytest.approx(-1.0)
    assert atlas.normalize_atlas_score(1.5) == pytest.approx(1.0)

    class ScoredCollection:
        def aggregate(self, pipeline: list[dict[str, Any]]) -> list[dict[str, Any]]:
            assert "$vectorSearch" in pipeline[0]
            assert "$set" in pipeline[1]
            return [{"doc_id": "d1", "text": "Revenue $5M", "score": 0.9}]

    hits = atlas.search_similar([1.0, 0.0], k=2, collection=ScoredCollection())
    assert len(hits) == 1
    assert hits[0]["score"] == pytest.approx(0.8)


@pytest.mark.unit
def test_ensure_vector_index_creates_skips_and_times_out():
    class MissingThenReadyCollection:
        def __init__(self) -> None:
            self.created = False
            self.polls = 0

        def list_search_indexes(self, name: str | None = None) -> list[dict[str, Any]]:
            if not self.created:
                return []
            self.polls += 1
            return [
                {"name": name or "vector_index", "queryable": self.polls >= 2, "status": "READY"}
            ]

        def create_search_index(self, model: Any) -> str:
            self.created = True
            return "vector_index"

    coll = MissingThenReadyCollection()
    status = atlas.ensure_vector_index(
        coll, index_name="vector_index", num_dimensions=768, timeout_s=2.0, poll_interval_s=0.0
    )
    assert status == "created"
    assert coll.created is True

    # Already ready -> skips create
    status2 = atlas.ensure_vector_index(
        coll, index_name="vector_index", num_dimensions=768, timeout_s=2.0, poll_interval_s=0.0
    )
    assert status2 == "ready"

    class NeverReadyCollection:
        def list_search_indexes(self, name: str | None = None) -> list[dict[str, Any]]:
            return [{"name": "vector_index", "queryable": False, "status": "BUILDING"}]

    with pytest.raises(TimeoutError):
        atlas.ensure_vector_index(NeverReadyCollection(), timeout_s=0.02, poll_interval_s=0.01)


@pytest.mark.unit
def test_search_hybrid_surfaces_exact_keyword_match_when_dense_is_noisy():
    atlas.store_document("EMEA sales reached $6.1M in Q2", [1.0, 0.0, 0.0, 0.0], doc_id="emea.png")
    atlas.store_document("APAC sales reached $3.8M in Q2", [0.99, 0.1, 0.0, 0.0], doc_id="apac.png")
    atlas.store_document(
        "Board deck NRR 124% gross margin 81%", [0.0, 1.0, 0.0, 0.0], doc_id="deck.pdf#page-2"
    )

    hits = atlas.search_hybrid("What was the NRR 124% gross margin?", [0.8, 0.6, 0.0, 0.0], k=3)
    assert len(hits) == 3
    assert hits[0]["doc_id"] == "deck.pdf#page-2"
    assert "rrf_score" in hits[0]
    assert "score" in hits[0]
