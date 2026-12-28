"""MongoDB Atlas Vector Search pipeline builder, index manager, and hybrid document store."""

from __future__ import annotations

import os
import time
import uuid
from typing import Any

from app.services.embedding import lexical_bm25_rank, rank_by_similarity, reciprocal_rank_fusion

VECTOR_INDEX_DEFINITION: dict[str, Any] = {
    "name": "vector_index",
    "type": "vectorSearch",
    "definition": {
        "fields": [
            {
                "type": "vector",
                "path": "embedding",
                "numDimensions": 768,
                "similarity": "cosine",
            }
        ]
    },
}

# In-memory fallback store used when MONGODB_URI is not configured or in offline tests.
_MEMORY_STORE: tuple[dict[str, Any], ...] = ()


def reset_memory_store() -> None:
    """Clear the offline in-memory document store (used by test fixtures)."""
    global _MEMORY_STORE
    _MEMORY_STORE = ()


def normalize_atlas_score(raw_score: float) -> float:
    """Convert Atlas cosine vectorSearchScore in [0, 1] back to cosine similarity in [-1, 1]."""
    normalized = (2.0 * raw_score) - 1.0
    return max(-1.0, min(1.0, normalized))


def vector_search_pipeline(
    vector: list[float],
    k: int = 4,
    index: str = "vector_index",
) -> list[dict[str, Any]]:
    """Return a pure MongoDB aggregation pipeline using `$vectorSearch` + score projection."""
    return [
        {
            "$vectorSearch": {
                "index": index,
                "path": "embedding",
                "queryVector": list(vector),
                "numCandidates": k * 10,
                "limit": k,
            }
        },
        {
            "$set": {
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]


def _get_mongo_collection(collection_name: str | None = None) -> Any | None:
    """Return a live PyMongo collection if `MONGODB_URI` is configured for live use."""
    if os.environ.get("ATLAS_MOCK", "").lower() in {"1", "true", "yes"}:
        return None
    uri = os.environ.get("MONGODB_URI", "").strip()
    if not uri or "user:pass@cluster.mongodb.net" in uri:
        return None
    from pymongo import MongoClient

    client: MongoClient[dict[str, Any]] = MongoClient(uri, serverSelectionTimeoutMS=3000)
    db_name = os.environ.get("MONGODB_DB", "multimodal")
    coll_name = collection_name or os.environ.get("MONGODB_COLLECTION", "documents")
    return client[db_name][coll_name]


def ensure_vector_index(
    collection: Any,
    index_name: str = "vector_index",
    num_dimensions: int = 768,
    timeout_s: float = 30.0,
    poll_interval_s: float = 0.5,
) -> str:
    """Idempotently ensure collection + Atlas Vector Search index exist and are READY/queryable."""
    db = getattr(collection, "database", None)
    coll_name = getattr(collection, "name", None)
    if db is not None and coll_name and hasattr(db, "list_collection_names"):
        if coll_name not in db.list_collection_names():
            db.create_collection(coll_name)

    existing = list(collection.list_search_indexes(name=index_name))
    created = False
    if not existing:
        from pymongo.operations import SearchIndexModel

        definition = {
            "fields": [
                {
                    "type": "vector",
                    "path": "embedding",
                    "numDimensions": num_dimensions,
                    "similarity": "cosine",
                }
            ]
        }
        model = SearchIndexModel(definition=definition, name=index_name, type="vectorSearch")
        collection.create_search_index(model=model)
        created = True
    elif any(
        idx.get("queryable") is True or str(idx.get("status", "")).upper() == "READY"
        for idx in existing
    ):
        return "ready"

    deadline = time.monotonic() + timeout_s
    while True:
        indexes = list(collection.list_search_indexes(name=index_name))
        if any(
            idx.get("queryable") is True
            and str(idx.get("status", "READY")).upper() in {"READY", ""}
            for idx in indexes
        ):
            return "created" if created else "ready"
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Atlas vector index '{index_name}' did not become queryable within {timeout_s}s"
            )
        if poll_interval_s > 0:
            time.sleep(poll_interval_s)


def store_document(
    text: str,
    embedding: list[float],
    doc_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    collection: Any | None = None,
) -> dict[str, Any]:
    """Upsert a captioned document and its embedding vector in Atlas (or offline store)."""
    global _MEMORY_STORE
    resolved_id = doc_id or f"doc-{uuid.uuid4().hex[:8]}"
    record: dict[str, Any] = {
        "doc_id": resolved_id,
        "text": text,
        "embedding": list(embedding),
        "metadata": dict(metadata) if metadata else {},
    }
    target_collection = collection if collection is not None else _get_mongo_collection()
    if target_collection is not None:
        if hasattr(target_collection, "replace_one"):
            target_collection.replace_one({"doc_id": resolved_id}, {**record}, upsert=True)
        else:
            target_collection.insert_one({**record})
    else:
        filtered = tuple(d for d in _MEMORY_STORE if d.get("doc_id") != resolved_id)
        _MEMORY_STORE = (*filtered, record)
    return record


def search_similar(
    query_vector: list[float],
    k: int = 4,
    index: str | None = None,
    collection: Any | None = None,
) -> list[dict[str, Any]]:
    """Retrieve the top-k matching documents using Atlas `$vectorSearch` or local fallback."""
    resolved_index = index or os.environ.get("VECTOR_INDEX", "vector_index")
    target_collection = collection if collection is not None else _get_mongo_collection()
    if target_collection is not None:
        pipeline = vector_search_pipeline(query_vector, k=k, index=resolved_index)
        raw_hits = list(target_collection.aggregate(pipeline))
        normalized: list[dict[str, Any]] = []
        for doc in raw_hits:
            item = {key: val for key, val in doc.items() if key != "_id"}
            if "score" in item and isinstance(item["score"], (int, float)):
                item["score"] = normalize_atlas_score(float(item["score"]))
            normalized.append(item)
        return normalized

    if not _MEMORY_STORE:
        return []
    return rank_by_similarity(query_vector, list(_MEMORY_STORE), k=k)


def search_hybrid(
    query_text: str,
    query_vector: list[float],
    k: int = 4,
    index: str | None = None,
    collection: Any | None = None,
) -> list[dict[str, Any]]:
    """Fuse dense vector retrieval with pure BM25 lexical scoring via RRF."""
    pool_k = max(k * 2, 8)
    target_collection = collection if collection is not None else _get_mongo_collection()
    dense_hits = search_similar(query_vector, k=pool_k, index=index, collection=target_collection)

    if target_collection is None:
        if not _MEMORY_STORE:
            return []
        lexical_hits = lexical_bm25_rank(query_text, list(_MEMORY_STORE), k=pool_k)
        dense_by_id = {str(d.get("doc_id", "")): d for d in dense_hits}
        enriched_lexical = [
            {**d, "score": dense_by_id[str(d.get("doc_id", ""))]["score"]}
            if str(d.get("doc_id", "")) in dense_by_id
            else d
            for d in lexical_hits
        ]
        return reciprocal_rank_fusion([dense_hits, enriched_lexical], top_k=k)

    if not dense_hits:
        return []
    lexical_hits = lexical_bm25_rank(query_text, dense_hits, k=pool_k)
    return reciprocal_rank_fusion([dense_hits, lexical_hits], top_k=k)
