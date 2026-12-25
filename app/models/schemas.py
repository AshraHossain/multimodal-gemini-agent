"""Pydantic request/response schemas (frozen/immutable DTOs)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class IngestRequest(BaseModel):
    """JSON payload alternative for ingesting a base64-encoded document."""

    model_config = ConfigDict(frozen=True)

    image_b64: str = Field(..., min_length=1, description="Base64-encoded image or PDF page bytes")
    source_id: str | None = Field(
        default=None, max_length=128, description="Optional caller-supplied document ID"
    )
    mime_type: str = Field(
        default="image/png", max_length=64, description="MIME type of the visual asset"
    )


class IngestResponse(BaseModel):
    """Response returned after captioning, embedding, and storing a visual asset."""

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(..., min_length=1, max_length=160)
    chunks: int = Field(..., ge=1)


class AskRequest(BaseModel):
    """Multimodal question request grounded against retrieved Atlas context."""

    model_config = ConfigDict(frozen=True)

    question: str = Field(..., min_length=1, max_length=4000)
    image_b64: str | None = None
    top_k: int = Field(default=4, ge=1, le=50)
    max_rewrites: int = Field(default=2, ge=0, le=3)
    inspect_visuals: bool = Field(default=True)


class AgentStepTrace(BaseModel):
    """Immutable execution trace entry emitted by a LangGraph node."""

    model_config = ConfigDict(frozen=True)

    node: str = Field(..., min_length=1, max_length=64)
    detail: str = Field(..., max_length=512)
    elapsed_ms: float = Field(..., ge=0.0)


class AskResponse(BaseModel):
    """Grounded answer with source references, verified citations, and agent trace."""

    model_config = ConfigDict(frozen=True)

    answer: str
    sources: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    abstained: bool = False
    rewrites_used: int = 0
    visuals_inspected: list[str] = Field(default_factory=list)
    trace: list[AgentStepTrace] = Field(default_factory=list)
