"""Question-answering router: validates input and invokes the bounded LangGraph agent."""

from __future__ import annotations

import base64
import binascii

from fastapi import APIRouter, HTTPException

from app.models.schemas import AskRequest, AskResponse
from app.routers import ingest as ingest_router
from app.services import agent

router = APIRouter()


@router.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest) -> AskResponse:
    """Answer a question grounded in indexed visual documents via the LangGraph agent."""
    image_bytes: bytes | None = None
    if req.image_b64 is not None:
        try:
            image_bytes = base64.b64decode(req.image_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Invalid base64 in image_b64") from exc
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Empty image_b64 payload")
        if len(image_bytes) > ingest_router.MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Image size exceeds {ingest_router.MAX_UPLOAD_BYTES} byte limit",
            )

    budget = agent.AgentBudget(max_rewrites=req.max_rewrites)
    try:
        return agent.run_multimodal_agent(
            question=req.question,
            top_k=req.top_k,
            image_bytes=image_bytes,
            budget=budget,
            inspect_visuals=req.inspect_visuals,
        )
    except agent.AgentTimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="Upstream reasoning request timed out",
        ) from exc
    except agent.AgentProviderError as exc:
        raise HTTPException(
            status_code=502,
            detail="Upstream AI or vector store unavailable",
        ) from exc
