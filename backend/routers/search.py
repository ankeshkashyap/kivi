"""Workspace-isolated search routes (dense vector similarity)."""

from __future__ import annotations

import math
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from database import get_db
from ingestion.embeddings import EmbeddingError, embed_query
from models import DocumentChunk, User
from routers.auth import get_current_user
from routers.documents import _get_owned_workspace
from schemas import VectorSearchRequest, VectorSearchResponse, VectorSearchResult

router = APIRouter(prefix="/workspaces/{workspace_id}/search", tags=["search"])


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _to_result(chunk: DocumentChunk, score: float) -> VectorSearchResult:
    return VectorSearchResult(
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        chunk_index=chunk.chunk_index,
        page_number=chunk.page_number,
        section_heading=chunk.section_heading,
        content=chunk.content,
        score=round(float(score), 6),
    )


@router.post("/vector", response_model=VectorSearchResponse)
def vector_search(
    workspace_id: uuid.UUID,
    payload: VectorSearchRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> VectorSearchResponse:
    """Run dense cosine similarity search scoped to the authenticated user's workspace."""
    _get_owned_workspace(workspace_id, db, current_user)

    try:
        query_vec = embed_query(payload.query)
    except EmbeddingError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    filters = [
        DocumentChunk.workspace_id == workspace_id,
        DocumentChunk.embedding.is_not(None),
    ]
    if payload.document_id is not None:
        filters.append(DocumentChunk.document_id == payload.document_id)

    dialect_name = db.bind.dialect.name if db.bind is not None else ""
    if dialect_name == "postgresql":
        distance_expr = DocumentChunk.embedding.cosine_distance(query_vec)
        rows = db.execute(
            select(DocumentChunk, distance_expr.label("distance"))
            .where(*filters)
            .order_by(distance_expr.asc())
            .limit(payload.top_k)
        ).all()
        results = [
            _to_result(chunk, max(0.0, min(1.0, 1.0 - float(distance))))
            for chunk, distance in rows
        ]
    else:
        # SQLite fallback for offline unit tests (no pgvector extension)
        chunks = db.execute(select(DocumentChunk).where(*filters)).scalars().all()
        scored = [
            (chunk, _cosine_similarity(list(chunk.embedding), query_vec))
            for chunk in chunks
            if chunk.embedding
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        results = [_to_result(chunk, score) for chunk, score in scored[: payload.top_k]]

    return VectorSearchResponse(query=payload.query, results=results)
