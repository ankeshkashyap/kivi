"""Workspace-isolated search routes (dense vector similarity & lexical FTS)."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from database import get_db
from ingestion.embeddings import EmbeddingError, embed_query
from models import User
from retrieval.search import lexical_search_chunks, vector_search_chunks
from routers.auth import get_current_user
from routers.documents import _get_owned_workspace
from schemas import (
    LexicalSearchRequest,
    LexicalSearchResponse,
    VectorSearchRequest,
    VectorSearchResponse,
)

router = APIRouter(prefix="/workspaces/{workspace_id}/search", tags=["search"])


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

    results = vector_search_chunks(
        db=db,
        workspace_id=workspace_id,
        query_vec=query_vec,
        top_k=payload.top_k,
        document_id=payload.document_id,
    )
    return VectorSearchResponse(query=payload.query, results=results)


@router.post("/lexical", response_model=LexicalSearchResponse)
def lexical_search(
    workspace_id: uuid.UUID,
    payload: LexicalSearchRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> LexicalSearchResponse:
    """Run lexical full-text search scoped to the authenticated user's workspace."""
    _get_owned_workspace(workspace_id, db, current_user)

    results = lexical_search_chunks(
        db=db,
        workspace_id=workspace_id,
        query=payload.query,
        top_k=payload.top_k,
        document_id=payload.document_id,
    )
    return LexicalSearchResponse(query=payload.query, results=results)
