"""Unified advanced retrieval pipeline (multi-query expansion -> RRF -> reranker)."""

from __future__ import annotations

import logging
import uuid
from typing import Callable

from sqlalchemy.orm import Session

from config import settings
from ingestion.embeddings import embed_query
from retrieval.fusion import fuse_ranked_lists
from retrieval.query_expansion import expand_query
from retrieval.reranker import RerankerError, rerank_candidates
from retrieval.search import lexical_search_chunks, vector_search_chunks
from schemas import (
    AdvancedSearchResponse,
    AdvancedSearchResult,
    HybridSearchResult,
    SearchResult,
)

logger = logging.getLogger(__name__)


def _to_advanced_result(
    cand: HybridSearchResult,
    rerank_score: float | None = None,
) -> AdvancedSearchResult:
    return AdvancedSearchResult(
        chunk_id=cand.chunk_id,
        document_id=cand.document_id,
        chunk_index=cand.chunk_index,
        page_number=cand.page_number,
        section_heading=cand.section_heading,
        content=cand.content,
        score=rerank_score if rerank_score is not None else cand.score,
        rrf_score=cand.score,
        rerank_score=rerank_score,
        vector_rank=cand.vector_rank,
        lexical_rank=cand.lexical_rank,
        vector_score=cand.vector_score,
        lexical_score=cand.lexical_score,
        sources=cand.sources,
    )


def advanced_search(
    db: Session,
    workspace_id: uuid.UUID,
    query: str,
    top_k: int = 5,
    document_id: uuid.UUID | None = None,
    use_reranker: bool = True,
    use_query_expansion: bool = False,
    embed_fn: Callable[[str], list[float]] = embed_query,
) -> AdvancedSearchResponse:
    """Run multi-query hybrid RRF retrieval with optional local CPU reranking."""
    normalized = " ".join(query.split())
    if use_query_expansion:
        queries_used, expanded = expand_query(normalized)
    else:
        queries_used, expanded = [normalized], False

    candidate_limit = max(top_k * 2, settings.reranker_candidate_limit)
    ranked_lists: list[tuple[str, list[SearchResult]]] = []
    for q in queries_used:
        query_vec = embed_fn(q)
        ranked_lists.append(
            (
                "vector",
                vector_search_chunks(
                    db=db,
                    workspace_id=workspace_id,
                    query_vec=query_vec,
                    top_k=candidate_limit,
                    document_id=document_id,
                ),
            )
        )
        ranked_lists.append(
            (
                "lexical",
                lexical_search_chunks(
                    db=db,
                    workspace_id=workspace_id,
                    query=q,
                    top_k=candidate_limit,
                    document_id=document_id,
                ),
            )
        )

    fused = fuse_ranked_lists(
        ranked_lists=ranked_lists,
        k=settings.rrf_k,
        top_k=candidate_limit,
    )
    if not fused:
        return AdvancedSearchResponse(
            query=query,
            queries_used=queries_used,
            expanded=expanded,
            reranked=False,
            results=[],
        )

    if use_reranker:
        try:
            reranked_items = rerank_candidates(
                query=normalized,
                candidates=fused,
                top_k=top_k,
            )
            return AdvancedSearchResponse(
                query=query,
                queries_used=queries_used,
                expanded=expanded,
                reranked=True,
                results=[
                    _to_advanced_result(item.candidate, rerank_score=item.rerank_score)
                    for item in reranked_items
                ],
            )
        except RerankerError:
            logger.warning(
                "Cross-encoder reranking failed; falling back to RRF order."
            )

    return AdvancedSearchResponse(
        query=query,
        queries_used=queries_used,
        expanded=expanded,
        reranked=False,
        results=[_to_advanced_result(cand) for cand in fused[:top_k]],
    )
