"""Reciprocal Rank Fusion (RRF) for combining dense vector and lexical search."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from schemas import HybridSearchResult, SearchResult


@dataclass
class _Candidate:
    base: SearchResult
    rrf_score: float = 0.0
    vector_rank: int | None = None
    lexical_rank: int | None = None
    vector_score: float | None = None
    lexical_score: float | None = None
    sources: list[str] = field(default_factory=list)


def reciprocal_rank_fusion(
    vector_results: list[SearchResult],
    lexical_results: list[SearchResult],
    k: int,
    top_k: int,
) -> list[HybridSearchResult]:
    """Fuse dense vector and lexical candidate lists using 1-indexed RRF."""
    if k <= 0 or top_k <= 0:
        raise ValueError("k and top_k must both be > 0.")

    candidates: dict[uuid.UUID, _Candidate] = {}

    for rank, item in enumerate(vector_results, start=1):
        cand = candidates.setdefault(item.chunk_id, _Candidate(base=item))
        cand.rrf_score += 1.0 / (k + rank)
        cand.vector_rank = rank
        cand.vector_score = item.score
        cand.sources.append("vector")

    for rank, item in enumerate(lexical_results, start=1):
        cand = candidates.setdefault(item.chunk_id, _Candidate(base=item))
        cand.rrf_score += 1.0 / (k + rank)
        cand.lexical_rank = rank
        cand.lexical_score = item.score
        cand.sources.append("lexical")

    def _sort_key(cand: _Candidate) -> tuple[float, int, int, str]:
        best_rank = min(
            r for r in (cand.vector_rank, cand.lexical_rank) if r is not None
        )
        return (
            -cand.rrf_score,
            best_rank,
            cand.base.chunk_index,
            str(cand.base.chunk_id),
        )

    ranked = sorted(candidates.values(), key=_sort_key)[:top_k]
    return [
        HybridSearchResult(
            chunk_id=cand.base.chunk_id,
            document_id=cand.base.document_id,
            chunk_index=cand.base.chunk_index,
            page_number=cand.base.page_number,
            section_heading=cand.base.section_heading,
            content=cand.base.content,
            score=round(cand.rrf_score, 8),
            vector_rank=cand.vector_rank,
            lexical_rank=cand.lexical_rank,
            vector_score=cand.vector_score,
            lexical_score=cand.lexical_score,
            sources=cand.sources,
        )
        for cand in ranked
    ]
