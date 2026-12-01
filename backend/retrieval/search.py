"""Workspace-isolated vector and lexical (PostgreSQL FTS) chunk retrieval."""

from __future__ import annotations

import math
import re
import uuid
from collections import Counter

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from models import DocumentChunk
from schemas import SearchResult

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _to_result(chunk: DocumentChunk, score: float) -> SearchResult:
    return SearchResult(
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        chunk_index=chunk.chunk_index,
        page_number=chunk.page_number,
        section_heading=chunk.section_heading,
        content=chunk.content,
        score=round(float(score), 6),
    )


def vector_search_chunks(
    db: Session,
    workspace_id: uuid.UUID,
    query_vec: list[float],
    top_k: int,
    document_id: uuid.UUID | None = None,
) -> list[SearchResult]:
    """Return top-k chunks ranked by cosine similarity within a workspace."""
    filters = [
        DocumentChunk.workspace_id == workspace_id,
        DocumentChunk.embedding.is_not(None),
    ]
    if document_id is not None:
        filters.append(DocumentChunk.document_id == document_id)

    dialect_name = db.bind.dialect.name if db.bind is not None else ""
    if dialect_name == "postgresql":
        distance_expr = DocumentChunk.embedding.cosine_distance(query_vec)
        rows = db.execute(
            select(DocumentChunk, distance_expr.label("distance"))
            .where(*filters)
            .order_by(distance_expr.asc())
            .limit(top_k)
        ).all()
        return [
            _to_result(chunk, max(0.0, min(1.0, 1.0 - float(distance))))
            for chunk, distance in rows
        ]

    # SQLite fallback for offline unit tests (no pgvector extension)
    chunks = db.execute(select(DocumentChunk).where(*filters)).scalars().all()
    scored = [
        (chunk, _cosine_similarity(list(chunk.embedding), query_vec))
        for chunk in chunks
        if chunk.embedding
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    return [_to_result(chunk, score) for chunk, score in scored[:top_k]]


def _run_pg_fts_query(
    db: Session,
    workspace_id: uuid.UUID,
    query: str,
    tsquery_expr: str,
    limit: int,
    document_id: uuid.UUID | None = None,
    exclude_ids: list[uuid.UUID] | None = None,
) -> list[SearchResult]:
    """Execute a parameterized PostgreSQL FTS query with the given tsquery expression."""
    sql = f"""
        SELECT
            id,
            document_id,
            chunk_index,
            page_number,
            section_heading,
            content,
            ts_rank_cd(search_vector, {tsquery_expr}) AS score
        FROM document_chunks
        WHERE workspace_id = :workspace_id
          AND search_vector @@ {tsquery_expr}
    """
    params: dict[str, object] = {
        "workspace_id": workspace_id,
        "query": query,
        "limit": limit,
    }
    if document_id is not None:
        sql += "  AND document_id = :document_id\n"
        params["document_id"] = document_id
    if exclude_ids:
        sql += "  AND NOT (id = ANY(:exclude_ids))\n"
        params["exclude_ids"] = exclude_ids
    sql += """
        ORDER BY score DESC, chunk_index ASC
        LIMIT :limit
    """
    rows = db.execute(text(sql), params).mappings().all()
    return [
        SearchResult(
            chunk_id=row["id"],
            document_id=row["document_id"],
            chunk_index=row["chunk_index"],
            page_number=row["page_number"],
            section_heading=row["section_heading"],
            content=row["content"],
            score=round(float(row["score"]), 6),
        )
        for row in rows
    ]


def lexical_search_chunks(
    db: Session,
    workspace_id: uuid.UUID,
    query: str,
    top_k: int,
    document_id: uuid.UUID | None = None,
) -> list[SearchResult]:
    """Return top-k chunks ranked by PostgreSQL FTS (or SQLite lexical fallback)."""
    dialect_name = db.bind.dialect.name if db.bind is not None else ""
    if dialect_name == "postgresql":
        strict_results = _run_pg_fts_query(
            db=db,
            workspace_id=workspace_id,
            query=query,
            tsquery_expr="websearch_to_tsquery('english', :query)",
            limit=top_k,
            document_id=document_id,
        )
        if len(strict_results) >= top_k:
            return strict_results[:top_k]

        relaxed_results = _run_pg_fts_query(
            db=db,
            workspace_id=workspace_id,
            query=query,
            tsquery_expr="replace(plainto_tsquery('english', :query)::text, ' & ', ' | ')::tsquery",
            limit=top_k - len(strict_results),
            document_id=document_id,
            exclude_ids=[r.chunk_id for r in strict_results] or None,
        )
        return strict_results + relaxed_results

    # SQLite fallback for offline unit tests (no tsvector/GIN)
    query_tokens = list(dict.fromkeys(_TOKEN_RE.findall(query.lower())))
    if not query_tokens:
        return []

    filters = [DocumentChunk.workspace_id == workspace_id]
    if document_id is not None:
        filters.append(DocumentChunk.document_id == document_id)

    chunks = db.execute(select(DocumentChunk).where(*filters)).scalars().all()
    scored: list[tuple[DocumentChunk, float]] = []
    for chunk in chunks:
        heading_counts = Counter(
            _TOKEN_RE.findall((chunk.section_heading or "").lower())
        )
        content_counts = Counter(_TOKEN_RE.findall(chunk.content.lower()))
        matched_terms = sum(
            1
            for tok in query_tokens
            if heading_counts[tok] > 0 or content_counts[tok] > 0
        )
        if matched_terms == 0:
            continue
        tf_score = sum(
            heading_counts[tok] * 2.0 + content_counts[tok] for tok in query_tokens
        )
        coverage = matched_terms / len(query_tokens)
        scored.append((chunk, coverage + (tf_score * 0.01)))

    scored.sort(key=lambda item: (-item[1], item[0].chunk_index))
    return [_to_result(chunk, score) for chunk, score in scored[:top_k]]
