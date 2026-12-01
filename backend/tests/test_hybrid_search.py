"""Offline tests for RRF fusion and workspace-isolated hybrid search (Day 6, Subgoal 3)."""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock, patch

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from config import settings
from conftest import TestingSessionLocal
from main import app
from models import Document, DocumentChunk
from retrieval.fusion import reciprocal_rank_fusion
from schemas import SearchResult

client = TestClient(app)


def _basis_vec(index: int, dim: int = settings.embedding_dim) -> list[float]:
    vec = [0.0] * dim
    vec[index] = 1.0
    return vec


def _make_user(email: str) -> str:
    reg = client.post("/auth/register", json={"email": email, "password": "Pass123!"})
    assert reg.status_code == status.HTTP_201_CREATED
    login = client.post("/auth/login", json={"email": email, "password": "Pass123!"})
    return login.json()["access_token"]


def _make_workspace(token: str, name: str = "Hybrid WS") -> str:
    resp = client.post(
        "/workspaces",
        json={"name": name},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == status.HTTP_201_CREATED
    return resp.json()["id"]


def _seed_doc_with_chunks(
    workspace_id: str,
    filename: str,
    items: list[tuple[int, str, int | None, str | None, list[float] | None]],
) -> tuple[str, list[str]]:
    db = TestingSessionLocal()
    try:
        ws_uuid = uuid.UUID(workspace_id)
        doc = Document(
            workspace_id=ws_uuid,
            filename=filename,
            file_type="pdf",
            file_size_bytes=256,
            storage_path=f"storage/uploads/{workspace_id}/{filename}",
            content_hash="d" * 64,
            status="completed",
        )
        db.add(doc)
        db.flush()

        chunk_ids: list[str] = []
        for idx, content, page, heading, vec in items:
            chunk = DocumentChunk(
                document_id=doc.id,
                workspace_id=ws_uuid,
                chunk_index=idx,
                content=content,
                page_number=page,
                section_heading=heading,
                char_count=len(content),
                metadata_json={"source_type": "pdf"},
                embedding=vec,
                embedding_model=settings.embedding_model_name if vec else None,
            )
            db.add(chunk)
            db.flush()
            chunk_ids.append(str(chunk.id))
        db.commit()
        return str(doc.id), chunk_ids
    finally:
        db.close()


def _sr(chunk_index: int, score: float, chunk_id: uuid.UUID | None = None) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id or uuid.uuid4(),
        document_id=uuid.uuid4(),
        chunk_index=chunk_index,
        page_number=1,
        section_heading=None,
        content=f"chunk {chunk_index}",
        score=score,
    )


# ---------------------------------------------------------------------------
# Pure RRF unit tests
# ---------------------------------------------------------------------------


def test_reciprocal_rank_fusion_math_overlap_and_tie_breaking():
    """RRF computes 1/(k+rank), boosts overlap, and breaks ties deterministically."""
    c_both = _sr(chunk_index=2, score=0.8)
    c_vec_only = _sr(chunk_index=0, score=0.95)
    c_lex_only = _sr(chunk_index=1, score=0.90)

    # k=60:
    # c_vec_only: vector rank 1 -> 1/61
    # c_lex_only: lexical rank 1 -> 1/61 (ties with c_vec_only; chunk_index 0 < 1)
    # c_both: vector rank 2 (1/62) + lexical rank 2 (1/62) = 2/62 > 1/61
    fused = reciprocal_rank_fusion(
        vector_results=[c_vec_only, c_both],
        lexical_results=[c_lex_only, c_both],
        k=60,
        top_k=3,
    )

    assert [r.chunk_id for r in fused] == [
        c_both.chunk_id,
        c_vec_only.chunk_id,
        c_lex_only.chunk_id,
    ]
    assert fused[0].score == pytest.approx(round(2.0 / 62.0, 8))
    assert fused[0].vector_rank == 2
    assert fused[0].lexical_rank == 2
    assert fused[0].vector_score == 0.8
    assert fused[0].lexical_score == 0.8
    assert fused[0].sources == ["vector", "lexical"]

    assert fused[1].score == pytest.approx(round(1.0 / 61.0, 8))
    assert fused[1].vector_rank == 1
    assert fused[1].lexical_rank is None
    assert fused[1].sources == ["vector"]

    assert fused[2].score == pytest.approx(round(1.0 / 61.0, 8))
    assert fused[2].vector_rank is None
    assert fused[2].lexical_rank == 1
    assert fused[2].sources == ["lexical"]


# ---------------------------------------------------------------------------
# Endpoint tests
# ---------------------------------------------------------------------------


def test_hybrid_search_overlap_boost_and_document_filter():
    """Chunk appearing in both vector and lexical results outranks single-source hits."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)

    doc1_id, doc1_chunks = _seed_doc_with_chunks(
        ws_id,
        "rag.pdf",
        [
            # Vector-only (orthogonal text, exact vector match)
            (0, "Dense semantic concept only", 1, "Semantic", _basis_vec(1)),
            # Both vector + lexical
            (1, "Hybrid RRF fusion with pgvector", 2, "RRF", _basis_vec(1)),
            # Lexical-only (orthogonal vector, exact keyword match)
            (2, "Hybrid RRF keyword exact match", 3, "Keywords", _basis_vec(0)),
        ],
    )
    _seed_doc_with_chunks(
        ws_id,
        "other.pdf",
        [(0, "Hybrid RRF in another document", 1, "Other", _basis_vec(1))],
    )

    with patch("routers.search.embed_query", return_value=_basis_vec(1)):
        resp = client.post(
            f"/workspaces/{ws_id}/search/hybrid",
            json={"query": "Hybrid RRF", "top_k": 5, "document_id": doc1_id},
            headers={"Authorization": f"Bearer {token}"},
        )

    assert resp.status_code == status.HTTP_200_OK
    results = resp.json()["results"]
    assert len(results) == 3
    assert all(r["document_id"] == doc1_id for r in results)

    # Chunk 1 appears in both vector and lexical -> ranked #1
    top = results[0]
    assert top["chunk_id"] == doc1_chunks[1]
    assert top["sources"] == ["vector", "lexical"]
    assert top["vector_rank"] is not None
    assert top["lexical_rank"] is not None
    assert top["vector_score"] is not None
    assert top["lexical_score"] is not None
    assert top["score"] > results[1]["score"]


def test_hybrid_search_vector_only_and_lexical_only_fallbacks():
    """Hybrid search degrades gracefully when only vector or only lexical matches."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)

    # 1. Vector-only (query terms absent from content)
    _seed_doc_with_chunks(
        ws_id,
        "vec_only.pdf",
        [(0, "Neural representation space", 1, "Embeddings", _basis_vec(2))],
    )
    with patch("routers.search.embed_query", return_value=_basis_vec(2)):
        vec_resp = client.post(
            f"/workspaces/{ws_id}/search/hybrid",
            json={"query": "paraphrase without keywords", "top_k": 5},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert vec_resp.status_code == status.HTTP_200_OK
    vec_results = vec_resp.json()["results"]
    assert len(vec_results) == 1
    assert vec_results[0]["sources"] == ["vector"]
    assert vec_results[0]["vector_rank"] == 1
    assert vec_results[0]["lexical_rank"] is None
    assert vec_results[0]["lexical_score"] is None

    # 2. Lexical-only (embedding=None on chunk)
    ws_lex = _make_workspace(token, "Lexical Only WS")
    _seed_doc_with_chunks(
        ws_lex,
        "lex_only.pdf",
        [(0, "Exact BM25 vs ts_rank_cd comparison", 1, "Lexical", None)],
    )
    with patch("routers.search.embed_query", return_value=_basis_vec(0)):
        lex_resp = client.post(
            f"/workspaces/{ws_lex}/search/hybrid",
            json={"query": "ts_rank_cd", "top_k": 5},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert lex_resp.status_code == status.HTTP_200_OK
    lex_results = lex_resp.json()["results"]
    assert len(lex_results) == 1
    assert lex_results[0]["sources"] == ["lexical"]
    assert lex_results[0]["lexical_rank"] == 1
    assert lex_results[0]["vector_rank"] is None
    assert lex_results[0]["vector_score"] is None


def test_hybrid_search_empty_workspace_validation_auth_and_isolation():
    """Empty workspace -> 200 []; invalid payload -> 422; unauth -> 401; cross-user -> 404."""
    alice_token = _make_user("alice@example.com")
    bob_token = _make_user("bob@example.com")
    ws_alice = _make_workspace(alice_token)

    with patch("routers.search.embed_query", return_value=_basis_vec(0)):
        empty = client.post(
            f"/workspaces/{ws_alice}/search/hybrid",
            json={"query": "anything"},
            headers={"Authorization": f"Bearer {alice_token}"},
        )
    assert empty.status_code == status.HTTP_200_OK
    assert empty.json() == {"query": "anything", "results": []}

    with patch("routers.search.embed_query", MagicMock()) as mock_q:
        for bad in [{"query": ""}, {"query": "   "}, {"query": "ok", "top_k": 0}, {"query": "ok", "top_k": 51}]:
            r = client.post(
                f"/workspaces/{ws_alice}/search/hybrid",
                json=bad,
                headers={"Authorization": f"Bearer {alice_token}"},
            )
            assert r.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

        unauth = client.post(f"/workspaces/{ws_alice}/search/hybrid", json={"query": "ok"})
        assert unauth.status_code == status.HTTP_401_UNAUTHORIZED

        cross = client.post(
            f"/workspaces/{ws_alice}/search/hybrid",
            json={"query": "ok"},
            headers={"Authorization": f"Bearer {bob_token}"},
        )
        assert cross.status_code == status.HTTP_404_NOT_FOUND

        missing = client.post(
            f"/workspaces/{uuid.uuid4()}/search/hybrid",
            json={"query": "ok"},
            headers={"Authorization": f"Bearer {alice_token}"},
        )
        assert missing.status_code == status.HTTP_404_NOT_FOUND

    mock_q.assert_not_called()
