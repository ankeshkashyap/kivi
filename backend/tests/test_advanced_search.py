"""Offline tests for multi-list RRF and the advanced search pipeline (Day 7, Subgoal 3)."""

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
from retrieval.fusion import fuse_ranked_lists
from retrieval.reranker import RerankerError, clear_reranker_cache
from schemas import SearchResult

client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_reranker_cache():
    clear_reranker_cache()
    yield
    clear_reranker_cache()


def _basis_vec(index: int, dim: int = settings.embedding_dim) -> list[float]:
    vec = [0.0] * dim
    vec[index] = 1.0
    return vec


def _make_user(email: str) -> str:
    reg = client.post("/auth/register", json={"email": email, "password": "Pass123!"})
    assert reg.status_code == status.HTTP_201_CREATED
    login = client.post("/auth/login", json={"email": email, "password": "Pass123!"})
    return login.json()["access_token"]


def _make_workspace(token: str, name: str = "Advanced WS") -> str:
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
            content_hash="e" * 64,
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


def test_fuse_ranked_lists_multi_query_accumulates_and_tracks_best_rank():
    """fuse_ranked_lists accumulates RRF across 3+ lists and keeps best per-source rank."""
    c1 = SearchResult(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        chunk_index=0,
        page_number=1,
        section_heading=None,
        content="first",
        score=0.9,
    )
    c2 = SearchResult(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        chunk_index=1,
        page_number=1,
        section_heading=None,
        content="second",
        score=0.8,
    )

    fused = fuse_ranked_lists(
        ranked_lists=[
            ("vector", [c1, c2]),
            ("lexical", [c2]),
            ("vector", [c2, c1]),
        ],
        k=60,
        top_k=2,
    )
    assert fused[0].chunk_id == c2.chunk_id
    assert fused[0].vector_rank == 1
    assert fused[0].lexical_rank == 1
    assert fused[0].sources == ["vector", "lexical"]
    assert fused[0].score == pytest.approx(round(1 / 62 + 1 / 61 + 1 / 61, 8))


def test_advanced_search_reranker_reorders_and_preserves_provenance():
    """use_reranker=True reorders RRF candidates and preserves rrf_score + provenance."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)
    doc1_id, chunk_ids = _seed_doc_with_chunks(
        ws_id,
        "rag.pdf",
        [
            (0, "Hybrid RRF baseline", 1, "RRF", _basis_vec(1)),
            (1, "Detailed cross-encoder answer", 2, "Rerank", _basis_vec(0)),
        ],
    )
    _seed_doc_with_chunks(
        ws_id,
        "other.pdf",
        [(0, "Hybrid RRF in other doc", 1, "Other", _basis_vec(1))],
    )

    # Mock CrossEncoder to score chunk 1 higher than chunk 0
    fake_encoder = MagicMock()
    fake_encoder.predict.return_value = [0.25, 0.95]

    with (
        patch("routers.search.embed_query", return_value=_basis_vec(1)),
        patch("retrieval.reranker.CrossEncoder", return_value=fake_encoder),
    ):
        resp = client.post(
            f"/workspaces/{ws_id}/search/advanced",
            json={"query": "Hybrid RRF", "top_k": 2, "document_id": doc1_id},
            headers={"Authorization": f"Bearer {token}"},
        )

    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert data["expanded"] is False
    assert data["queries_used"] == ["Hybrid RRF"]
    assert data["reranked"] is True
    assert len(data["results"]) == 2
    assert all(r["document_id"] == doc1_id for r in data["results"])

    # Chunk 1 promoted to #1 by reranker despite lower RRF score
    top = data["results"][0]
    assert top["chunk_id"] == chunk_ids[1]
    assert top["rerank_score"] == pytest.approx(0.95)
    assert top["score"] == pytest.approx(0.95)
    assert top["rrf_score"] < data["results"][1]["rrf_score"]


def test_advanced_search_multi_query_expansion_boosts_recall():
    """use_query_expansion=True retrieves chunks matched only by expanded phrasing."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)
    _, chunk_ids = _seed_doc_with_chunks(
        ws_id,
        "acronyms.pdf",
        [
            (0, "Unrelated database note", 1, "DB", _basis_vec(0)),
            (1, "Reciprocal Rank Fusion combines lists", 2, "Fusion", _basis_vec(2)),
        ],
    )

    def _fake_embed(q: str) -> list[float]:
        return _basis_vec(2) if "Reciprocal" in q else _basis_vec(0)

    with (
        patch("routers.search.embed_query", side_effect=_fake_embed),
        patch(
            "retrieval.pipeline.expand_query",
            return_value=(["RRF", "Reciprocal Rank Fusion"], True),
        ),
    ):
        resp = client.post(
            f"/workspaces/{ws_id}/search/advanced",
            json={
                "query": "RRF",
                "top_k": 2,
                "use_query_expansion": True,
                "use_reranker": False,
            },
            headers={"Authorization": f"Bearer {token}"},
        )

    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert data["expanded"] is True
    assert data["queries_used"] == ["RRF", "Reciprocal Rank Fusion"]
    assert data["reranked"] is False
    returned_ids = {r["chunk_id"] for r in data["results"]}
    assert chunk_ids[1] in returned_ids


def test_advanced_search_graceful_fallbacks_and_reranker_bypass():
    """Falls back cleanly on expansion 429 and RerankerError, and skips CrossEncoder when disabled."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)
    _seed_doc_with_chunks(
        ws_id,
        "doc.pdf",
        [(0, "Pgvector HNSW index", 1, "Index", _basis_vec(1))],
    )

    # 1. Expansion 429 fallback + CrossEncoder active
    monkey_429 = MagicMock()
    monkey_429.status_code = 429
    fake_encoder = MagicMock()
    fake_encoder.predict.return_value = [0.88]

    with (
        patch.object(settings, "gemini_api_key", "secret-key"),
        patch("retrieval.query_expansion.httpx.post", return_value=monkey_429),
        patch("routers.search.embed_query", return_value=_basis_vec(1)),
        patch("retrieval.reranker.CrossEncoder", return_value=fake_encoder),
    ):
        r429 = client.post(
            f"/workspaces/{ws_id}/search/advanced",
            json={"query": "HNSW", "use_query_expansion": True},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert r429.status_code == status.HTTP_200_OK
    d429 = r429.json()
    assert d429["expanded"] is False
    assert d429["queries_used"] == ["HNSW"]
    assert d429["reranked"] is True

    # 2. RerankerError fallback -> RRF order, reranked=False, rerank_score=None
    with (
        patch("routers.search.embed_query", return_value=_basis_vec(1)),
        patch(
            "retrieval.pipeline.rerank_candidates",
            side_effect=RerankerError("cpu oom"),
        ),
    ):
        r_err = client.post(
            f"/workspaces/{ws_id}/search/advanced",
            json={"query": "HNSW", "use_reranker": True},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert r_err.status_code == status.HTTP_200_OK
    d_err = r_err.json()
    assert d_err["reranked"] is False
    assert d_err["results"][0]["rerank_score"] is None
    assert d_err["results"][0]["score"] == d_err["results"][0]["rrf_score"]

    # 3. use_reranker=False skips CrossEncoder completely
    ctor = MagicMock()
    with (
        patch("routers.search.embed_query", return_value=_basis_vec(1)),
        patch("retrieval.reranker.CrossEncoder", ctor),
    ):
        r_skip = client.post(
            f"/workspaces/{ws_id}/search/advanced",
            json={"query": "HNSW", "use_reranker": False},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert r_skip.status_code == status.HTTP_200_OK
    assert r_skip.json()["reranked"] is False
    ctor.assert_not_called()


def test_advanced_search_empty_workspace_validation_auth_and_isolation():
    """Empty workspace -> 200 [] (no CrossEncoder); 422/401/404 enforced."""
    alice_token = _make_user("alice@example.com")
    bob_token = _make_user("bob@example.com")
    ws_alice = _make_workspace(alice_token)

    ctor = MagicMock()
    with (
        patch("routers.search.embed_query", return_value=_basis_vec(0)),
        patch("retrieval.reranker.CrossEncoder", ctor),
    ):
        empty = client.post(
            f"/workspaces/{ws_alice}/search/advanced",
            json={"query": "anything"},
            headers={"Authorization": f"Bearer {alice_token}"},
        )
    assert empty.status_code == status.HTTP_200_OK
    assert empty.json() == {
        "query": "anything",
        "queries_used": ["anything"],
        "expanded": False,
        "reranked": False,
        "results": [],
    }
    ctor.assert_not_called()

    with patch("routers.search.embed_query", MagicMock()) as mock_q:
        for bad in [{"query": ""}, {"query": "   "}, {"query": "ok", "top_k": 0}, {"query": "ok", "top_k": 51}]:
            r = client.post(
                f"/workspaces/{ws_alice}/search/advanced",
                json=bad,
                headers={"Authorization": f"Bearer {alice_token}"},
            )
            assert r.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

        unauth = client.post(f"/workspaces/{ws_alice}/search/advanced", json={"query": "ok"})
        assert unauth.status_code == status.HTTP_401_UNAUTHORIZED

        cross = client.post(
            f"/workspaces/{ws_alice}/search/advanced",
            json={"query": "ok"},
            headers={"Authorization": f"Bearer {bob_token}"},
        )
        assert cross.status_code == status.HTTP_404_NOT_FOUND

        missing = client.post(
            f"/workspaces/{uuid.uuid4()}/search/advanced",
            json={"query": "ok"},
            headers={"Authorization": f"Bearer {alice_token}"},
        )
        assert missing.status_code == status.HTTP_404_NOT_FOUND

    mock_q.assert_not_called()
