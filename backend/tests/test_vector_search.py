"""Offline tests for workspace-isolated dense vector similarity search (Day 5, Subgoal 3)."""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock, patch

from fastapi import status
from fastapi.testclient import TestClient

from config import settings
from conftest import TestingSessionLocal
from main import app
from models import Document, DocumentChunk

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


def _make_workspace(token: str, name: str = "Search WS") -> str:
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
    items: list[tuple[int, str, int | None, str | None, list[float]]],
) -> str:
    db = TestingSessionLocal()
    try:
        ws_uuid = uuid.UUID(workspace_id)
        doc = Document(
            workspace_id=ws_uuid,
            filename=filename,
            file_type="pdf",
            file_size_bytes=128,
            storage_path=f"storage/uploads/{workspace_id}/{filename}",
            content_hash="b" * 64,
            status="completed",
        )
        db.add(doc)
        db.flush()

        for idx, content, page, heading, vec in items:
            db.add(
                DocumentChunk(
                    document_id=doc.id,
                    workspace_id=ws_uuid,
                    chunk_index=idx,
                    content=content,
                    page_number=page,
                    section_heading=heading,
                    char_count=len(content),
                    metadata_json={"source_type": "pdf"},
                    embedding=vec,
                    embedding_model=settings.embedding_model_name,
                )
            )
        db.commit()
        return str(doc.id)
    finally:
        db.close()


def test_vector_search_ranks_matching_chunks_and_respects_document_filter():
    """POST /search/vector ranks by cosine similarity and filters by optional document_id."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)

    doc1_id = _seed_doc_with_chunks(
        ws_id,
        "doc1.pdf",
        [
            (0, "Unrelated topic", 1, "Intro", _basis_vec(0)),
            (1, "Pgvector cosine similarity", 2, "Vectors", _basis_vec(1)),
        ],
    )
    _seed_doc_with_chunks(
        ws_id,
        "doc2.pdf",
        [
            (0, "Also matches vector 1", 1, "Other Doc", _basis_vec(1)),
        ],
    )

    with patch("routers.search.embed_query", return_value=_basis_vec(1)) as mock_q:
        resp = client.post(
            f"/workspaces/{ws_id}/search/vector",
            json={"query": "cosine similarity", "top_k": 2},
            headers={"Authorization": f"Bearer {token}"},
        )

    mock_q.assert_called_once_with("cosine similarity")
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert data["query"] == "cosine similarity"
    assert len(data["results"]) == 2
    assert all(r["score"] == 1.0 for r in data["results"])

    # Filter to doc1_id only
    with patch("routers.search.embed_query", return_value=_basis_vec(1)):
        filtered = client.post(
            f"/workspaces/{ws_id}/search/vector",
            json={"query": "cosine similarity", "top_k": 5, "document_id": doc1_id},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert filtered.status_code == status.HTTP_200_OK
    results = filtered.json()["results"]
    assert len(results) == 2
    assert results[0]["document_id"] == doc1_id
    assert results[0]["content"] == "Pgvector cosine similarity"
    assert results[0]["page_number"] == 2
    assert results[0]["section_heading"] == "Vectors"
    assert results[0]["score"] > results[1]["score"]


def test_vector_search_empty_workspace_returns_empty_list():
    """Workspace with 0 indexed chunks returns 200 with results=[]."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)

    with patch("routers.search.embed_query", return_value=_basis_vec(0)):
        resp = client.post(
            f"/workspaces/{ws_id}/search/vector",
            json={"query": "anything"},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert resp.status_code == status.HTTP_200_OK
    assert resp.json() == {"query": "anything", "results": []}


def test_vector_search_blank_query_and_invalid_top_k_return_422():
    """Blank/whitespace queries and out-of-range top_k return 422 without calling embed_query."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)

    with patch("routers.search.embed_query", MagicMock()) as mock_q:
        for bad_payload in [
            {"query": ""},
            {"query": "   \t\n  "},
            {"query": "valid", "top_k": 0},
            {"query": "valid", "top_k": 51},
        ]:
            resp = client.post(
                f"/workspaces/{ws_id}/search/vector",
                json=bad_payload,
                headers={"Authorization": f"Bearer {token}"},
            )
            assert resp.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    mock_q.assert_not_called()


def test_vector_search_cross_user_404_and_unauthenticated_401():
    """Cross-user search returns 404; unauthenticated returns 401."""
    alice_token = _make_user("alice@example.com")
    bob_token = _make_user("bob@example.com")
    ws_alice = _make_workspace(alice_token)
    _seed_doc_with_chunks(
        ws_alice,
        "secret.pdf",
        [(0, "Secret chunk", 1, None, _basis_vec(0))],
    )

    unauth = client.post(
        f"/workspaces/{ws_alice}/search/vector",
        json={"query": "secret"},
    )
    assert unauth.status_code == status.HTTP_401_UNAUTHORIZED

    with patch("routers.search.embed_query", MagicMock()) as mock_q:
        cross = client.post(
            f"/workspaces/{ws_alice}/search/vector",
            json={"query": "secret"},
            headers={"Authorization": f"Bearer {bob_token}"},
        )
    assert cross.status_code == status.HTTP_404_NOT_FOUND
    mock_q.assert_not_called()
