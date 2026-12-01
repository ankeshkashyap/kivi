"""Offline tests for workspace-isolated lexical search (Day 6, Subgoal 2)."""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock

from fastapi import status
from fastapi.testclient import TestClient

from conftest import TestingSessionLocal
from main import app
from models import Document, DocumentChunk
from retrieval.search import lexical_search_chunks

client = TestClient(app)


def _make_user(email: str) -> str:
    reg = client.post("/auth/register", json={"email": email, "password": "Pass123!"})
    assert reg.status_code == status.HTTP_201_CREATED
    login = client.post("/auth/login", json={"email": email, "password": "Pass123!"})
    return login.json()["access_token"]


def _make_workspace(token: str, name: str = "Lexical WS") -> str:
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
    items: list[tuple[int, str, int | None, str | None]],
) -> str:
    db = TestingSessionLocal()
    try:
        ws_uuid = uuid.UUID(workspace_id)
        doc = Document(
            workspace_id=ws_uuid,
            filename=filename,
            file_type="pdf",
            file_size_bytes=256,
            storage_path=f"storage/uploads/{workspace_id}/{filename}",
            content_hash="c" * 64,
            status="completed",
        )
        db.add(doc)
        db.flush()

        for idx, content, page, heading in items:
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
                )
            )
        db.commit()
        return str(doc.id)
    finally:
        db.close()


def test_lexical_search_ranking_acronyms_and_document_filter():
    """POST /search/lexical ranks by term coverage/heading and filters by document_id."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)

    doc1_id = _seed_doc_with_chunks(
        ws_id,
        "nn.pdf",
        [
            (0, "Unrelated introduction to databases.", 1, "Intro"),
            (1, "A CNN uses convolution layers.", 2, "Architecture"),
            (2, "CNN with ReLU activation and pooling layers.", 3, "CNN ReLU"),
        ],
    )
    _seed_doc_with_chunks(
        ws_id,
        "other.pdf",
        [
            (0, "ReLU prevents vanishing gradients in CNN models.", 1, "Activations"),
        ],
    )

    resp = client.post(
        f"/workspaces/{ws_id}/search/lexical",
        json={"query": "CNN ReLU", "top_k": 5},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert data["query"] == "CNN ReLU"
    assert len(data["results"]) == 3
    # Chunks matching both CNN and ReLU outrank the CNN-only chunk
    assert data["results"][0]["document_id"] == doc1_id
    assert data["results"][0]["chunk_index"] == 2
    assert data["results"][0]["section_heading"] == "CNN ReLU"
    assert data["results"][2]["chunk_index"] == 1
    assert data["results"][0]["score"] > data["results"][2]["score"]

    # Filter to doc1_id only
    filtered = client.post(
        f"/workspaces/{ws_id}/search/lexical",
        json={"query": "ReLU", "top_k": 5, "document_id": doc1_id},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert filtered.status_code == status.HTTP_200_OK
    results = filtered.json()["results"]
    assert len(results) == 1
    assert results[0]["document_id"] == doc1_id
    assert results[0]["chunk_index"] == 2


def test_lexical_search_punctuation_heavy_and_empty_match():
    """Punctuation-heavy queries and unmatched queries return 200 without errors."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)
    _seed_doc_with_chunks(
        ws_id,
        "cnn.pdf",
        [(0, "CNN layers apply ReLU and max pooling.", 1, "Layers")],
    )

    punct = client.post(
        f"/workspaces/{ws_id}/search/lexical",
        json={"query": '"CNN (ReLU) & pooling?"'},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert punct.status_code == status.HTTP_200_OK
    assert len(punct.json()["results"]) == 1

    punct_only = client.post(
        f"/workspaces/{ws_id}/search/lexical",
        json={"query": "??? !!!"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert punct_only.status_code == status.HTTP_200_OK
    assert punct_only.json()["results"] == []

    no_match = client.post(
        f"/workspaces/{ws_id}/search/lexical",
        json={"query": "quantum entanglement"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert no_match.status_code == status.HTTP_200_OK
    assert no_match.json() == {"query": "quantum entanglement", "results": []}


def test_lexical_search_validation_422():
    """Blank/whitespace query and out-of-range top_k return 422."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)

    for bad_payload in [
        {"query": ""},
        {"query": "   \t\n  "},
        {"query": "valid", "top_k": 0},
        {"query": "valid", "top_k": 51},
    ]:
        resp = client.post(
            f"/workspaces/{ws_id}/search/lexical",
            json=bad_payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


def test_lexical_search_cross_user_404_missing_404_and_unauthenticated_401():
    """Cross-user or missing workspace returns 404; unauthenticated returns 401."""
    alice_token = _make_user("alice@example.com")
    bob_token = _make_user("bob@example.com")
    ws_alice = _make_workspace(alice_token)
    _seed_doc_with_chunks(
        ws_alice,
        "secret.pdf",
        [(0, "Confidential ReLU weights", 1, None)],
    )

    unauth = client.post(
        f"/workspaces/{ws_alice}/search/lexical",
        json={"query": "Confidential"},
    )
    assert unauth.status_code == status.HTTP_401_UNAUTHORIZED

    cross = client.post(
        f"/workspaces/{ws_alice}/search/lexical",
        json={"query": "Confidential"},
        headers={"Authorization": f"Bearer {bob_token}"},
    )
    assert cross.status_code == status.HTTP_404_NOT_FOUND

    missing = client.post(
        f"/workspaces/{uuid.uuid4()}/search/lexical",
        json={"query": "Confidential"},
        headers={"Authorization": f"Bearer {alice_token}"},
    )
    assert missing.status_code == status.HTTP_404_NOT_FOUND


def test_lexical_search_postgresql_branch_uses_parameterized_fts():
    """PostgreSQL branch executes parameterized websearch_to_tsquery + ts_rank_cd."""
    ws_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    chunk_id = uuid.uuid4()

    mock_db = MagicMock()
    mock_db.bind.dialect.name = "postgresql"
    mock_db.execute.return_value.mappings.return_value.all.return_value = [
        {
            "id": chunk_id,
            "document_id": doc_id,
            "chunk_index": 0,
            "page_number": 1,
            "section_heading": "FTS",
            "content": "PostgreSQL FTS content",
            "score": 0.75,
        }
    ]

    results = lexical_search_chunks(
        db=mock_db,
        workspace_id=ws_id,
        query='CNN "ReLU" & pooling?',
        top_k=1,
        document_id=doc_id,
    )

    assert len(results) == 1
    assert results[0].chunk_id == chunk_id
    assert results[0].score == 0.75
    assert mock_db.execute.call_count == 1

    stmt, params = mock_db.execute.call_args[0]
    sql_text = str(stmt)
    assert "websearch_to_tsquery('english', :query)" in sql_text
    assert "ts_rank_cd(search_vector, websearch_to_tsquery('english', :query))" in sql_text
    assert "workspace_id = :workspace_id" in sql_text
    assert "document_id = :document_id" in sql_text
    assert params == {
        "workspace_id": ws_id,
        "query": 'CNN "ReLU" & pooling?',
        "limit": 1,
        "document_id": doc_id,
    }


def test_lexical_search_postgresql_skips_relaxed_when_strict_fills_top_k():
    """Relaxed OR fallback is not executed when strict AND returns >= top_k rows."""
    ws_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    c1, c2 = uuid.uuid4(), uuid.uuid4()

    mock_db = MagicMock()
    mock_db.bind.dialect.name = "postgresql"
    mock_db.execute.return_value.mappings.return_value.all.return_value = [
        {
            "id": c1,
            "document_id": doc_id,
            "chunk_index": 0,
            "page_number": 1,
            "section_heading": "A",
            "content": "Strict match 1",
            "score": 0.9,
        },
        {
            "id": c2,
            "document_id": doc_id,
            "chunk_index": 1,
            "page_number": 1,
            "section_heading": "B",
            "content": "Strict match 2",
            "score": 0.8,
        },
    ]

    results = lexical_search_chunks(
        db=mock_db,
        workspace_id=ws_id,
        query="CNN ReLU",
        top_k=2,
    )

    assert [r.chunk_id for r in results] == [c1, c2]
    assert mock_db.execute.call_count == 1


def test_lexical_search_postgresql_relaxed_fallback_fills_remaining_slots():
    """When strict AND returns < top_k, relaxed OR fills remaining slots without duplicates."""
    ws_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    c_strict = uuid.uuid4()
    c_rel1 = uuid.uuid4()
    c_rel2 = uuid.uuid4()

    strict_res = MagicMock()
    strict_res.mappings.return_value.all.return_value = [
        {
            "id": c_strict,
            "document_id": doc_id,
            "chunk_index": 2,
            "page_number": 1,
            "section_heading": "Strict",
            "content": "CNN and ReLU together",
            "score": 0.5,
        }
    ]
    relaxed_res = MagicMock()
    relaxed_res.mappings.return_value.all.return_value = [
        {
            "id": c_rel1,
            "document_id": doc_id,
            "chunk_index": 0,
            "page_number": 1,
            "section_heading": "Relaxed 1",
            "content": "CNN only",
            "score": 0.9,
        },
        {
            "id": c_rel2,
            "document_id": doc_id,
            "chunk_index": 1,
            "page_number": 2,
            "section_heading": "Relaxed 2",
            "content": "ReLU only",
            "score": 0.7,
        },
    ]

    mock_db = MagicMock()
    mock_db.bind.dialect.name = "postgresql"
    mock_db.execute.side_effect = [strict_res, relaxed_res]

    results = lexical_search_chunks(
        db=mock_db,
        workspace_id=ws_id,
        query="CNN ReLU",
        top_k=3,
    )

    assert mock_db.execute.call_count == 2
    # Strict match stays ahead of relaxed matches even if relaxed ts_rank_cd is higher
    assert [r.chunk_id for r in results] == [c_strict, c_rel1, c_rel2]

    relaxed_stmt, relaxed_params = mock_db.execute.call_args_list[1][0]
    relaxed_sql = str(relaxed_stmt)
    assert "replace(plainto_tsquery('english', :query)::text, ' & ', ' | ')::tsquery" in relaxed_sql
    assert "NOT (id = ANY(:exclude_ids))" in relaxed_sql
    assert relaxed_params == {
        "workspace_id": ws_id,
        "query": "CNN ReLU",
        "limit": 2,
        "exclude_ids": [c_strict],
    }
