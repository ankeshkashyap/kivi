"""Offline tests for follow-up query rewriting and grounded chat turns (Day 8, Subgoal 3)."""

from __future__ import annotations

import json
import uuid
from unittest.mock import MagicMock, patch

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy import select

from config import settings
from conftest import TestingSessionLocal
from generation.citations import (
    CITATION_RESPONSE_SCHEMA,
    CITATION_SYSTEM_INSTRUCTION,
)
from generation.llm_client import LLMRateLimitError, LLMUnavailableError
from main import app
from models import Citation, Document, DocumentChunk, Message
from retrieval.reranker import clear_reranker_cache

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


def _make_workspace(token: str, name: str = "Chat RAG WS") -> str:
    resp = client.post(
        "/workspaces",
        json={"name": name},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == status.HTTP_201_CREATED
    return resp.json()["id"]


def _make_conversation(token: str, ws_id: str, title: str | None = None) -> str:
    payload = {"title": title} if title is not None else {}
    resp = client.post(
        f"/workspaces/{ws_id}/conversations",
        json=payload,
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
            file_size_bytes=512,
            storage_path=f"storage/uploads/{workspace_id}/{filename}",
            content_hash="f" * 64,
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


def test_chat_first_turn_skips_rewriter_persists_and_auto_titles():
    """First turn skips query rewriter, answers from evidence, persists, and auto-titles."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)
    conv_id = _make_conversation(token, ws_id)
    doc_id = _seed_doc_with_chunks(
        ws_id,
        "cnn_paper.pdf",
        [(0, "CNNs use spatial convolutions and ReLU activations.", 4, "CNN", _basis_vec(1))],
    )

    fake_encoder = MagicMock()
    fake_encoder.predict.return_value = [0.92]

    with (
        patch("routers.chat.embed_query", return_value=_basis_vec(1)),
        patch("retrieval.reranker.CrossEncoder", return_value=fake_encoder),
        patch(
            "generation.chat_service.generate_text",
            return_value="CNNs use spatial convolutions (cnn_paper.pdf, p. 4).",
        ) as mock_gen,
        patch("generation.query_rewriter.generate_text") as mock_rewrite_gen,
    ):
        resp = client.post(
            f"/workspaces/{ws_id}/conversations/{conv_id}/messages",
            json={"question": "How do CNNs work in this paper?"},
            headers={"Authorization": f"Bearer {token}"},
        )

    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert data["query_rewritten"] is False
    assert data["standalone_query"] == "How do CNNs work in this paper?"
    assert data["insufficient_evidence"] is False
    assert data["assistant_message"]["content"] == "CNNs use spatial convolutions (cnn_paper.pdf, p. 4)."
    assert len(data["evidence"]) == 1
    assert data["evidence"][0]["document_id"] == doc_id
    assert data["evidence"][0]["document_title"] == "cnn_paper.pdf"

    # First turn must skip rewriter LLM call (1 Gemini call total)
    mock_rewrite_gen.assert_not_called()
    mock_gen.assert_called_once()

    # Auto-title updated from "New Conversation" and both messages persisted
    detail = client.get(
        f"/workspaces/{ws_id}/conversations/{conv_id}",
        headers={"Authorization": f"Bearer {token}"},
    ).json()
    assert detail["title"] == "How do CNNs work in this paper?"
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]


def test_chat_multi_turn_rewrites_follow_up_and_handles_rewriter_429_fallback():
    """Follow-up turn rewrites query using history; rewriter 429 falls back cleanly."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)
    conv_id = _make_conversation(token, ws_id, title="CNN Study")
    _seed_doc_with_chunks(
        ws_id,
        "cnn_paper.pdf",
        [(0, "CNN limitations include high compute cost.", 7, "Limitations", _basis_vec(1))],
    )

    fake_encoder = MagicMock()
    fake_encoder.predict.return_value = [0.9]

    # Turn 1
    with (
        patch("routers.chat.embed_query", return_value=_basis_vec(1)),
        patch("retrieval.reranker.CrossEncoder", return_value=fake_encoder),
        patch("generation.chat_service.generate_text", return_value="CNNs are convolutional networks."),
    ):
        r1 = client.post(
            f"/workspaces/{ws_id}/conversations/{conv_id}/messages",
            json={"question": "What are CNNs?"},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert r1.status_code == status.HTTP_200_OK

    # Turn 2: follow-up rewritten
    with (
        patch("routers.chat.embed_query", return_value=_basis_vec(1)) as mock_embed,
        patch("retrieval.reranker.CrossEncoder", return_value=fake_encoder),
        patch(
            "generation.query_rewriter.generate_text",
            return_value="What are the limitations of CNNs?",
        ),
        patch(
            "generation.chat_service.generate_text",
            return_value="High compute cost (cnn_paper.pdf, p. 7).",
        ),
    ):
        r2 = client.post(
            f"/workspaces/{ws_id}/conversations/{conv_id}/messages",
            json={"question": "What are its limitations?"},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert r2.status_code == status.HTTP_200_OK
    d2 = r2.json()
    assert d2["query_rewritten"] is True
    assert d2["standalone_query"] == "What are the limitations of CNNs?"
    mock_embed.assert_called_once_with("What are the limitations of CNNs?")

    # Turn 3: rewriter hits 429 -> falls back to original question and still answers
    with (
        patch("routers.chat.embed_query", return_value=_basis_vec(1)),
        patch("retrieval.reranker.CrossEncoder", return_value=fake_encoder),
        patch(
            "generation.query_rewriter.generate_text",
            side_effect=LLMRateLimitError("429"),
        ),
        patch("generation.chat_service.generate_text", return_value="Fallback answer."),
    ):
        r3 = client.post(
            f"/workspaces/{ws_id}/conversations/{conv_id}/messages",
            json={"question": "Tell me more"},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert r3.status_code == status.HTTP_200_OK
    assert r3.json()["query_rewritten"] is False
    assert r3.json()["standalone_query"] == "Tell me more"


def test_chat_empty_workspace_abstains_without_calling_gemini():
    """Empty workspace returns 200 insufficient_evidence=True without calling Gemini."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)
    conv_id = _make_conversation(token, ws_id)

    with (
        patch("routers.chat.embed_query", return_value=_basis_vec(0)),
        patch("generation.chat_service.generate_text") as mock_gen,
    ):
        resp = client.post(
            f"/workspaces/{ws_id}/conversations/{conv_id}/messages",
            json={"question": "What is inside?"},
            headers={"Authorization": f"Bearer {token}"},
        )

    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert data["insufficient_evidence"] is True
    assert data["evidence"] == []
    mock_gen.assert_not_called()


def test_chat_generation_errors_do_not_corrupt_db_and_respect_document_filter():
    """Gemini 429 -> 429 and 503 -> 503 without persisting orphaned messages; document_id filters."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)
    conv_id = _make_conversation(token, ws_id)
    doc1_id = _seed_doc_with_chunks(
        ws_id,
        "doc1.pdf",
        [(0, "Doc 1 fact about RRF", 1, "Doc1", _basis_vec(1))],
    )
    _seed_doc_with_chunks(
        ws_id,
        "doc2.pdf",
        [(0, "Doc 2 fact about RRF", 1, "Doc2", _basis_vec(1))],
    )

    fake_encoder = MagicMock()
    fake_encoder.predict.return_value = [0.85]

    # 429 from answer synthesis -> 429, 0 messages persisted
    with (
        patch("routers.chat.embed_query", return_value=_basis_vec(1)),
        patch("retrieval.reranker.CrossEncoder", return_value=fake_encoder),
        patch("generation.chat_service.generate_text", side_effect=LLMRateLimitError("429")),
    ):
        r429 = client.post(
            f"/workspaces/{ws_id}/conversations/{conv_id}/messages",
            json={"question": "Explain RRF", "document_id": doc1_id},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert r429.status_code == status.HTTP_429_TOO_MANY_REQUESTS

    # 503 from answer synthesis -> 503, 0 messages persisted
    with (
        patch("routers.chat.embed_query", return_value=_basis_vec(1)),
        patch("retrieval.reranker.CrossEncoder", return_value=fake_encoder),
        patch("generation.chat_service.generate_text", side_effect=LLMUnavailableError("down")),
    ):
        r503 = client.post(
            f"/workspaces/{ws_id}/conversations/{conv_id}/messages",
            json={"question": "Explain RRF", "document_id": doc1_id},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert r503.status_code == status.HTTP_503_SERVICE_UNAVAILABLE

    db = TestingSessionLocal()
    try:
        msgs = db.execute(
            select(Message).where(Message.conversation_id == uuid.UUID(conv_id))
        ).scalars().all()
        assert msgs == []
    finally:
        db.close()

    # Successful call with document_id filter -> only doc1_id evidence returned
    with (
        patch("routers.chat.embed_query", return_value=_basis_vec(1)),
        patch("retrieval.reranker.CrossEncoder", return_value=fake_encoder),
        patch("generation.chat_service.generate_text", return_value="RRF answer."),
    ):
        ok = client.post(
            f"/workspaces/{ws_id}/conversations/{conv_id}/messages",
            json={"question": "Explain RRF", "document_id": doc1_id},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert ok.status_code == status.HTTP_200_OK
    assert [e["document_id"] for e in ok.json()["evidence"]] == [doc1_id]


def test_chat_validation_auth_and_isolation():
    """Blank question -> 422; unauth -> 401; cross-user/missing -> 404."""
    alice_token = _make_user("alice@example.com")
    bob_token = _make_user("bob@example.com")
    ws_alice = _make_workspace(alice_token)
    conv_id = _make_conversation(alice_token, ws_alice)

    assert (
        client.post(
            f"/workspaces/{ws_alice}/conversations/{conv_id}/messages",
            json={"question": "   "},
            headers={"Authorization": f"Bearer {alice_token}"},
        ).status_code
        == status.HTTP_422_UNPROCESSABLE_CONTENT
    )
    assert (
        client.post(
            f"/workspaces/{ws_alice}/conversations/{conv_id}/messages",
            json={"question": "Hello"},
        ).status_code
        == status.HTTP_401_UNAUTHORIZED
    )
    assert (
        client.post(
            f"/workspaces/{ws_alice}/conversations/{conv_id}/messages",
            json={"question": "Hello"},
            headers={"Authorization": f"Bearer {bob_token}"},
        ).status_code
        == status.HTTP_404_NOT_FOUND
    )
    assert (
        client.post(
            f"/workspaces/{ws_alice}/conversations/{uuid.uuid4()}/messages",
            json={"question": "Hello"},
            headers={"Authorization": f"Bearer {alice_token}"},
        ).status_code
        == status.HTTP_404_NOT_FOUND
    )


def test_chat_structured_json_persists_verified_citations_and_strips_fabricated():
    """Structured JSON persists verified citations, strips fake indices, and surfaces in GET."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)
    conv_id = _make_conversation(token, ws_id)
    doc_id = _seed_doc_with_chunks(
        ws_id,
        "paper.pdf",
        [(0, "RRF fuses dense and lexical rankings.", 5, "Fusion", _basis_vec(1))],
    )

    fake_encoder = MagicMock()
    fake_encoder.predict.return_value = [0.95]

    structured_json = json.dumps(
        {
            "answer": "RRF fuses dense and lexical rankings [1].",
            "insufficient_evidence": False,
            "citations": [
                {"evidence_index": 1, "quote": "RRF fuses dense and lexical rankings."},
                {"evidence_index": 99, "quote": "Fabricated citation."},
            ],
        }
    )

    with (
        patch("routers.chat.embed_query", return_value=_basis_vec(1)),
        patch("retrieval.reranker.CrossEncoder", return_value=fake_encoder),
        patch("generation.chat_service.generate_text", return_value=structured_json) as mock_gen,
    ):
        resp = client.post(
            f"/workspaces/{ws_id}/conversations/{conv_id}/messages",
            json={"question": "What does RRF do?"},
            headers={"Authorization": f"Bearer {token}"},
        )

    assert resp.status_code == status.HTTP_200_OK
    gen_kwargs = mock_gen.call_args[1]
    assert gen_kwargs["system_instruction"] == CITATION_SYSTEM_INSTRUCTION
    assert gen_kwargs["response_mime_type"] == "application/json"
    assert gen_kwargs["response_schema"] == CITATION_RESPONSE_SCHEMA

    data = resp.json()
    assert data["assistant_message"]["content"] == "RRF fuses dense and lexical rankings [1]."
    assert len(data["citations"]) == 1
    assert data["citations"][0]["document_id"] == doc_id
    assert data["citations"][0]["document_title"] == "paper.pdf"
    assert data["citations"][0]["page_number"] == 5
    assert data["assistant_message"]["citations"] == data["citations"]

    # History endpoint returns persisted citations on assistant message and [] on user
    history = client.get(
        f"/workspaces/{ws_id}/conversations/{conv_id}",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert history.status_code == status.HTTP_200_OK
    msgs = history.json()["messages"]
    assert msgs[0]["citations"] == []
    assert len(msgs[1]["citations"]) == 1
    assert msgs[1]["citations"][0]["evidence_index"] == 1


def test_chat_structured_insufficient_evidence_and_error_rollback_citations():
    """Model insufficient_evidence=True persists [] citations; 429/503 leaves 0 citations."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)
    conv_id = _make_conversation(token, ws_id)
    _seed_doc_with_chunks(
        ws_id,
        "paper.pdf",
        [(0, "Unrelated paragraph.", 1, "Intro", _basis_vec(1))],
    )

    fake_encoder = MagicMock()
    fake_encoder.predict.return_value = [0.6]

    # 429 error leaves 0 messages and 0 citations
    with (
        patch("routers.chat.embed_query", return_value=_basis_vec(1)),
        patch("retrieval.reranker.CrossEncoder", return_value=fake_encoder),
        patch("generation.chat_service.generate_text", side_effect=LLMRateLimitError("429")),
    ):
        r429 = client.post(
            f"/workspaces/{ws_id}/conversations/{conv_id}/messages",
            json={"question": "Missing fact?"},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert r429.status_code == status.HTTP_429_TOO_MANY_REQUESTS

    db = TestingSessionLocal()
    try:
        assert db.execute(select(Message)).scalars().all() == []
        assert db.execute(select(Citation)).scalars().all() == []
    finally:
        db.close()

    # insufficient_evidence=True from structured JSON persists 0 citations
    insufficient_json = json.dumps(
        {
            "answer": "The document does not mention that topic.",
            "insufficient_evidence": True,
            "citations": [],
        }
    )
    with (
        patch("routers.chat.embed_query", return_value=_basis_vec(1)),
        patch("retrieval.reranker.CrossEncoder", return_value=fake_encoder),
        patch("generation.chat_service.generate_text", return_value=insufficient_json),
    ):
        ok = client.post(
            f"/workspaces/{ws_id}/conversations/{conv_id}/messages",
            json={"question": "Missing fact?"},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert ok.status_code == status.HTTP_200_OK
    assert ok.json()["insufficient_evidence"] is True
    assert ok.json()["citations"] == []
