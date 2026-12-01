"""Offline tests for workspace-isolated conversation & message CRUD (Day 8, Subgoal 1)."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy import select, text

from conftest import TestingSessionLocal
from main import app
from models import Citation, Conversation, Document, DocumentChunk, Message

client = TestClient(app)


def _make_user(email: str) -> str:
    reg = client.post("/auth/register", json={"email": email, "password": "Pass123!"})
    assert reg.status_code == status.HTTP_201_CREATED
    login = client.post("/auth/login", json={"email": email, "password": "Pass123!"})
    return login.json()["access_token"]


def _make_workspace(token: str, name: str = "Chat WS") -> str:
    resp = client.post(
        "/workspaces",
        json={"name": name},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == status.HTTP_201_CREATED
    return resp.json()["id"]


def test_create_conversation_default_blank_and_custom_title():
    """POST /conversations creates conversations with custom or default title."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)

    r_custom = client.post(
        f"/workspaces/{ws_id}/conversations",
        json={"title": "  RAG Architecture  "},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r_custom.status_code == status.HTTP_201_CREATED
    assert r_custom.json()["title"] == "RAG Architecture"
    assert r_custom.json()["workspace_id"] == ws_id

    r_blank = client.post(
        f"/workspaces/{ws_id}/conversations",
        json={"title": "   "},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r_blank.status_code == status.HTTP_201_CREATED
    assert r_blank.json()["title"] == "New Conversation"

    r_empty = client.post(
        f"/workspaces/{ws_id}/conversations",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r_empty.status_code == status.HTTP_201_CREATED
    assert r_empty.json()["title"] == "New Conversation"


def test_list_conversations_ordered_by_updated_at_desc():
    """GET /conversations returns workspace conversations ordered by updated_at desc."""
    token = _make_user("alice@example.com")
    ws1 = _make_workspace(token, "WS 1")
    ws2 = _make_workspace(token, "WS 2")

    c1 = client.post(
        f"/workspaces/{ws1}/conversations",
        json={"title": "Older"},
        headers={"Authorization": f"Bearer {token}"},
    ).json()["id"]
    c2 = client.post(
        f"/workspaces/{ws1}/conversations",
        json={"title": "Newer"},
        headers={"Authorization": f"Bearer {token}"},
    ).json()["id"]
    client.post(
        f"/workspaces/{ws2}/conversations",
        json={"title": "Other WS"},
        headers={"Authorization": f"Bearer {token}"},
    )

    # Set explicit timestamps to guarantee deterministic ordering check
    db = TestingSessionLocal()
    try:
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
        conv1 = db.get(Conversation, uuid.UUID(c1))
        conv2 = db.get(Conversation, uuid.UUID(c2))
        assert conv1 is not None and conv2 is not None
        conv1.updated_at = t0
        conv2.updated_at = t0 + timedelta(minutes=5)
        db.commit()
    finally:
        db.close()

    resp = client.get(
        f"/workspaces/{ws1}/conversations",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == status.HTTP_200_OK
    items = resp.json()
    assert [item["id"] for item in items] == [c2, c1]


def test_get_conversation_detail_with_ordered_messages_and_delete_cascade():
    """GET detail returns chronological messages; DELETE cascades to messages."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)
    conv_id = client.post(
        f"/workspaces/{ws_id}/conversations",
        json={"title": "Thread"},
        headers={"Authorization": f"Bearer {token}"},
    ).json()["id"]

    db = TestingSessionLocal()
    try:
        t0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
        db.add_all(
            [
                Message(
                    conversation_id=uuid.UUID(conv_id),
                    role="assistant",
                    content="RRF combines vector and lexical ranks.",
                    standalone_query=None,
                    created_at=t0 + timedelta(seconds=5),
                ),
                Message(
                    conversation_id=uuid.UUID(conv_id),
                    role="user",
                    content="What is RRF?",
                    standalone_query="What is Reciprocal Rank Fusion?",
                    created_at=t0,
                ),
            ]
        )
        db.commit()
    finally:
        db.close()

    detail = client.get(
        f"/workspaces/{ws_id}/conversations/{conv_id}",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert detail.status_code == status.HTTP_200_OK
    msgs = detail.json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[0]["standalone_query"] == "What is Reciprocal Rank Fusion?"

    deleted = client.delete(
        f"/workspaces/{ws_id}/conversations/{conv_id}",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert deleted.status_code == status.HTTP_204_NO_CONTENT

    after = client.get(
        f"/workspaces/{ws_id}/conversations/{conv_id}",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert after.status_code == status.HTTP_404_NOT_FOUND

    db = TestingSessionLocal()
    try:
        remaining = db.execute(
            select(Message).where(Message.conversation_id == uuid.UUID(conv_id))
        ).scalars().all()
        assert remaining == []
    finally:
        db.close()


def test_conversation_isolation_404_and_unauthenticated_401():
    """Cross-user, cross-workspace, and missing IDs return 404; unauth returns 401."""
    alice_token = _make_user("alice@example.com")
    bob_token = _make_user("bob@example.com")
    ws_alice_1 = _make_workspace(alice_token, "Alice WS 1")
    ws_alice_2 = _make_workspace(alice_token, "Alice WS 2")

    conv_id = client.post(
        f"/workspaces/{ws_alice_1}/conversations",
        json={"title": "Private"},
        headers={"Authorization": f"Bearer {alice_token}"},
    ).json()["id"]

    # Unauthenticated -> 401
    assert (
        client.get(f"/workspaces/{ws_alice_1}/conversations").status_code
        == status.HTTP_401_UNAUTHORIZED
    )
    assert (
        client.post(f"/workspaces/{ws_alice_1}/conversations").status_code
        == status.HTTP_401_UNAUTHORIZED
    )
    assert (
        client.get(f"/workspaces/{ws_alice_1}/conversations/{conv_id}").status_code
        == status.HTTP_401_UNAUTHORIZED
    )
    assert (
        client.delete(f"/workspaces/{ws_alice_1}/conversations/{conv_id}").status_code
        == status.HTTP_401_UNAUTHORIZED
    )

    # Cross-user -> 404
    bob_headers = {"Authorization": f"Bearer {bob_token}"}
    assert (
        client.get(f"/workspaces/{ws_alice_1}/conversations", headers=bob_headers).status_code
        == status.HTTP_404_NOT_FOUND
    )
    assert (
        client.get(
            f"/workspaces/{ws_alice_1}/conversations/{conv_id}",
            headers=bob_headers,
        ).status_code
        == status.HTTP_404_NOT_FOUND
    )
    assert (
        client.delete(
            f"/workspaces/{ws_alice_1}/conversations/{conv_id}",
            headers=bob_headers,
        ).status_code
        == status.HTTP_404_NOT_FOUND
    )

    # Mismatched workspace -> 404
    alice_headers = {"Authorization": f"Bearer {alice_token}"}
    assert (
        client.get(
            f"/workspaces/{ws_alice_2}/conversations/{conv_id}",
            headers=alice_headers,
        ).status_code
        == status.HTTP_404_NOT_FOUND
    )
    assert (
        client.delete(
            f"/workspaces/{ws_alice_2}/conversations/{conv_id}",
            headers=alice_headers,
        ).status_code
        == status.HTTP_404_NOT_FOUND
    )


def test_citation_persistence_ordering_and_cascades():
    """Citations persist ordered by evidence_index and respect CASCADE / SET NULL."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)
    conv_id = client.post(
        f"/workspaces/{ws_id}/conversations",
        json={"title": "Citations Thread"},
        headers={"Authorization": f"Bearer {token}"},
    ).json()["id"]

    db = TestingSessionLocal()
    try:
        db.execute(text("PRAGMA foreign_keys=ON"))
        ws_uuid = uuid.UUID(ws_id)
        doc = Document(
            workspace_id=ws_uuid,
            filename="paper.pdf",
            file_type="pdf",
            file_size_bytes=128,
            storage_path=f"storage/uploads/{ws_id}/paper.pdf",
            content_hash="a" * 64,
            status="completed",
        )
        db.add(doc)
        db.flush()

        chunk = DocumentChunk(
            document_id=doc.id,
            workspace_id=ws_uuid,
            chunk_index=0,
            content="RRF combines ranked lists.",
            page_number=2,
            section_heading="RRF",
            char_count=26,
            metadata_json={"source_type": "pdf"},
        )
        db.add(chunk)
        db.flush()

        user_msg = Message(
            conversation_id=uuid.UUID(conv_id),
            role="user",
            content="What is RRF?",
        )
        asst_msg = Message(
            conversation_id=uuid.UUID(conv_id),
            role="assistant",
            content="RRF combines lists [1][2].",
        )
        db.add_all([user_msg, asst_msg])
        db.flush()

        # Insert out of order to verify evidence_index ordering
        c2 = Citation(
            message_id=asst_msg.id,
            document_id=doc.id,
            chunk_id=chunk.id,
            evidence_index=2,
            document_title="paper.pdf",
            page_number=2,
            quote="Second quote",
        )
        c1 = Citation(
            message_id=asst_msg.id,
            document_id=doc.id,
            chunk_id=chunk.id,
            evidence_index=1,
            document_title="paper.pdf",
            page_number=2,
            quote="RRF combines ranked lists.",
        )
        db.add_all([c2, c1])
        db.commit()
        chunk_id = chunk.id
        c1_id = c1.id
    finally:
        db.execute(text("PRAGMA foreign_keys=OFF"))
        db.close()

    detail = client.get(
        f"/workspaces/{ws_id}/conversations/{conv_id}",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert detail.status_code == status.HTTP_200_OK
    msgs = detail.json()["messages"]
    assert msgs[0]["citations"] == []
    assert [c["evidence_index"] for c in msgs[1]["citations"]] == [1, 2]
    assert msgs[1]["citations"][0]["quote"] == "RRF combines ranked lists."

    # Deleting DocumentChunk sets Citation.chunk_id to NULL without deleting Citation
    db = TestingSessionLocal()
    try:
        db.execute(text("PRAGMA foreign_keys=ON"))
        chunk_row = db.get(DocumentChunk, chunk_id)
        assert chunk_row is not None
        db.delete(chunk_row)
        db.commit()

        cit_row = db.get(Citation, c1_id)
        assert cit_row is not None
        assert cit_row.chunk_id is None
    finally:
        db.execute(text("PRAGMA foreign_keys=OFF"))
        db.close()

    # Deleting Conversation cascades to Messages and Citations
    del_resp = client.delete(
        f"/workspaces/{ws_id}/conversations/{conv_id}",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert del_resp.status_code == status.HTTP_204_NO_CONTENT

    db = TestingSessionLocal()
    try:
        assert db.execute(select(Citation)).scalars().all() == []
    finally:
        db.close()
