"""Tests for the secure document upload endpoint (Subgoal 3).

Uses:
- SQLite in-memory via StaticPool (offline, no Postgres needed)
- tmp_path for UPLOAD_DIR so disk I/O is isolated per test
- unittest.mock to prevent real Celery .delay() calls
"""

from __future__ import annotations

import hashlib
import io
import uuid
from pathlib import Path
from unittest.mock import patch, MagicMock

import pymupdf
import pytest
from PIL import Image
from fastapi import status
from fastapi.testclient import TestClient

from config import Settings, settings
from conftest import TestingSessionLocal
from main import app
from models import Document, DocumentChunk, DocumentVisual, IngestionJob, User, Workspace
from routers.auth import create_access_token, get_current_user

client = TestClient(app)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def upload_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point settings.upload_dir at a fresh tmp_path for each test."""
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path / "uploads"))
    return tmp_path / "uploads"


def _make_user(email: str) -> dict:
    """Register + login a user, return {'token': ..., 'user_id': ...}."""
    reg = client.post("/auth/register", json={"email": email, "password": "Pass123!"})
    assert reg.status_code == status.HTTP_201_CREATED, reg.text
    user_id = reg.json()["id"]
    login = client.post("/auth/login", json={"email": email, "password": "Pass123!"})
    return {"token": login.json()["access_token"], "user_id": user_id}


def _make_workspace(token: str, name: str = "My WS") -> str:
    """Create a workspace and return its id."""
    resp = client.post(
        "/workspaces",
        json={"name": name},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == status.HTTP_201_CREATED, resp.text
    return resp.json()["id"]


def _upload(token: str, ws_id: str, filename: str, content: bytes) -> dict:
    return client.post(
        f"/workspaces/{ws_id}/documents",
        files={"file": (filename, io.BytesIO(content), "application/octet-stream")},
        headers={"Authorization": f"Bearer {token}"},
    )


# ---------------------------------------------------------------------------
# Happy-path: .txt upload
# ---------------------------------------------------------------------------


def test_upload_txt_happy_path(upload_dir: Path):
    """Valid .txt upload returns 202, creates DB records, fires delay()."""
    alice = _make_user("alice@example.com")
    ws_id = _make_workspace(alice["token"])

    with patch("routers.documents.process_document_task") as mock_task:
        mock_delay = MagicMock()
        mock_task.delay = mock_delay

        resp = _upload(alice["token"], ws_id, "notes.txt", b"Hello Kivi")

    assert resp.status_code == status.HTTP_202_ACCEPTED, resp.text
    data = resp.json()

    # Response shape
    doc = data["document"]
    job = data["job"]
    assert doc["filename"] == "notes.txt"
    assert doc["file_type"] == "txt"
    assert doc["file_size_bytes"] == len(b"Hello Kivi")
    assert doc["status"] == "queued"
    assert job["status"] == "queued"
    assert job["stage"] == "queued"
    assert uuid.UUID(doc["workspace_id"]) == uuid.UUID(ws_id)

    # File saved to disk
    ws_upload = upload_dir / ws_id
    saved_files = list(ws_upload.iterdir()) if ws_upload.exists() else []
    assert any("notes.txt" in p.name for p in saved_files), f"File not found in {saved_files}"

    # Celery .delay called with job id
    mock_delay.assert_called_once_with(job["id"])


# ---------------------------------------------------------------------------
# Happy-path: .pdf upload (valid magic bytes)
# ---------------------------------------------------------------------------


def test_upload_pdf_happy_path(upload_dir: Path):
    alice = _make_user("alice@example.com")
    ws_id = _make_workspace(alice["token"])

    # Minimal valid PDF magic bytes
    pdf_content = b"%PDF-1.4 fake pdf content"

    with patch("routers.documents.process_document_task") as mock_task:
        mock_task.delay = MagicMock()
        resp = _upload(alice["token"], ws_id, "report.pdf", pdf_content)

    assert resp.status_code == status.HTTP_202_ACCEPTED, resp.text
    assert resp.json()["document"]["file_type"] == "pdf"


# ---------------------------------------------------------------------------
# Cross-user 404 isolation
# ---------------------------------------------------------------------------


def test_upload_cross_user_404(upload_dir: Path):
    """User B cannot upload to User A's workspace."""
    alice = _make_user("alice@example.com")
    bob = _make_user("bob@example.com")

    ws_id = _make_workspace(alice["token"])

    with patch("routers.documents.process_document_task"):
        resp = _upload(bob["token"], ws_id, "evil.txt", b"I shouldn't be here")

    assert resp.status_code == status.HTTP_404_NOT_FOUND


# ---------------------------------------------------------------------------
# Unsupported extension → 400
# ---------------------------------------------------------------------------


def test_upload_unsupported_extension(upload_dir: Path):
    alice = _make_user("alice@example.com")
    ws_id = _make_workspace(alice["token"])

    with patch("routers.documents.process_document_task"):
        resp = _upload(alice["token"], ws_id, "malware.exe", b"MZ\x00\x00")

    assert resp.status_code == status.HTTP_400_BAD_REQUEST
    assert "Unsupported file type" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# Oversized file → 413
# ---------------------------------------------------------------------------


def test_upload_oversized_file(upload_dir: Path, monkeypatch: pytest.MonkeyPatch):
    """File larger than MAX_UPLOAD_SIZE_MB is rejected with 413."""
    alice = _make_user("alice@example.com")
    ws_id = _make_workspace(alice["token"])

    # Drop limit to 1 byte so we don't have to allocate 25 MB in a test
    monkeypatch.setattr(settings, "max_upload_size_mb", 0)  # 0 MB = 0 bytes allowed

    with patch("routers.documents.process_document_task"):
        resp = _upload(alice["token"], ws_id, "big.txt", b"X")

    assert resp.status_code == status.HTTP_413_CONTENT_TOO_LARGE


# ---------------------------------------------------------------------------
# Empty file → 400
# ---------------------------------------------------------------------------


def test_upload_empty_file(upload_dir: Path):
    alice = _make_user("alice@example.com")
    ws_id = _make_workspace(alice["token"])

    with patch("routers.documents.process_document_task"):
        resp = _upload(alice["token"], ws_id, "empty.txt", b"")

    assert resp.status_code == status.HTTP_400_BAD_REQUEST
    assert "empty" in resp.json()["detail"].lower()


# ---------------------------------------------------------------------------
# Path-traversal sanitization
# ---------------------------------------------------------------------------


def test_path_traversal_sanitized(upload_dir: Path):
    """../../evil.txt filename must be stored as 'evil.txt', never escaping UPLOAD_DIR."""
    alice = _make_user("alice@example.com")
    ws_id = _make_workspace(alice["token"])

    with patch("routers.documents.process_document_task"):
        resp = _upload(alice["token"], ws_id, "../../evil.txt", b"I'm evil")

    # Upload should succeed (txt is allowed)
    assert resp.status_code == status.HTTP_202_ACCEPTED, resp.text

    # Returned filename must not contain directory components
    filename = resp.json()["document"]["filename"]
    assert ".." not in filename
    assert "/" not in filename
    assert "\\" not in filename

    # Confirm file landed inside upload_dir (never escaped it)
    ws_upload = upload_dir / ws_id
    saved_files = list(ws_upload.iterdir()) if ws_upload.exists() else []
    assert len(saved_files) == 1
    assert saved_files[0].is_relative_to(upload_dir)


# ---------------------------------------------------------------------------
# Unauthenticated → 401
# ---------------------------------------------------------------------------


def test_upload_unauthenticated(upload_dir: Path):
    alice = _make_user("alice@example.com")
    ws_id = _make_workspace(alice["token"])

    resp = client.post(
        f"/workspaces/{ws_id}/documents",
        files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert resp.status_code == status.HTTP_401_UNAUTHORIZED


# ---------------------------------------------------------------------------
# List documents (Subgoal 4)
# ---------------------------------------------------------------------------


def test_list_documents_empty(upload_dir: Path):
    alice = _make_user("alice@example.com")
    ws_id = _make_workspace(alice["token"])

    resp = client.get(
        f"/workspaces/{ws_id}/documents",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert resp.status_code == status.HTTP_200_OK
    assert resp.json() == []


def test_list_documents_own_workspace_only(upload_dir: Path):
    alice = _make_user("alice@example.com")
    bob = _make_user("bob@example.com")
    ws_alice_1 = _make_workspace(alice["token"], "Alice WS 1")
    ws_alice_2 = _make_workspace(alice["token"], "Alice WS 2")
    ws_bob = _make_workspace(bob["token"], "Bob WS")

    with patch("routers.documents.process_document_task"):
        r1 = _upload(alice["token"], ws_alice_1, "doc1.txt", b"first")
        r2 = _upload(alice["token"], ws_alice_1, "doc2.txt", b"second")
        _upload(alice["token"], ws_alice_2, "other_ws.txt", b"other")
        _upload(bob["token"], ws_bob, "bob.txt", b"bob")

    assert r1.status_code == status.HTTP_202_ACCEPTED
    assert r2.status_code == status.HTTP_202_ACCEPTED

    resp = client.get(
        f"/workspaces/{ws_alice_1}/documents",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert resp.status_code == status.HTTP_200_OK
    docs = resp.json()
    assert len(docs) == 2
    assert {d["filename"] for d in docs} == {"doc1.txt", "doc2.txt"}


def test_list_documents_cross_user_404(upload_dir: Path):
    alice = _make_user("alice@example.com")
    bob = _make_user("bob@example.com")
    ws_alice = _make_workspace(alice["token"])

    resp = client.get(
        f"/workspaces/{ws_alice}/documents",
        headers={"Authorization": f"Bearer {bob['token']}"},
    )
    assert resp.status_code == status.HTTP_404_NOT_FOUND


# ---------------------------------------------------------------------------
# Job status polling (Subgoal 4)
# ---------------------------------------------------------------------------


def test_get_job_status_owner(upload_dir: Path):
    alice = _make_user("alice@example.com")
    ws_id = _make_workspace(alice["token"])

    with patch("routers.documents.process_document_task"):
        up = _upload(alice["token"], ws_id, "notes.txt", b"hello")

    job_id = up.json()["job"]["id"]
    doc_id = up.json()["document"]["id"]

    resp = client.get(
        f"/workspaces/{ws_id}/jobs/{job_id}",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert data["id"] == job_id
    assert data["document_id"] == doc_id
    assert data["workspace_id"] == ws_id
    assert data["status"] == "queued"
    assert data["stage"] == "queued"
    assert data["error_message"] is None
    assert data["retry_count"] == 0


def test_get_job_status_cross_user_and_mismatched_workspace_404(upload_dir: Path):
    alice = _make_user("alice@example.com")
    bob = _make_user("bob@example.com")
    ws_alice_1 = _make_workspace(alice["token"], "WS 1")
    ws_alice_2 = _make_workspace(alice["token"], "WS 2")

    with patch("routers.documents.process_document_task"):
        up = _upload(alice["token"], ws_alice_1, "notes.txt", b"hello")

    job_id = up.json()["job"]["id"]

    # Mismatched workspace belonging to the same user -> 404
    resp_mismatch = client.get(
        f"/workspaces/{ws_alice_2}/jobs/{job_id}",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert resp_mismatch.status_code == status.HTTP_404_NOT_FOUND

    # Another user -> 404
    resp_bob = client.get(
        f"/workspaces/{ws_alice_1}/jobs/{job_id}",
        headers={"Authorization": f"Bearer {bob['token']}"},
    )
    assert resp_bob.status_code == status.HTTP_404_NOT_FOUND

    # Nonexistent job -> 404
    resp_missing = client.get(
        f"/workspaces/{ws_alice_1}/jobs/{uuid.uuid4()}",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert resp_missing.status_code == status.HTTP_404_NOT_FOUND


# ---------------------------------------------------------------------------
# Delete document (Subgoal 4)
# ---------------------------------------------------------------------------


def test_delete_document_removes_db_job_and_file(upload_dir: Path):
    alice = _make_user("alice@example.com")
    ws_id = _make_workspace(alice["token"])

    with patch("routers.documents.process_document_task"):
        up = _upload(alice["token"], ws_id, "notes.txt", b"delete me")

    doc_id = up.json()["document"]["id"]
    job_id = up.json()["job"]["id"]

    ws_upload = upload_dir / ws_id
    assert len(list(ws_upload.iterdir())) == 1

    del_resp = client.delete(
        f"/workspaces/{ws_id}/documents/{doc_id}",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert del_resp.status_code == status.HTTP_204_NO_CONTENT

    # File removed from disk
    assert list(ws_upload.iterdir()) == []

    # Document no longer listed
    list_resp = client.get(
        f"/workspaces/{ws_id}/documents",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert list_resp.status_code == status.HTTP_200_OK
    assert list_resp.json() == []

    # Associated job also removed
    job_resp = client.get(
        f"/workspaces/{ws_id}/jobs/{job_id}",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert job_resp.status_code == status.HTTP_404_NOT_FOUND


def test_delete_document_missing_file_on_disk_still_succeeds(upload_dir: Path):
    alice = _make_user("alice@example.com")
    ws_id = _make_workspace(alice["token"])

    with patch("routers.documents.process_document_task"):
        up = _upload(alice["token"], ws_id, "notes.txt", b"delete me")

    doc_id = up.json()["document"]["id"]

    # Remove the file manually before calling DELETE
    for f in (upload_dir / ws_id).iterdir():
        f.unlink()

    del_resp = client.delete(
        f"/workspaces/{ws_id}/documents/{doc_id}",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert del_resp.status_code == status.HTTP_204_NO_CONTENT


def test_delete_document_cross_user_404(upload_dir: Path):
    alice = _make_user("alice@example.com")
    bob = _make_user("bob@example.com")
    ws_alice = _make_workspace(alice["token"])

    with patch("routers.documents.process_document_task"):
        up = _upload(alice["token"], ws_alice, "secret.txt", b"top secret")

    doc_id = up.json()["document"]["id"]

    resp = client.delete(
        f"/workspaces/{ws_alice}/documents/{doc_id}",
        headers={"Authorization": f"Bearer {bob['token']}"},
    )
    assert resp.status_code == status.HTTP_404_NOT_FOUND

    # Alice's document and file are still intact
    list_resp = client.get(
        f"/workspaces/{ws_alice}/documents",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert len(list_resp.json()) == 1


# ---------------------------------------------------------------------------
# DocumentChunk model, config validation, and delete cascade (Day 4, Subgoal 1)
# ---------------------------------------------------------------------------


def test_document_chunk_persistence(upload_dir: Path):
    """DocumentChunk rows persist with provenance and metadata_json."""
    alice = _make_user("alice@example.com")
    ws_id = _make_workspace(alice["token"])

    with patch("routers.documents.process_document_task"):
        up = _upload(alice["token"], ws_id, "notes.txt", b"chunk source")

    doc_id = uuid.UUID(up.json()["document"]["id"])
    ws_uuid = uuid.UUID(ws_id)

    db = TestingSessionLocal()
    try:
        chunk = DocumentChunk(
            document_id=doc_id,
            workspace_id=ws_uuid,
            chunk_index=0,
            content="chunk source",
            page_number=1,
            section_heading="Introduction",
            char_count=12,
            metadata_json={"source_type": "txt", "needs_ocr": False},
        )
        db.add(chunk)
        db.commit()
        db.refresh(chunk)

        assert chunk.id is not None
        assert chunk.document_id == doc_id
        assert chunk.workspace_id == ws_uuid
        assert chunk.chunk_index == 0
        assert chunk.page_number == 1
        assert chunk.section_heading == "Introduction"
        assert chunk.char_count == 12
        assert chunk.metadata_json == {"source_type": "txt", "needs_ocr": False}
        assert chunk.created_at is not None
    finally:
        db.close()


def test_delete_document_removes_associated_chunks(upload_dir: Path):
    """DELETE /documents/{id} removes all associated DocumentChunk rows."""
    alice = _make_user("alice@example.com")
    ws_id = _make_workspace(alice["token"])

    with patch("routers.documents.process_document_task"):
        up = _upload(alice["token"], ws_id, "notes.txt", b"multi chunk content")

    doc_id = uuid.UUID(up.json()["document"]["id"])
    ws_uuid = uuid.UUID(ws_id)

    db = TestingSessionLocal()
    try:
        for idx in range(3):
            db.add(
                DocumentChunk(
                    document_id=doc_id,
                    workspace_id=ws_uuid,
                    chunk_index=idx,
                    content=f"chunk {idx}",
                    page_number=idx + 1,
                    section_heading=None,
                    char_count=7,
                    metadata_json={"source_type": "txt"},
                )
            )
        db.commit()
        assert db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).count() == 3
    finally:
        db.close()

    del_resp = client.delete(
        f"/workspaces/{ws_id}/documents/{doc_id}",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert del_resp.status_code == status.HTTP_204_NO_CONTENT

    db = TestingSessionLocal()
    try:
        assert db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).count() == 0
    finally:
        db.close()


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        ("0", "10"),
        ("-100", "10"),
        ("100", "0"),
        ("100", "-5"),
        ("100", "100"),
        ("100", "150"),
    ],
)
def test_settings_rejects_invalid_chunk_config(
    monkeypatch: pytest.MonkeyPatch,
    chunk_size: str,
    chunk_overlap: str,
):
    """Settings rejects CHUNK_SIZE <= 0, CHUNK_OVERLAP <= 0, or CHUNK_OVERLAP >= CHUNK_SIZE."""
    monkeypatch.setenv("CHUNK_SIZE", chunk_size)
    monkeypatch.setenv("CHUNK_OVERLAP", chunk_overlap)
    with pytest.raises(ValueError):
        Settings()


# ---------------------------------------------------------------------------
# Chunk inspection endpoint (Day 4, Subgoal 4)
# ---------------------------------------------------------------------------


def test_list_document_chunks_empty_before_ingestion(upload_dir: Path):
    """GET /documents/{id}/chunks returns [] before ingestion runs."""
    alice = _make_user("alice@example.com")
    ws_id = _make_workspace(alice["token"])

    with patch("routers.documents.process_document_task"):
        up = _upload(alice["token"], ws_id, "notes.txt", b"hello")

    doc_id = up.json()["document"]["id"]
    resp = client.get(
        f"/workspaces/{ws_id}/documents/{doc_id}/chunks",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert resp.status_code == status.HTTP_200_OK
    assert resp.json() == []


def test_list_document_chunks_ordered_for_owner(upload_dir: Path):
    """GET /documents/{id}/chunks returns chunks ordered by chunk_index with page numbers."""
    alice = _make_user("alice@example.com")
    ws_id = _make_workspace(alice["token"])

    with patch("routers.documents.process_document_task"):
        up = _upload(alice["token"], ws_id, "notes.txt", b"hello")

    doc_id = uuid.UUID(up.json()["document"]["id"])
    ws_uuid = uuid.UUID(ws_id)

    db = TestingSessionLocal()
    try:
        # Insert out of order to verify ORDER BY chunk_index ASC
        for idx, page in [(2, 2), (0, 1), (1, 1)]:
            db.add(
                DocumentChunk(
                    document_id=doc_id,
                    workspace_id=ws_uuid,
                    chunk_index=idx,
                    content=f"chunk {idx}",
                    page_number=page,
                    section_heading="Section A",
                    char_count=7,
                    metadata_json={"source_type": "pdf"},
                )
            )
        db.commit()
    finally:
        db.close()

    resp = client.get(
        f"/workspaces/{ws_id}/documents/{doc_id}/chunks",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert resp.status_code == status.HTTP_200_OK
    chunks = resp.json()
    assert [c["chunk_index"] for c in chunks] == [0, 1, 2]
    assert [c["page_number"] for c in chunks] == [1, 1, 2]
    assert chunks[0]["section_heading"] == "Section A"
    assert chunks[0]["content"] == "chunk 0"


def test_list_document_chunks_cross_user_and_mismatched_workspace_404(upload_dir: Path):
    """GET /documents/{id}/chunks returns 404 for another user or mismatched workspace."""
    alice = _make_user("alice@example.com")
    bob = _make_user("bob@example.com")
    ws_alice_1 = _make_workspace(alice["token"], "WS 1")
    ws_alice_2 = _make_workspace(alice["token"], "WS 2")

    with patch("routers.documents.process_document_task"):
        up = _upload(alice["token"], ws_alice_1, "notes.txt", b"hello")

    doc_id = up.json()["document"]["id"]

    # Another user -> 404
    resp_bob = client.get(
        f"/workspaces/{ws_alice_1}/documents/{doc_id}/chunks",
        headers={"Authorization": f"Bearer {bob['token']}"},
    )
    assert resp_bob.status_code == status.HTTP_404_NOT_FOUND

    # Mismatched workspace -> 404
    resp_mismatch = client.get(
        f"/workspaces/{ws_alice_2}/documents/{doc_id}/chunks",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert resp_mismatch.status_code == status.HTTP_404_NOT_FOUND

    # Nonexistent document -> 404
    resp_missing = client.get(
        f"/workspaces/{ws_alice_1}/documents/{uuid.uuid4()}/chunks",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert resp_missing.status_code == status.HTTP_404_NOT_FOUND


# ---------------------------------------------------------------------------
# Embedding persistence & config validation (Day 5, Subgoal 1)
# ---------------------------------------------------------------------------


def test_document_chunk_embedding_persistence(upload_dir: Path):
    """DocumentChunk persists 384-dim embedding vectors and embedding_model on SQLite."""
    alice = _make_user("alice@example.com")
    ws_id = _make_workspace(alice["token"])

    with patch("routers.documents.process_document_task"):
        up = _upload(alice["token"], ws_id, "notes.txt", b"embedded chunk")

    doc_id = uuid.UUID(up.json()["document"]["id"])
    ws_uuid = uuid.UUID(ws_id)
    vector = [0.01 * (i % 10) for i in range(384)]

    db = TestingSessionLocal()
    try:
        chunk = DocumentChunk(
            document_id=doc_id,
            workspace_id=ws_uuid,
            chunk_index=0,
            content="embedded chunk",
            page_number=1,
            section_heading=None,
            char_count=14,
            metadata_json={"source_type": "txt"},
            embedding=vector,
            embedding_model="BAAI/bge-small-en-v1.5",
        )
        db.add(chunk)
        db.commit()
        db.refresh(chunk)

        assert chunk.embedding is not None
        assert len(chunk.embedding) == 384
        assert chunk.embedding[0] == pytest.approx(0.0)
        assert chunk.embedding_model == "BAAI/bge-small-en-v1.5"
    finally:
        db.close()


@pytest.mark.parametrize(
    ("model_name", "dim", "batch_size"),
    [
        ("BAAI/bge-small-en-v1.5", "0", "32"),
        ("BAAI/bge-small-en-v1.5", "-384", "32"),
        ("BAAI/bge-small-en-v1.5", "384", "0"),
        ("BAAI/bge-small-en-v1.5", "384", "-8"),
        ("   ", "384", "32"),
    ],
)
def test_settings_rejects_invalid_embedding_config(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    dim: str,
    batch_size: str,
):
    """Settings rejects EMBEDDING_DIM <= 0, EMBEDDING_BATCH_SIZE <= 0, or blank model name."""
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", model_name)
    monkeypatch.setenv("EMBEDDING_DIM", dim)
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", batch_size)
    with pytest.raises(ValueError):
        Settings()


# ---------------------------------------------------------------------------
# Retrieval config validation (Day 6, Subgoal 1)
# ---------------------------------------------------------------------------


def test_settings_retrieval_defaults(monkeypatch: pytest.MonkeyPatch):
    """Settings defaults RRF_K=60 and HYBRID_CANDIDATE_LIMIT=20 when unset."""
    monkeypatch.delenv("RRF_K", raising=False)
    monkeypatch.delenv("HYBRID_CANDIDATE_LIMIT", raising=False)
    cfg = Settings()
    assert cfg.rrf_k == 60
    assert cfg.hybrid_candidate_limit == 20


@pytest.mark.parametrize(
    ("rrf_k", "hybrid_candidate_limit"),
    [
        ("0", "20"),
        ("-60", "20"),
        ("60", "0"),
        ("60", "-5"),
    ],
)
def test_settings_rejects_invalid_retrieval_config(
    monkeypatch: pytest.MonkeyPatch,
    rrf_k: str,
    hybrid_candidate_limit: str,
):
    """Settings rejects RRF_K <= 0 or HYBRID_CANDIDATE_LIMIT <= 0."""
    monkeypatch.setenv("RRF_K", rrf_k)
    monkeypatch.setenv("HYBRID_CANDIDATE_LIMIT", hybrid_candidate_limit)
    with pytest.raises(ValueError):
        Settings()


# ---------------------------------------------------------------------------
# Evidence file & visual asset read routes (Day 14, Subgoal 1)
# ---------------------------------------------------------------------------


def test_get_document_file_happy_path_and_isolation(upload_dir: Path):
    """Owner streams original PDF bytes; non-owner receives 404; unauth receives 401."""
    alice = _make_user("alice@example.com")
    bob = _make_user("bob@example.com")
    ws_alice = _make_workspace(alice["token"])
    pdf_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n"

    with patch("routers.documents.process_document_task"):
        up = _upload(alice["token"], ws_alice, "report.pdf", pdf_bytes)
    doc_id = up.json()["document"]["id"]

    # Owner gets original bytes with PDF media type
    ok_resp = client.get(
        f"/workspaces/{ws_alice}/documents/{doc_id}/file",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert ok_resp.status_code == status.HTTP_200_OK
    assert ok_resp.headers["content-type"].startswith("application/pdf")
    assert ok_resp.content == pdf_bytes

    # Cross-user access -> 404 (no enumeration)
    bob_resp = client.get(
        f"/workspaces/{ws_alice}/documents/{doc_id}/file",
        headers={"Authorization": f"Bearer {bob['token']}"},
    )
    assert bob_resp.status_code == status.HTTP_404_NOT_FOUND

    # Unauthenticated -> 401
    unauth_resp = client.get(f"/workspaces/{ws_alice}/documents/{doc_id}/file")
    assert unauth_resp.status_code == status.HTTP_401_UNAUTHORIZED


def test_get_document_file_rejects_path_outside_upload_dir(upload_dir: Path):
    """Document rows pointing outside UPLOAD_DIR are blocked with 404."""
    alice = _make_user("alice@example.com")
    ws_alice = _make_workspace(alice["token"])

    with patch("routers.documents.process_document_task"):
        up = _upload(alice["token"], ws_alice, "safe.pdf", b"%PDF-1.4\nsafe\n")
    doc_id = uuid.UUID(up.json()["document"]["id"])

    outside_file = upload_dir.parent / "secret_escape.pdf"
    outside_file.write_bytes(b"%PDF-1.4\nsecret\n")

    db = TestingSessionLocal()
    try:
        doc = db.get(Document, doc_id)
        assert doc is not None
        doc.storage_path = str(outside_file)
        db.commit()
    finally:
        db.close()

    resp = client.get(
        f"/workspaces/{ws_alice}/documents/{doc_id}/file",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert resp.status_code == status.HTTP_404_NOT_FOUND


def test_list_visuals_and_stream_visual_image(upload_dir: Path):
    """Owner lists DocumentVisual records and streams PNG/embedded image bytes cleanly."""
    alice = _make_user("alice@example.com")
    bob = _make_user("bob@example.com")
    ws_alice = _make_workspace(alice["token"])

    # Create a real 1-page PDF containing a small embedded PNG image
    img_buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(26, 225, 232)).save(img_buf, format="PNG")
    raw_png = img_buf.getvalue()

    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page(width=200, height=200)
    page.insert_image(pymupdf.Rect(20, 20, 80, 80), stream=raw_png)
    pdf_bytes = pdf_doc.tobytes()
    extracted_xref = page.get_images(full=True)[0][0]
    extracted_img = pdf_doc.extract_image(extracted_xref)["image"]
    extracted_hash = hashlib.sha256(extracted_img).hexdigest()
    pdf_doc.close()

    with patch("routers.documents.process_document_task"):
        up = _upload(alice["token"], ws_alice, "visuals.pdf", pdf_bytes)
    doc_id = uuid.UUID(up.json()["document"]["id"])
    ws_uuid = uuid.UUID(ws_alice)

    db = TestingSessionLocal()
    try:
        scan = DocumentVisual(
            workspace_id=ws_uuid,
            document_id=doc_id,
            page_number=1,
            element_type="page_scan",
            content_hash="scan-hash-1",
            extracted_text="OCR text",
            description=None,
            model_name=None,
        )
        embedded = DocumentVisual(
            workspace_id=ws_uuid,
            document_id=doc_id,
            page_number=1,
            element_type="image",
            content_hash=extracted_hash,
            extracted_text=None,
            description="Cyan calibration block diagram.",
            model_name="gemini-3.8-flash",
        )
        db.add_all([scan, embedded])
        db.commit()
        db.refresh(scan)
        db.refresh(embedded)
        scan_id = str(scan.id)
        embedded_id = str(embedded.id)
    finally:
        db.close()

    list_resp = client.get(
        f"/workspaces/{ws_alice}/documents/{doc_id}/visuals",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert list_resp.status_code == status.HTTP_200_OK
    visuals = list_resp.json()
    assert len(visuals) == 2
    assert {v["element_type"] for v in visuals} == {"page_scan", "image"}

    # Stream page_scan PNG
    scan_img = client.get(
        f"/workspaces/{ws_alice}/documents/{doc_id}/visuals/{scan_id}/image",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert scan_img.status_code == status.HTTP_200_OK
    assert scan_img.headers["content-type"].startswith("image/png")
    assert len(scan_img.content) > 0

    # Stream embedded image matched by content_hash
    emb_img = client.get(
        f"/workspaces/{ws_alice}/documents/{doc_id}/visuals/{embedded_id}/image",
        headers={"Authorization": f"Bearer {alice['token']}"},
    )
    assert emb_img.status_code == status.HTTP_200_OK
    assert emb_img.headers["content-type"].startswith("image/")
    assert emb_img.content == extracted_img

    # Non-owner blocked with 404
    bob_list = client.get(
        f"/workspaces/{ws_alice}/documents/{doc_id}/visuals",
        headers={"Authorization": f"Bearer {bob['token']}"},
    )
    assert bob_list.status_code == status.HTTP_404_NOT_FOUND
    bob_img = client.get(
        f"/workspaces/{ws_alice}/documents/{doc_id}/visuals/{embedded_id}/image",
        headers={"Authorization": f"Bearer {bob['token']}"},
    )
    assert bob_img.status_code == status.HTTP_404_NOT_FOUND
