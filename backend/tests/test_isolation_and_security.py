"""Comprehensive cross-workspace data isolation and upload/query security tests (Day 15, Subgoal 2)."""

from __future__ import annotations

import hashlib
import io
import json
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from config import settings
from conftest import TestingSessionLocal
from models import (
    Conversation,
    CsvDataset,
    Document,
    DocumentChunk,
    DocumentVisual,
    IngestionJob,
    User,
    Workspace,
)
from routers.auth import create_access_token, hash_password


def _make_pdf_with_image(text: str) -> tuple[bytes, str]:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(16, 185, 129)).save(buf, format="PNG")
    img_bytes = buf.getvalue()

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    page.insert_image(pymupdf.Rect(72, 100, 120, 148), stream=img_bytes)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes, hashlib.sha256(img_bytes).hexdigest()


def _setup_two_users_and_workspaces(
    tmp_path: Path,
) -> dict[str, object]:
    """Seed User A (with doc, chunk, visual, dataset, conversation) and User B."""
    db = TestingSessionLocal()
    try:
        user_a = User(email="alice@example.com", password_hash=hash_password("AlicePass123!"))
        user_b = User(email="bob@example.com", password_hash=hash_password("BobPass123!"))
        db.add_all([user_a, user_b])
        db.flush()

        ws_a = Workspace(name="Alice Secret Workspace", owner_id=user_a.id)
        ws_b = Workspace(name="Bob Workspace", owner_id=user_b.id)
        db.add_all([ws_a, ws_b])
        db.flush()

        pdf_bytes, img_hash = _make_pdf_with_image("Confidential Alice Q4 merger terms.")
        ws_a_dir = tmp_path / str(ws_a.id)
        ws_a_dir.mkdir(parents=True, exist_ok=True)
        doc_path = ws_a_dir / "alice_secret.pdf"
        doc_path.write_bytes(pdf_bytes)

        doc_a = Document(
            workspace_id=ws_a.id,
            filename="alice_secret.pdf",
            file_type="pdf",
            file_size_bytes=len(pdf_bytes),
            storage_path=str(doc_path),
            content_hash=hashlib.sha256(pdf_bytes).hexdigest(),
            status="completed",
        )
        db.add(doc_a)
        db.flush()

        job_a = IngestionJob(
            document_id=doc_a.id,
            workspace_id=ws_a.id,
            status="completed",
            stage="completed",
        )
        chunk_a = DocumentChunk(
            document_id=doc_a.id,
            workspace_id=ws_a.id,
            chunk_index=0,
            content="Confidential Alice Q4 merger terms.",
            page_number=1,
            char_count=35,
            embedding=[0.5] * 384,
            embedding_model="BAAI/bge-small-en-v1.5",
        )
        visual_a = DocumentVisual(
            workspace_id=ws_a.id,
            document_id=doc_a.id,
            page_number=1,
            element_type="page_scan",
            content_hash=img_hash,
            description="Alice merger chart",
        )

        csv_dir = ws_a_dir / "datasets"
        csv_dir.mkdir(parents=True, exist_ok=True)
        csv_path = csv_dir / "alice_metrics.csv"
        csv_path.write_text("region,revenue\nNorth,1000\nSouth,2000\n", encoding="utf-8")
        dataset_a = CsvDataset(
            workspace_id=ws_a.id,
            name="alice_metrics.csv",
            storage_path=str(csv_path),
            file_size_bytes=csv_path.stat().st_size,
            row_count=2,
            column_count=2,
            columns_schema=[
                {"name": "region", "logical_type": "text", "null_count": 0, "distinct_count": 2, "sample_values": ["North", "South"]},
                {"name": "revenue", "logical_type": "numeric", "null_count": 0, "distinct_count": 2, "sample_values": ["1000", "2000"]},
            ],
        )

        conv_a = Conversation(
            workspace_id=ws_a.id,
            user_id=user_a.id,
            title="Alice Private Thread",
        )
        db.add_all([job_a, chunk_a, visual_a, dataset_a, conv_a])
        db.commit()

        return {
            "token_a": create_access_token(str(user_a.id)),
            "token_b": create_access_token(str(user_b.id)),
            "ws_a_id": str(ws_a.id),
            "ws_b_id": str(ws_b.id),
            "doc_a_id": str(doc_a.id),
            "job_a_id": str(job_a.id),
            "visual_a_id": str(visual_a.id),
            "dataset_a_id": str(dataset_a.id),
            "conv_a_id": str(conv_a.id),
        }
    finally:
        db.close()


def test_cross_workspace_source_and_dataset_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """User B receives 404 across all User A workspace, document, file, visual, and dataset routes."""
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path))
    data = _setup_two_users_and_workspaces(tmp_path)
    client = TestClient(__import__("main").app)

    headers_a = {"Authorization": f"Bearer {data['token_a']}"}
    headers_b = {"Authorization": f"Bearer {data['token_b']}"}
    ws_a = data["ws_a_id"]
    ws_b = data["ws_b_id"]
    doc_a = data["doc_a_id"]
    job_a = data["job_a_id"]
    vis_a = data["visual_a_id"]
    ds_a = data["dataset_a_id"]

    # Sanity check User A can access own resources
    assert client.get(f"/workspaces/{ws_a}/documents/{doc_a}/file", headers=headers_a).status_code == 200
    assert client.get(f"/workspaces/{ws_a}/documents/{doc_a}/visuals/{vis_a}/image", headers=headers_a).status_code == 200

    # User B cannot see User A's workspace in list or direct CRUD
    ws_list_b = client.get("/workspaces", headers=headers_b)
    assert ws_list_b.status_code == 200
    assert all(w["id"] != ws_a for w in ws_list_b.json())
    assert client.get(f"/workspaces/{ws_a}", headers=headers_b).status_code == 404
    assert client.patch(f"/workspaces/{ws_a}", json={"name": "Hijacked"}, headers=headers_b).status_code == 404
    assert client.delete(f"/workspaces/{ws_a}", headers=headers_b).status_code == 404

    # User B blocked on all User A document/job/file/chunk/visual/dataset routes
    blocked_gets = [
        f"/workspaces/{ws_a}/documents",
        f"/workspaces/{ws_a}/jobs/{job_a}",
        f"/workspaces/{ws_a}/documents/{doc_a}/chunks",
        f"/workspaces/{ws_a}/documents/{doc_a}/file",
        f"/workspaces/{ws_a}/documents/{doc_a}/visuals",
        f"/workspaces/{ws_a}/documents/{doc_a}/visuals/{vis_a}/image",
        f"/workspaces/{ws_a}/datasets",
        f"/workspaces/{ws_a}/datasets/{ds_a}",
        # Cross-wired: User B's workspace ID + User A's resource IDs
        f"/workspaces/{ws_b}/jobs/{job_a}",
        f"/workspaces/{ws_b}/documents/{doc_a}/chunks",
        f"/workspaces/{ws_b}/documents/{doc_a}/file",
        f"/workspaces/{ws_b}/documents/{doc_a}/visuals",
        f"/workspaces/{ws_b}/documents/{doc_a}/visuals/{vis_a}/image",
        f"/workspaces/{ws_b}/datasets/{ds_a}",
    ]
    for path in blocked_gets:
        assert client.get(path, headers=headers_b).status_code == 404, path

    assert client.delete(f"/workspaces/{ws_a}/documents/{doc_a}", headers=headers_b).status_code == 404
    assert client.delete(f"/workspaces/{ws_b}/documents/{doc_a}", headers=headers_b).status_code == 404
    assert client.delete(f"/workspaces/{ws_a}/datasets/{ds_a}", headers=headers_b).status_code == 404
    assert client.delete(f"/workspaces/{ws_b}/datasets/{ds_a}", headers=headers_b).status_code == 404
    assert client.post(f"/workspaces/{ws_a}/datasets/{ds_a}/query", json={"question": "sum revenue"}, headers=headers_b).status_code == 404
    assert client.post(f"/workspaces/{ws_b}/datasets/{ds_a}/query", json={"question": "sum revenue"}, headers=headers_b).status_code == 404


def test_cross_workspace_conversation_and_rag_citation_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """User B cannot access User A's conversations and User B chat never leaks User A chunks."""
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path))
    data = _setup_two_users_and_workspaces(tmp_path)
    client = TestClient(__import__("main").app)

    headers_b = {"Authorization": f"Bearer {data['token_b']}"}
    ws_a = data["ws_a_id"]
    ws_b = data["ws_b_id"]
    conv_a = data["conv_a_id"]

    # Conversation CRUD isolation (both direct and cross-wired workspace_id)
    assert client.get(f"/workspaces/{ws_a}/conversations", headers=headers_b).status_code == 404
    assert client.get(f"/workspaces/{ws_a}/conversations/{conv_a}", headers=headers_b).status_code == 404
    assert client.get(f"/workspaces/{ws_b}/conversations/{conv_a}", headers=headers_b).status_code == 404
    assert client.post(f"/workspaces/{ws_a}/conversations/{conv_a}/messages", json={"question": "hi"}, headers=headers_b).status_code == 404
    assert client.post(f"/workspaces/{ws_b}/conversations/{conv_a}/messages", json={"question": "hi"}, headers=headers_b).status_code == 404
    assert client.delete(f"/workspaces/{ws_a}/conversations/{conv_a}", headers=headers_b).status_code == 404
    assert client.delete(f"/workspaces/{ws_b}/conversations/{conv_a}", headers=headers_b).status_code == 404

    # Chat inside Bob's empty workspace must abstain and never retrieve Alice's chunk
    monkeypatch.setattr("routers.chat.embed_query", lambda _q: [0.5] * 384)
    monkeypatch.setattr("generation.chat_service.embed_query", lambda _q: [0.5] * 384)
    mock_llm = MagicMock()
    monkeypatch.setattr("generation.chat_service.generate_text", mock_llm)

    conv_b = client.post(
        f"/workspaces/{ws_b}/conversations",
        json={"title": "Bob Thread"},
        headers=headers_b,
    )
    assert conv_b.status_code == 201
    conv_b_id = conv_b.json()["id"]

    chat_res = client.post(
        f"/workspaces/{ws_b}/conversations/{conv_b_id}/messages",
        json={"question": "What are the Alice Q4 merger terms?"},
        headers=headers_b,
    )
    assert chat_res.status_code == 200
    body = chat_res.json()
    assert body["insufficient_evidence"] is True
    assert body["evidence"] == []
    assert body["citations"] == []
    mock_llm.assert_not_called()


@pytest.mark.parametrize("bad_name", ["payload.exe", "run.sh", "index.html", "exploit.py"])
def test_upload_rejects_disallowed_extensions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_name: str,
):
    """Both document and CSV upload endpoints reject disallowed file extensions."""
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path))
    data = _setup_two_users_and_workspaces(tmp_path)
    client = TestClient(__import__("main").app)
    headers_b = {"Authorization": f"Bearer {data['token_b']}"}
    ws_b = data["ws_b_id"]

    res_doc = client.post(
        f"/workspaces/{ws_b}/documents",
        files={"file": (bad_name, b"malicious content", "application/octet-stream")},
        headers=headers_b,
    )
    assert res_doc.status_code == 400

    res_csv = client.post(
        f"/workspaces/{ws_b}/datasets/upload",
        files={"file": (bad_name, b"a,b\n1,2\n", "text/csv")},
        headers=headers_b,
    )
    assert res_csv.status_code == 400


def test_upload_rejects_empty_oversized_and_neutralizes_path_traversal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Enforces empty/magic-byte/size rejections and keeps path-traversal uploads inside UPLOAD_DIR."""
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path))
    monkeypatch.setattr(settings, "max_upload_size_mb", 1)
    monkeypatch.setattr("routers.documents.process_document_task.delay", lambda _id: None)
    data = _setup_two_users_and_workspaces(tmp_path)
    client = TestClient(__import__("main").app)
    headers_b = {"Authorization": f"Bearer {data['token_b']}"}
    ws_b = data["ws_b_id"]

    # Empty document & CSV
    assert (
        client.post(
            f"/workspaces/{ws_b}/documents",
            files={"file": ("empty.txt", b"", "text/plain")},
            headers=headers_b,
        ).status_code
        == 400
    )
    assert (
        client.post(
            f"/workspaces/{ws_b}/datasets/upload",
            files={"file": ("empty.csv", b"", "text/csv")},
            headers=headers_b,
        ).status_code
        == 422
    )

    # Spoofed PDF magic bytes
    assert (
        client.post(
            f"/workspaces/{ws_b}/documents",
            files={"file": ("fake.pdf", b"NOT_A_PDF", "application/pdf")},
            headers=headers_b,
        ).status_code
        == 400
    )

    # Oversized (>1 MB)
    oversized = b"x" * (1024 * 1024 + 64)
    assert (
        client.post(
            f"/workspaces/{ws_b}/documents",
            files={"file": ("huge.txt", oversized, "text/plain")},
            headers=headers_b,
        ).status_code
        == 413
    )
    assert (
        client.post(
            f"/workspaces/{ws_b}/datasets/upload",
            files={"file": ("huge.csv", oversized, "text/csv")},
            headers=headers_b,
        ).status_code
        == 413
    )

    # Path traversal neutralization on document & CSV uploads
    doc_trav = client.post(
        f"/workspaces/{ws_b}/documents",
        files={"file": ("../../secret.txt", b"safe text inside upload dir", "text/plain")},
        headers=headers_b,
    )
    assert doc_trav.status_code == 202
    assert doc_trav.json()["document"]["filename"] == "secret.txt"

    csv_trav = client.post(
        f"/workspaces/{ws_b}/datasets/upload",
        files={"file": ("..\\..\\escape.csv", b"col,val\n=1+1,42\n", "text/csv")},
        headers=headers_b,
    )
    assert csv_trav.status_code == 201
    assert csv_trav.json()["name"] == "escape.csv"

    # Confirm all written files are strictly inside tmp_path / ws_b
    ws_b_root = (tmp_path / ws_b).resolve()
    written = list(ws_b_root.rglob("*"))
    assert any(p.is_file() and p.name.endswith("_secret.txt") for p in written)
    assert any(p.is_file() and p.name.endswith("_escape.csv") for p in written)
    assert not (tmp_path / "secret.txt").exists()
    assert not (tmp_path / "escape.csv").exists()


def test_csv_query_blocks_sql_injection_and_handles_formula_cells(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Rejects unsafe DuckDB plan payloads (DROP/stacked/read_csv) and executes safe parameterized queries."""
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path))
    data = _setup_two_users_and_workspaces(tmp_path)
    client = TestClient(__import__("main").app)
    headers_b = {"Authorization": f"Bearer {data['token_b']}"}
    ws_b = data["ws_b_id"]

    # Upload CSV containing formula-like string payload
    up = client.post(
        f"/workspaces/{ws_b}/datasets/upload",
        files={"file": ("formulas.csv", b"label,amount\n=1+1,10\n@SUM(A1),20\n", "text/csv")},
        headers=headers_b,
    )
    assert up.status_code == 201
    ds_id = up.json()["id"]

    # Malicious SQL-injection-style column/table references in LLM plan -> 422
    for malicious_plan in [
        {"operation": "aggregate", "aggregations": [{"column": "amount; DROP TABLE users;--", "function": "sum"}]},
        {"operation": "summary", "filters": [{"column": "read_csv_auto('/etc/passwd')", "operator": "==", "value": "x"}]},
    ]:
        monkeypatch.setattr(
            "analytics.planner.generate_text",
            MagicMock(return_value=json.dumps(malicious_plan)),
        )
        res = client.post(
            f"/workspaces/{ws_b}/datasets/{ds_id}/query",
            json={"question": "run injected sql"},
            headers=headers_b,
        )
        assert res.status_code == 422

    # Legitimate aggregation over CSV with formula-like cells succeeds safely
    monkeypatch.setattr(
        "analytics.planner.generate_text",
        MagicMock(
            side_effect=[
                json.dumps({"operation": "aggregate", "aggregations": [{"column": "amount", "function": "sum"}]}),
                "Total amount is 30.",
            ]
        ),
    )
    ok = client.post(
        f"/workspaces/{ws_b}/datasets/{ds_id}/query",
        json={"question": "sum amount"},
        headers=headers_b,
    )
    assert ok.status_code == 200
    assert ok.json()["rows"][0]["sum_amount"] == 30
