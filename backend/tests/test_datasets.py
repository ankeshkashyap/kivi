"""Offline tests for CSV dataset upload, schema inspection, and CRUD (Day 11, Subgoal 1)."""

from __future__ import annotations

import io
import uuid
from pathlib import Path

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy import select, text

from config import settings
from conftest import TestingSessionLocal
from main import app
from models import CsvDataset, Workspace

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_upload_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point settings.upload_dir at a fresh tmp_path for each test."""
    target = tmp_path / "uploads"
    monkeypatch.setattr(settings, "upload_dir", str(target))
    return target


def _make_user(email: str) -> str:
    reg = client.post("/auth/register", json={"email": email, "password": "Pass123!"})
    assert reg.status_code == status.HTTP_201_CREATED
    login = client.post("/auth/login", json={"email": email, "password": "Pass123!"})
    return login.json()["access_token"]


def _make_workspace(token: str, name: str = "CSV WS") -> str:
    resp = client.post(
        "/workspaces",
        json={"name": name},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == status.HTTP_201_CREATED
    return resp.json()["id"]


def _upload_csv(token: str, ws_id: str, filename: str, content: bytes):
    return client.post(
        f"/workspaces/{ws_id}/datasets/upload",
        files={"file": (filename, io.BytesIO(content), "text/csv")},
        headers={"Authorization": f"Bearer {token}"},
    )


def test_csv_upload_inspects_schema_types_nulls_and_messy_headers(isolated_upload_dir: Path):
    """POST /datasets/upload validates CSV, inspects column types/nulls, and saves file."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)

    csv_body = (
        "  date , region , region , revenue , active \n"
        "2026-01-01, US, North, 120.5, true\n"
        "2026-01-02, EU, South, , false\n"
        "2026-01-03, US, North, 80.0, true\n"
    ).encode("utf-8")

    resp = _upload_csv(token, ws_id, "sales.csv", csv_body)
    assert resp.status_code == status.HTTP_201_CREATED, resp.text
    data = resp.json()
    assert data["name"] == "sales.csv"
    assert data["row_count"] == 3
    assert data["column_count"] == 5

    cols = {c["name"]: c for c in data["columns_schema"]}
    assert set(cols.keys()) == {"date", "region", "region_2", "revenue", "active"}
    assert cols["date"]["logical_type"] == "datetime"
    assert cols["region"]["logical_type"] == "categorical"
    assert cols["region"]["distinct_count"] == 2
    assert cols["revenue"]["logical_type"] == "numeric"
    assert cols["revenue"]["null_count"] == 1
    assert cols["active"]["logical_type"] == "boolean"

    # File persisted under workspace datasets dir
    ds_dir = isolated_upload_dir / ws_id / "datasets"
    assert ds_dir.exists()
    assert len(list(ds_dir.iterdir())) == 1


def test_csv_upload_rejects_invalid_empty_and_header_only(isolated_upload_dir: Path):
    """Rejects non-CSV, empty, header-only, and binary CSVs without leaving files."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)

    bad_non_csv = _upload_csv(token, ws_id, "notes.txt", b"a,b\n1,2\n")
    assert bad_non_csv.status_code == status.HTTP_400_BAD_REQUEST

    for name, body in [
        ("empty.csv", b""),
        ("header_only.csv", b"col1,col2\n"),
        ("binary.csv", b"a,b\n\x00\xff\xfe"),
    ]:
        resp = _upload_csv(token, ws_id, name, body)
        assert resp.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    ds_dir = isolated_upload_dir / ws_id / "datasets"
    assert not ds_dir.exists() or list(ds_dir.iterdir()) == []


def test_csv_dataset_list_get_delete_and_file_cleanup(isolated_upload_dir: Path):
    """GET list/detail and DELETE lifecycle removes DB row and local CSV file."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)
    created = _upload_csv(token, ws_id, "metrics.csv", b"x,y\n1,2\n3,4\n").json()
    ds_id = created["id"]

    listed = client.get(
        f"/workspaces/{ws_id}/datasets",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert listed.status_code == status.HTTP_200_OK
    assert [d["id"] for d in listed.json()] == [ds_id]

    detail = client.get(
        f"/workspaces/{ws_id}/datasets/{ds_id}",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert detail.status_code == status.HTTP_200_OK
    assert detail.json()["row_count"] == 2

    deleted = client.delete(
        f"/workspaces/{ws_id}/datasets/{ds_id}",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert deleted.status_code == status.HTTP_204_NO_CONTENT

    ds_dir = isolated_upload_dir / ws_id / "datasets"
    assert list(ds_dir.iterdir()) == []
    assert (
        client.get(
            f"/workspaces/{ws_id}/datasets/{ds_id}",
            headers={"Authorization": f"Bearer {token}"},
        ).status_code
        == status.HTTP_404_NOT_FOUND
    )


def test_csv_dataset_isolation_401_404_and_workspace_cascade():
    """Enforces 401/404 isolation and cascades Workspace deletion to CsvDataset."""
    alice = _make_user("alice@example.com")
    bob = _make_user("bob@example.com")
    ws_alice = _make_workspace(alice, "Alice WS")
    ws_alice_2 = _make_workspace(alice, "Alice WS 2")

    ds_id = _upload_csv(alice, ws_alice, "data.csv", b"a,b\n1,2\n").json()["id"]

    assert client.get(f"/workspaces/{ws_alice}/datasets").status_code == status.HTTP_401_UNAUTHORIZED
    assert (
        client.get(
            f"/workspaces/{ws_alice}/datasets",
            headers={"Authorization": f"Bearer {bob}"},
        ).status_code
        == status.HTTP_404_NOT_FOUND
    )
    assert (
        client.get(
            f"/workspaces/{ws_alice_2}/datasets/{ds_id}",
            headers={"Authorization": f"Bearer {alice}"},
        ).status_code
        == status.HTTP_404_NOT_FOUND
    )
    assert (
        client.delete(
            f"/workspaces/{ws_alice}/datasets/{ds_id}",
            headers={"Authorization": f"Bearer {bob}"},
        ).status_code
        == status.HTTP_404_NOT_FOUND
    )

    # Workspace delete cascades cleanly to CsvDataset
    db = TestingSessionLocal()
    try:
        db.execute(text("PRAGMA foreign_keys=ON"))
        ws_obj = db.get(Workspace, uuid.UUID(ws_alice))
        assert ws_obj is not None
        db.delete(ws_obj)
        db.commit()
        assert db.execute(select(CsvDataset)).scalars().all() == []
    finally:
        db.execute(text("PRAGMA foreign_keys=OFF"))
        db.close()
