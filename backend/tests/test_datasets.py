"""Offline tests for CSV dataset upload, schema inspection, and CRUD (Day 11, Subgoal 1)."""

from __future__ import annotations

import io
import json
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy import select, text

from config import settings
from conftest import TestingSessionLocal
from generation.llm_client import LLMRateLimitError, LLMUnavailableError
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


def test_csv_query_end_to_end_computes_real_duckdb_and_chart():
    """POST /datasets/{id}/query plans, executes real DuckDB, and explains results."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)
    csv_data = (
        b"region,revenue\n"
        b"US,120\n"
        b"US,80\n"
        b"EU,50\n"
    )
    ds_id = _upload_csv(token, ws_id, "sales.csv", csv_data).json()["id"]

    plan_json = json.dumps(
        {
            "operation": "groupby_aggregate",
            "group_by": ["region"],
            "aggregations": [
                {"column": "revenue", "function": "sum", "alias": "total_revenue"}
            ],
            "sort_by": "total_revenue",
            "sort_order": "desc",
        }
    )

    with patch(
        "analytics.planner.generate_text",
        side_effect=[plan_json, "US led with 200 total revenue, followed by EU at 50."],
    ):
        resp = client.post(
            f"/workspaces/{ws_id}/datasets/{ds_id}/query",
            json={"question": "Total revenue by region"},
            headers={"Authorization": f"Bearer {token}"},
        )

    assert resp.status_code == status.HTTP_200_OK, resp.text
    data = resp.json()
    assert data["dataset_id"] == ds_id
    assert data["explanation_degraded"] is False
    assert data["explanation"] == "US led with 200 total revenue, followed by EU at 50."
    assert data["rows"] == [
        {"region": "US", "total_revenue": 200},
        {"region": "EU", "total_revenue": 50},
    ]
    assert data["chart"]["chart_type"] == "bar"
    assert data["chart"]["x_key"] == "region"


def test_csv_query_invalid_llm_plan_returns_422():
    """Invalid LLM plan referencing unknown column is rejected with 422."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)
    ds_id = _upload_csv(token, ws_id, "sales.csv", b"region,revenue\nUS,10\n").json()["id"]

    bad_plan = json.dumps(
        {
            "operation": "groupby_aggregate",
            "group_by": ["nonexistent_col"],
            "aggregations": [{"column": "revenue", "function": "sum"}],
        }
    )
    with patch("analytics.planner.generate_text", return_value=bad_plan):
        resp = client.post(
            f"/workspaces/{ws_id}/datasets/{ds_id}/query",
            json={"question": "Group by unknown"},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert resp.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


def test_csv_query_rate_limit_planning_and_degraded_explanation():
    """429 during planning -> 429; 429/503 during explanation -> 200 degraded."""
    token = _make_user("alice@example.com")
    ws_id = _make_workspace(token)
    ds_id = _upload_csv(token, ws_id, "sales.csv", b"region,revenue\nUS,10\n").json()["id"]

    with patch(
        "analytics.planner.generate_text",
        side_effect=LLMRateLimitError("429"),
    ):
        r429 = client.post(
            f"/workspaces/{ws_id}/datasets/{ds_id}/query",
            json={"question": "Summary?"},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert r429.status_code == status.HTTP_429_TOO_MANY_REQUESTS

    plan_json = json.dumps({"operation": "summary"})
    for err in [LLMRateLimitError("429"), LLMUnavailableError("503")]:
        with patch(
            "analytics.planner.generate_text",
            side_effect=[plan_json, err],
        ):
            ok = client.post(
                f"/workspaces/{ws_id}/datasets/{ds_id}/query",
                json={"question": "Summary?"},
                headers={"Authorization": f"Bearer {token}"},
            )
        assert ok.status_code == status.HTTP_200_OK
        body = ok.json()
        assert body["explanation_degraded"] is True
        assert body["summary_metrics"]["total_rows"] == 1
        assert "summary" in body["explanation"]


def test_csv_query_validation_and_isolation_401_404_422():
    """Enforces 422 blank question, 401 unauth, and 404 cross-user isolation."""
    alice = _make_user("alice@example.com")
    bob = _make_user("bob@example.com")
    ws_alice = _make_workspace(alice)
    ds_id = _upload_csv(alice, ws_alice, "sales.csv", b"region,revenue\nUS,10\n").json()["id"]

    assert (
        client.post(
            f"/workspaces/{ws_alice}/datasets/{ds_id}/query",
            json={"question": "   "},
            headers={"Authorization": f"Bearer {alice}"},
        ).status_code
        == status.HTTP_422_UNPROCESSABLE_CONTENT
    )
    assert (
        client.post(
            f"/workspaces/{ws_alice}/datasets/{ds_id}/query",
            json={"question": "Total?"},
        ).status_code
        == status.HTTP_401_UNAUTHORIZED
    )
    assert (
        client.post(
            f"/workspaces/{ws_alice}/datasets/{ds_id}/query",
            json={"question": "Total?"},
            headers={"Authorization": f"Bearer {bob}"},
        ).status_code
        == status.HTTP_404_NOT_FOUND
    )
    assert (
        client.post(
            f"/workspaces/{ws_alice}/datasets/{uuid.uuid4()}/query",
            json={"question": "Total?"},
            headers={"Authorization": f"Bearer {alice}"},
        ).status_code
        == status.HTTP_404_NOT_FOUND
    )


def test_csv_groupby_mean_with_nan_values_and_rejects_silent_row_count(
    isolated_upload_dir: Path,
):
    """Handles NaN/NA in numeric columns and blocks empty-aggregation row_count fallback."""
    _ = isolated_upload_dir
    token = _make_user("ml@example.com")
    ws_id = _make_workspace(token, "ML Experiments")
    csv_body = (
        "model,f1_score\n"
        "ResNet,0.80\n"
        "ResNet,NaN\n"
        "ResNet,0.90\n"
        "XGBoost,0.70\n"
        "LogReg,0.50\n"
        "LogReg,NA\n"
    ).encode("utf-8")

    uploaded = _upload_csv(token, ws_id, "model_experiments.csv", csv_body)
    assert uploaded.status_code == status.HTTP_201_CREATED, uploaded.text
    ds = uploaded.json()
    cols = {c["name"]: c for c in ds["columns_schema"]}
    assert cols["f1_score"]["logical_type"] == "numeric"
    assert cols["f1_score"]["null_count"] == 2

    question = "Which model achieved the highest average f1_score, and which achieved the lowest?"
    bad_plan = json.dumps({"operation": "groupby_aggregate", "group_by": ["model"]})
    valid_plan = json.dumps(
        {
            "operation": "groupby_aggregate",
            "group_by": ["model"],
            "aggregations": [
                {"column": "f1_score", "function": "mean", "alias": "mean_f1_score"}
            ],
            "sort_by": "mean_f1_score",
            "sort_order": "desc",
            "chart_type": "bar",
        }
    )

    # 1. If both attempts omit aggregations, still reject cleanly with 422
    with patch(
        "analytics.planner.generate_text",
        side_effect=[bad_plan, bad_plan],
    ) as mock_gen:
        bad_resp = client.post(
            f"/workspaces/{ws_id}/datasets/{ds['id']}/query",
            json={"question": question},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert bad_resp.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
        assert mock_gen.call_count == 2

    # 2. If attempt 1 omits aggregations and repair retry returns mean(f1_score), succeed cleanly
    with patch(
        "analytics.planner.generate_text",
        side_effect=[
            bad_plan,
            valid_plan,
            "ResNet had the highest average f1_score (0.85) and LogReg had the lowest (0.5).",
        ],
    ) as mock_gen:
        ok_resp = client.post(
            f"/workspaces/{ws_id}/datasets/{ds['id']}/query",
            json={"question": question},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert ok_resp.status_code == status.HTTP_200_OK, ok_resp.text
        assert mock_gen.call_count == 3
        body = ok_resp.json()
        assert body["columns"] == ["model", "mean_f1_score"]
        assert body["rows"] == [
            {"model": "ResNet", "mean_f1_score": pytest.approx(0.85)},
            {"model": "XGBoost", "mean_f1_score": pytest.approx(0.70)},
            {"model": "LogReg", "mean_f1_score": pytest.approx(0.50)},
        ]


def test_csv_query_persists_in_conversation_and_isolates_foreign_thread(
    isolated_upload_dir: Path,
):
    """Persists user/assistant CSV turns on conversation_id and blocks cross-user threads."""
    _ = isolated_upload_dir
    alice = _make_user("csv-persist-alice@example.com")
    bob = _make_user("csv-persist-bob@example.com")
    ws_alice = _make_workspace(alice, "Alice Analytics")
    ws_bob = _make_workspace(bob, "Bob Analytics")

    uploaded = _upload_csv(
        alice,
        ws_alice,
        "sales.csv",
        b"region,revenue\nNorth,100\nSouth,200\nNorth,50\n",
    )
    assert uploaded.status_code == status.HTTP_201_CREATED, uploaded.text
    ds_id = uploaded.json()["id"]

    # Create owned conversation for Alice and foreign conversation for Bob
    conv_alice = client.post(
        f"/workspaces/{ws_alice}/conversations",
        json={},
        headers={"Authorization": f"Bearer {alice}"},
    )
    assert conv_alice.status_code == status.HTTP_201_CREATED, conv_alice.text
    alice_conv_id = conv_alice.json()["id"]

    conv_bob = client.post(
        f"/workspaces/{ws_bob}/conversations",
        json={"title": "Bob Thread"},
        headers={"Authorization": f"Bearer {bob}"},
    )
    assert conv_bob.status_code == status.HTTP_201_CREATED, conv_bob.text
    bob_conv_id = conv_bob.json()["id"]

    # Cross-user conversation_id must fail fast with 404 before invoking LLM
    with patch("analytics.planner.generate_text") as mock_gen:
        cross_resp = client.post(
            f"/workspaces/{ws_alice}/datasets/{ds_id}/query",
            json={"question": "Total revenue?", "conversation_id": bob_conv_id},
            headers={"Authorization": f"Bearer {alice}"},
        )
        assert cross_resp.status_code == status.HTTP_404_NOT_FOUND
        mock_gen.assert_not_called()

    plan_json = json.dumps(
        {
            "operation": "groupby_aggregate",
            "group_by": ["region"],
            "aggregations": [
                {"column": "revenue", "function": "sum", "alias": "total_revenue"}
            ],
            "sort_by": "total_revenue",
            "sort_order": "desc",
            "chart_type": "bar",
        }
    )
    question = "What is total revenue by region?"
    explanation = "South led with 200 and North had 150."

    with patch(
        "analytics.planner.generate_text",
        side_effect=[plan_json, explanation],
    ):
        ok_resp = client.post(
            f"/workspaces/{ws_alice}/datasets/{ds_id}/query",
            json={"question": question, "conversation_id": alice_conv_id},
            headers={"Authorization": f"Bearer {alice}"},
        )
    assert ok_resp.status_code == status.HTTP_200_OK, ok_resp.text

    detail_resp = client.get(
        f"/workspaces/{ws_alice}/conversations/{alice_conv_id}",
        headers={"Authorization": f"Bearer {alice}"},
    )
    assert detail_resp.status_code == status.HTTP_200_OK, detail_resp.text
    detail = detail_resp.json()
    assert detail["title"] == question
    assert len(detail["messages"]) == 2
    user_msg, assistant_msg = detail["messages"]
    assert user_msg["role"] == "user"
    assert user_msg["content"] == question
    assert user_msg["analytics_payload"] is None
    assert assistant_msg["role"] == "assistant"
    assert assistant_msg["content"] == explanation
    payload = assistant_msg["analytics_payload"]
    assert payload is not None
    assert payload["dataset_id"] == ds_id
    assert payload["dataset_name"] == "sales.csv"
    assert payload["columns"] == ["region", "total_revenue"]
    assert payload["rows"] == [
        {"region": "South", "total_revenue": 200},
        {"region": "North", "total_revenue": 150},
    ]
    assert payload["chart"]["chart_type"] == "bar"
    assert payload["explanation_degraded"] is False
