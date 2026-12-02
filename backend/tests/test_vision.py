"""Offline tests for batched Gemini Vision descriptions & content-hash caching (Day 10, Subgoal 3)."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pymupdf
import pytest
from PIL import Image
from sqlalchemy import select

from config import Settings, settings
from conftest import TestingSessionLocal
from ingestion.multimodal import ExtractedVisual
from ingestion.vision import describe_visuals_batched
from models import Document, DocumentChunk, DocumentVisual, IngestionJob, User, Workspace
from tasks import process_document_task, set_session_local


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (20, 20), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _make_pdf_with_image(path: Path, img_bytes: bytes, text: str) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    page.insert_image(pymupdf.Rect(72, 100, 140, 168), stream=img_bytes)
    doc.save(str(path))
    doc.close()


def test_settings_vision_defaults_and_validation(monkeypatch: pytest.MonkeyPatch):
    """Settings defaults vision config and validates model name & batch bounds."""
    for key in (
        "ENABLE_VISION_INTERPRETATION",
        "GEMINI_VISION_MODEL",
        "VISION_MAX_BATCH_SIZE",
    ):
        monkeypatch.delenv(key, raising=False)

    cfg = Settings()
    assert cfg.enable_vision_interpretation is False
    assert cfg.gemini_vision_model == "gemini-3.5-flash-lite"
    assert cfg.vision_max_batch_size == 4

    for model, batch in [("   ", "4"), ("gemini-3.8-flash", "0"), ("gemini-3.8-flash", "17")]:
        monkeypatch.setenv("GEMINI_VISION_MODEL", model)
        monkeypatch.setenv("VISION_MAX_BATCH_SIZE", batch)
        with pytest.raises(ValueError):
            Settings()


def test_describe_visuals_batched_respects_max_batch_size(
    monkeypatch: pytest.MonkeyPatch,
):
    """5 images with batch_size=2 triggers exactly 3 HTTP requests with header auth."""
    monkeypatch.setattr(settings, "gemini_api_key", "secret-vision-key")
    monkeypatch.setattr(settings, "gemini_vision_model", "gemini-3.8-flash")

    visuals = []
    for i in range(5):
        raw = _png_bytes((i * 40, 10, 20))
        visuals.append(
            ExtractedVisual(
                page_number=i + 1,
                element_type="image",
                content_hash=hashlib.sha256(raw).hexdigest(),
                image_bytes=raw,
            )
        )

    def _resp(items: list[dict]) -> MagicMock:
        r = MagicMock(status_code=200)
        r.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": json.dumps({"descriptions": items})}]}}]
        }
        return r

    mock_post = MagicMock(
        side_effect=[
            _resp([{"index": 1, "description": "desc 1"}, {"index": 2, "description": "desc 2"}]),
            _resp([{"index": 1, "description": "desc 3"}, {"index": 2, "description": "desc 4"}]),
            _resp([{"index": 1, "description": "desc 5"}]),
        ]
    )
    monkeypatch.setattr("ingestion.vision.httpx.post", mock_post)

    out = describe_visuals_batched(visuals, max_batch_size=2)
    assert mock_post.call_count == 3
    assert len(out) == 5
    assert out[visuals[0].content_hash] == "desc 1"
    assert out[visuals[4].content_hash] == "desc 5"

    # Verify x-goog-api-key header and inline_data parts
    first_call_kwargs = mock_post.call_args_list[0][1]
    assert first_call_kwargs["headers"]["x-goog-api-key"] == "secret-vision-key"
    parts = first_call_kwargs["json"]["contents"][0]["parts"]
    inline_parts = [p for p in parts if "inline_data" in p]
    assert len(inline_parts) == 2
    assert inline_parts[0]["inline_data"]["mime_type"] == "image/png"


def test_describe_visuals_graceful_fallbacks(monkeypatch: pytest.MonkeyPatch):
    """Missing key, 429, timeout/5xx, and malformed JSON degrade gracefully without raising."""
    raw = _png_bytes((10, 20, 30))
    vis = ExtractedVisual(
        page_number=1,
        element_type="image",
        content_hash=hashlib.sha256(raw).hexdigest(),
        image_bytes=raw,
    )

    monkeypatch.setattr(settings, "gemini_api_key", "")
    assert describe_visuals_batched([vis]) == {}

    monkeypatch.setattr(settings, "gemini_api_key", "secret-key")
    monkeypatch.setattr(settings, "gemini_max_retries", 0)
    monkeypatch.setattr(settings, "gemini_fallback_models", "")
    monkeypatch.setattr("generation.llm_client.time.sleep", lambda _: None)
    # 429 stops batching immediately after retries/fallbacks exhaust
    r429 = MagicMock(status_code=429)
    mock_429 = MagicMock(return_value=r429)
    monkeypatch.setattr("ingestion.vision.httpx.post", mock_429)
    assert describe_visuals_batched([vis, vis], max_batch_size=1) == {}
    assert mock_429.call_count == 1

    # Timeout
    monkeypatch.setattr(
        "ingestion.vision.httpx.post",
        MagicMock(side_effect=httpx.TimeoutException("timeout")),
    )
    assert describe_visuals_batched([vis]) == {}

    # Malformed JSON
    bad = MagicMock(status_code=200)
    bad.json.return_value = {"candidates": [{"content": {"parts": [{"text": "not json"}]}}]}
    monkeypatch.setattr("ingestion.vision.httpx.post", MagicMock(return_value=bad))
    assert describe_visuals_batched([vis]) == {}


def test_task_vision_cache_hit_skips_api_and_cache_miss_persists_and_indexes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Cache hit skips Gemini Vision; cache miss generates, persists, and indexes into chunks."""
    img_bytes = _png_bytes((0, 200, 100))
    pdf1 = tmp_path / "doc1.pdf"
    pdf2 = tmp_path / "doc2.pdf"
    _make_pdf_with_image(pdf1, img_bytes, "Digital text on page one for doc1.")
    _make_pdf_with_image(pdf2, img_bytes, "Digital text on page one for doc2.")

    monkeypatch.setattr(settings, "enable_vision_interpretation", True)
    monkeypatch.setattr(settings, "gemini_api_key", "secret-vision-key")
    monkeypatch.setattr(settings, "gemini_vision_model", "gemini-3.8-flash")

    set_session_local(TestingSessionLocal)
    db = TestingSessionLocal()
    try:
        user = User(email="vision@example.com", password_hash="hashed")
        db.add(user)
        db.flush()
        ws = Workspace(name="Vision WS", owner_id=user.id)
        db.add(ws)
        db.flush()

        d1 = Document(
            workspace_id=ws.id,
            filename="doc1.pdf",
            file_type="pdf",
            file_size_bytes=pdf1.stat().st_size,
            storage_path=str(pdf1),
            content_hash="1" * 64,
            status="queued",
        )
        d2 = Document(
            workspace_id=ws.id,
            filename="doc2.pdf",
            file_type="pdf",
            file_size_bytes=pdf2.stat().st_size,
            storage_path=str(pdf2),
            content_hash="2" * 64,
            status="queued",
        )
        db.add_all([d1, d2])
        db.flush()

        j1 = IngestionJob(document_id=d1.id, workspace_id=ws.id, status="queued", stage="queued")
        j2 = IngestionJob(document_id=d2.id, workspace_id=ws.id, status="queued", stage="queued")
        db.add_all([j1, j2])
        db.commit()
        j1_id, j2_id = str(j1.id), str(j2.id)
        d1_id, d2_id = d1.id, d2.id
    finally:
        db.close()

    vision_resp = MagicMock(status_code=200)
    vision_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "descriptions": [
                                        {
                                            "index": 1,
                                            "description": "Green chart showing Recall@5 gains.",
                                        }
                                    ]
                                }
                            )
                        }
                    ]
                }
            }
        ]
    }
    mock_post = MagicMock(return_value=vision_resp)

    with (
        patch("ingestion.vision.httpx.post", mock_post),
        patch("tasks.embed_texts", side_effect=lambda texts, **_: [[0.1] * 384 for _ in texts]),
    ):
        # Run 1 (cache miss): calls Gemini Vision once, persists description + indexes chunk
        process_document_task(j1_id)
        assert mock_post.call_count == 1

        # Run 2 (cache hit on same image hash + model_name): 0 new HTTP calls!
        process_document_task(j2_id)
        assert mock_post.call_count == 1

    db = TestingSessionLocal()
    try:
        v1 = db.execute(
            select(DocumentVisual).where(DocumentVisual.document_id == d1_id)
        ).scalar_one()
        v2 = db.execute(
            select(DocumentVisual).where(DocumentVisual.document_id == d2_id)
        ).scalar_one()
        assert v1.description == "Green chart showing Recall@5 gains."
        assert v1.model_name == "gemini-3.8-flash"
        assert v2.description == "Green chart showing Recall@5 gains."

        c2 = db.execute(
            select(DocumentChunk).where(DocumentChunk.document_id == d2_id)
        ).scalars().all()
        assert any("Green chart showing Recall@5 gains." in c.content for c in c2)
    finally:
        db.close()
