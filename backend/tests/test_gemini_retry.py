"""Offline unit tests for Gemini exponential backoff, model fallback, and Celery 429 throttling."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pymupdf
import pytest
from PIL import Image

from config import Settings, settings
from generation.llm_client import (
    LLMError,
    LLMRateLimitError,
    LLMUnavailableError,
    generate_text,
)
from models import Document, IngestionJob, User, Workspace
from tasks import process_document_task, set_session_local
from conftest import TestingSessionLocal


def _ok_resp(text: str = "ok") -> MagicMock:
    resp = MagicMock(status_code=200, headers={})
    resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": text}]}}]
    }
    return resp


def _err_resp(status_code: int, headers: dict[str, str] | None = None) -> MagicMock:
    resp = MagicMock(status_code=status_code)
    resp.headers = headers or {}
    return resp


def test_settings_gemini_resilience_defaults(monkeypatch: pytest.MonkeyPatch):
    """Settings defaults all Gemini models to gemini-3.5-flash-lite, 45s timeout, and fallbacks."""
    for key in (
        "GEMINI_GENERATION_MODEL",
        "GEMINI_VISION_MODEL",
        "GEMINI_EXPANSION_MODEL",
        "GEMINI_TIMEOUT_SECONDS",
        "GEMINI_FALLBACK_MODELS",
        "GEMINI_MAX_RETRIES",
    ):
        monkeypatch.delenv(key, raising=False)

    cfg = Settings()
    assert cfg.gemini_generation_model == "gemini-3.5-flash-lite"
    assert cfg.gemini_vision_model == "gemini-3.5-flash-lite"
    assert cfg.gemini_expansion_model == "gemini-3.5-flash-lite"
    assert cfg.gemini_timeout_seconds == 45.0
    assert cfg.gemini_max_retries == 2
    assert cfg.get_gemini_fallback_models("gemini-3.5-flash-lite") == [
        "gemini-3.1-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.8-flash",
    ]
    # Deduplicates against primary model
    assert cfg.get_gemini_fallback_models("gemini-3.1-flash-lite") == [
        "gemini-3.6-flash",
        "gemini-3.8-flash",
    ]


def test_429_and_503_exponential_backoff_jitter_and_retry_after(
    monkeypatch: pytest.MonkeyPatch,
):
    """Retries 429 (honoring Retry-After) and 503 with exponential backoff + jitter."""
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(settings, "gemini_generation_model", "gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "gemini_max_retries", 2)
    monkeypatch.setattr(settings, "gemini_fallback_models", "gemini-3.1-flash-lite")
    monkeypatch.setattr("generation.llm_client.random.uniform", lambda _a, b: b * 0.5)

    slept: list[float] = []
    monkeypatch.setattr("generation.llm_client.time.sleep", slept.append)

    mock_post = MagicMock(
        side_effect=[
            _err_resp(429, headers={"Retry-After": "3"}),
            _err_resp(503),
            _ok_resp("Recovered after backoff"),
        ]
    )
    monkeypatch.setattr("generation.llm_client.httpx.post", mock_post)

    result = generate_text("Test prompt")
    assert result == "Recovered after backoff"
    assert mock_post.call_count == 3
    assert len(slept) == 2
    assert slept[0] == 3.0  # Honored Retry-After: 3
    assert slept[1] > 1.0   # Exponential backoff + jitter for attempt=1


def test_read_timeout_auto_failover_to_fallback_model(
    monkeypatch: pytest.MonkeyPatch,
):
    """Exhausting retries on ReadTimeout fails over from gemini-3.5-flash-lite to gemini-3.1-flash-lite."""
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(settings, "gemini_generation_model", "gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "gemini_max_retries", 1)
    monkeypatch.setattr(
        settings,
        "gemini_fallback_models",
        "gemini-3.1-flash-lite,gemini-3.6-flash",
    )
    monkeypatch.setattr("generation.llm_client.time.sleep", lambda _: None)

    mock_post = MagicMock(
        side_effect=[
            httpx.ReadTimeout("timeout 1"),
            httpx.ReadTimeout("timeout 2"),
            _ok_resp("Served by fallback"),
        ]
    )
    monkeypatch.setattr("generation.llm_client.httpx.post", mock_post)

    result = generate_text("Hello")
    assert result == "Served by fallback"
    urls = [c[0][0] for c in mock_post.call_args_list]
    assert "gemini-3.5-flash-lite:generateContent" in urls[0]
    assert "gemini-3.5-flash-lite:generateContent" in urls[1]
    assert "gemini-3.1-flash-lite:generateContent" in urls[2]


@pytest.mark.parametrize("status_code", [400, 401, 403])
def test_permanent_client_errors_fail_fast_without_retry_or_fallback(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
):
    """Permanent 400/401/403 errors fail immediately with 0 retries and 0 fallback calls."""
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(settings, "gemini_max_retries", 2)
    monkeypatch.setattr(settings, "gemini_fallback_models", "gemini-3.1-flash-lite")
    sleep_mock = MagicMock()
    monkeypatch.setattr("generation.llm_client.time.sleep", sleep_mock)

    mock_post = MagicMock(return_value=_err_resp(status_code))
    monkeypatch.setattr("generation.llm_client.httpx.post", mock_post)

    with pytest.raises(LLMError) as exc_info:
        generate_text("Hello")

    assert f"HTTP {status_code}" in str(exc_info.value)
    assert mock_post.call_count == 1
    sleep_mock.assert_not_called()


def test_exhausted_primary_and_fallbacks_surface_typed_errors(
    monkeypatch: pytest.MonkeyPatch,
):
    """Surfaces LLMRateLimitError or LLMUnavailableError when all models fail."""
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(settings, "gemini_generation_model", "gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "gemini_max_retries", 1)
    monkeypatch.setattr(settings, "gemini_fallback_models", "gemini-3.1-flash-lite")
    monkeypatch.setattr("generation.llm_client.time.sleep", lambda _: None)

    mock_429 = MagicMock(return_value=_err_resp(429))
    monkeypatch.setattr("generation.llm_client.httpx.post", mock_429)
    with pytest.raises(LLMRateLimitError):
        generate_text("Hello")
    assert mock_429.call_count == 4  # 2 attempts * 2 models

    mock_503 = MagicMock(return_value=_err_resp(503))
    monkeypatch.setattr("generation.llm_client.httpx.post", mock_503)
    with pytest.raises(LLMUnavailableError):
        generate_text("Hello")
    assert mock_503.call_count == 4


def test_celery_task_requeues_with_exponential_backoff_on_429(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Celery process_document_task catches Gemini 429 and calls self.retry(countdown=...)."""
    buf = io.BytesIO()
    Image.new("RGB", (20, 20), color=(50, 120, 200)).save(buf, format="PNG")
    img_bytes = buf.getvalue()

    pdf_path = tmp_path / "rate_limit.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Sample PDF text.")
    page.insert_image(pymupdf.Rect(72, 100, 140, 168), stream=img_bytes)
    doc.save(str(pdf_path))
    doc.close()

    monkeypatch.setattr(settings, "enable_vision_interpretation", True)
    monkeypatch.setattr(settings, "gemini_api_key", "secret-vision-key")
    monkeypatch.setattr(settings, "gemini_max_retries", 0)
    monkeypatch.setattr(settings, "gemini_fallback_models", "")
    monkeypatch.setattr("generation.llm_client.time.sleep", lambda _: None)
    monkeypatch.setattr(
        "ingestion.vision.httpx.post",
        MagicMock(return_value=_err_resp(429)),
    )

    class _RetryCalled(Exception):
        def __init__(self, countdown: int):
            self.countdown = countdown

    def _fake_retry(*, exc=None, countdown: int = 0):
        raise _RetryCalled(countdown)

    monkeypatch.setattr(process_document_task, "retry", _fake_retry)

    set_session_local(TestingSessionLocal)
    db = TestingSessionLocal()
    try:
        user = User(email="celeryretry@example.com", password_hash="hashed")
        db.add(user)
        db.flush()
        ws = Workspace(name="Retry WS", owner_id=user.id)
        db.add(ws)
        db.flush()
        d = Document(
            workspace_id=ws.id,
            filename="rate_limit.pdf",
            file_type="pdf",
            file_size_bytes=pdf_path.stat().st_size,
            storage_path=str(pdf_path),
            content_hash=hashlib.sha256(img_bytes).hexdigest(),
            status="queued",
        )
        db.add(d)
        db.flush()
        job = IngestionJob(
            document_id=d.id,
            workspace_id=ws.id,
            status="queued",
            stage="queued",
        )
        db.add(job)
        db.commit()
        job_id = str(job.id)
    finally:
        db.close()

    with pytest.raises(_RetryCalled) as retry_exc:
        process_document_task(job_id)

    assert retry_exc.value.countdown == 15

    db = TestingSessionLocal()
    try:
        persisted_job = db.get(IngestionJob, job.id)
        assert persisted_job is not None
        assert persisted_job.status == "retrying"
    finally:
        db.close()
