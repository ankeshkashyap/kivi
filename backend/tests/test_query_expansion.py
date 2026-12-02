"""Offline unit tests for controlled multi-query expansion (Day 7, Subgoal 2)."""

from __future__ import annotations

from unittest.mock import MagicMock

import httpx
import pytest

from config import Settings, settings
from retrieval.query_expansion import expand_query


def _gemini_response(text: str, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": text}]}}]
    }
    return resp


def test_settings_expansion_defaults_and_validation(monkeypatch: pytest.MonkeyPatch):
    """Settings defaults Gemini expansion values and validates bounds."""
    for key in (
        "GEMINI_API_KEY",
        "GEMINI_EXPANSION_MODEL",
        "MULTI_QUERY_MAX_VARIATIONS",
        "GEMINI_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(key, raising=False)

    cfg = Settings()
    assert cfg.gemini_api_key == ""
    assert cfg.gemini_expansion_model == "gemini-3.5-flash-lite"
    assert cfg.multi_query_max_variations == 3
    assert cfg.gemini_timeout_seconds == 45.0

    for model, max_var, timeout in [
        ("   ", "3", "10.0"),
        ("gemini-3.5-flash-lite", "0", "10.0"),
        ("gemini-3.5-flash-lite", "6", "10.0"),
        ("gemini-3.5-flash-lite", "3", "0"),
        ("gemini-3.5-flash-lite", "3", "-1.5"),
    ]:
        monkeypatch.setenv("GEMINI_EXPANSION_MODEL", model)
        monkeypatch.setenv("MULTI_QUERY_MAX_VARIATIONS", max_var)
        monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", timeout)
        with pytest.raises(ValueError):
            Settings()


def test_expand_query_valid_json_fenced_and_header_auth(
    monkeypatch: pytest.MonkeyPatch,
):
    """Parses fenced JSON array, sends x-goog-api-key header, and preserves query[0]."""
    monkeypatch.setattr(settings, "gemini_api_key", "test-secret-key")
    monkeypatch.setattr(settings, "gemini_expansion_model", "gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "gemini_timeout_seconds", 5.0)

    mock_post = MagicMock(
        return_value=_gemini_response(
            '```json\n["Reciprocal Rank Fusion", "hybrid retrieval RRF"]\n```'
        )
    )
    monkeypatch.setattr("retrieval.query_expansion.httpx.post", mock_post)

    queries, expanded = expand_query("  RRF   fusion  ", max_variations=3)

    assert expanded is True
    assert queries == [
        "RRF fusion",
        "Reciprocal Rank Fusion",
        "hybrid retrieval RRF",
    ]

    url = mock_post.call_args[0][0]
    kwargs = mock_post.call_args[1]
    assert url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"
    assert "test-secret-key" not in url
    assert kwargs["headers"]["x-goog-api-key"] == "test-secret-key"
    assert kwargs["timeout"] == 5.0


def test_expand_query_numbered_list_dedup_and_truncation(
    monkeypatch: pytest.MonkeyPatch,
):
    """Parses numbered/bulleted lines, deduplicates case-insensitively, and truncates."""
    monkeypatch.setattr(settings, "gemini_api_key", "test-secret-key")
    raw = "\n".join(
        [
            "1. hybrid search",
            "2. dense and lexical retrieval",
            "- Dense and Lexical Retrieval",
            "3. RRF ranking",
            "4. fourth extra variation",
        ]
    )
    monkeypatch.setattr(
        "retrieval.query_expansion.httpx.post",
        MagicMock(return_value=_gemini_response(raw)),
    )

    queries, expanded = expand_query("Hybrid Search", max_variations=2)

    assert expanded is True
    assert queries == [
        "Hybrid Search",
        "dense and lexical retrieval",
        "RRF ranking",
    ]


def test_expand_query_missing_api_key_falls_back(monkeypatch: pytest.MonkeyPatch):
    """Blank GEMINI_API_KEY skips HTTP call and returns ([query], False)."""
    monkeypatch.setattr(settings, "gemini_api_key", "   ")
    mock_post = MagicMock()
    monkeypatch.setattr("retrieval.query_expansion.httpx.post", mock_post)

    queries, expanded = expand_query("cosine similarity")

    assert (queries, expanded) == (["cosine similarity"], False)
    mock_post.assert_not_called()


@pytest.mark.parametrize("status_code", [429, 500, 503])
def test_expand_query_http_error_falls_back(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
):
    """HTTP 429 and 5xx responses fall back cleanly to ([query], False)."""
    monkeypatch.setattr(settings, "gemini_api_key", "test-secret-key")
    monkeypatch.setattr("generation.llm_client.time.sleep", lambda _: None)
    monkeypatch.setattr(
        "retrieval.query_expansion.httpx.post",
        MagicMock(return_value=_gemini_response("", status_code=status_code)),
    )

    assert expand_query("pgvector index") == (["pgvector index"], False)


@pytest.mark.parametrize(
    "exc",
    [
        httpx.TimeoutException("timed out"),
        httpx.ConnectError("network unreachable"),
    ],
)
def test_expand_query_timeout_and_network_error_fall_back(
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
):
    """Timeouts and network errors fall back cleanly without raising."""
    monkeypatch.setattr(settings, "gemini_api_key", "test-secret-key")
    monkeypatch.setattr("generation.llm_client.time.sleep", lambda _: None)
    monkeypatch.setattr(
        "retrieval.query_expansion.httpx.post",
        MagicMock(side_effect=exc),
    )

    assert expand_query("HNSW index") == (["HNSW index"], False)


def test_expand_query_malformed_response_falls_back(monkeypatch: pytest.MonkeyPatch):
    """Malformed JSON or unexpected Gemini payload falls back cleanly."""
    monkeypatch.setattr(settings, "gemini_api_key", "test-secret-key")

    bad_resp = MagicMock()
    bad_resp.status_code = 200
    bad_resp.json.return_value = {"unexpected": "shape"}
    monkeypatch.setattr(
        "retrieval.query_expansion.httpx.post",
        MagicMock(return_value=bad_resp),
    )

    assert expand_query("vector search") == (["vector search"], False)
