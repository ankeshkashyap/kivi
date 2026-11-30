"""Offline unit tests for the local CPU embedding service (Day 5, Subgoal 2)."""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import pytest

from config import settings
from ingestion.embeddings import (
    _BGE_QUERY_PREFIX,
    EmbeddingError,
    clear_model_cache,
    embed_query,
    embed_texts,
)


@pytest.fixture(autouse=True)
def reset_embedding_cache():
    """Ensure the lru_cache model loader starts and ends clean per test."""
    clear_model_cache()
    yield
    clear_model_cache()


def _unit_vector(dim: int = 384, value: float = 1.0) -> list[float]:
    norm = math.sqrt(dim * (value * value))
    return [value / norm] * dim


def test_embed_texts_empty_list_skips_model_load(monkeypatch: pytest.MonkeyPatch):
    """Empty input [] returns [] without instantiating SentenceTransformer."""
    ctor = MagicMock()
    monkeypatch.setattr("ingestion.embeddings.SentenceTransformer", ctor)

    assert embed_texts([]) == []
    ctor.assert_not_called()


def test_embed_texts_caches_model_and_returns_normalized_vectors(
    monkeypatch: pytest.MonkeyPatch,
):
    """Model loads once per process on CPU, uses normalize_embeddings=True, and never adds BGE prefix."""
    fake_model = MagicMock()
    vec_a = _unit_vector(settings.embedding_dim, 1.0)
    vec_b = _unit_vector(settings.embedding_dim, 2.0)
    fake_model.encode.return_value = [vec_a, vec_b]

    ctor = MagicMock(return_value=fake_model)
    monkeypatch.setattr("ingestion.embeddings.SentenceTransformer", ctor)

    res1 = embed_texts(["chunk one", "chunk two"], batch_size=16)
    res2 = embed_texts(["chunk three", "chunk four"], batch_size=16)

    # Cached loader called only once for the same model name
    ctor.assert_called_once_with(settings.embedding_model_name, device="cpu")
    assert len(res1) == 2
    assert len(res1[0]) == settings.embedding_dim
    assert len(res2) == 2

    # Verify normalize_embeddings=True and no BGE prefix on document chunks
    first_call_args, first_call_kwargs = fake_model.encode.call_args_list[0]
    assert first_call_args[0] == ["chunk one", "chunk two"]
    assert first_call_kwargs["batch_size"] == 16
    assert first_call_kwargs["normalize_embeddings"] is True
    assert first_call_kwargs["show_progress_bar"] is False


def test_embed_query_applies_bge_prefix(monkeypatch: pytest.MonkeyPatch):
    """embed_query prepends the BGE retrieval prefix for BGE models."""
    fake_model = MagicMock()
    fake_model.encode.return_value = [_unit_vector(settings.embedding_dim)]
    monkeypatch.setattr(
        "ingestion.embeddings.SentenceTransformer", MagicMock(return_value=fake_model)
    )

    vec = embed_query("  what is kivi?  ", model_name="BAAI/bge-small-en-v1.5")
    assert len(vec) == settings.embedding_dim
    encoded_inputs = fake_model.encode.call_args[0][0]
    assert encoded_inputs == [f"{_BGE_QUERY_PREFIX}what is kivi?"]


def test_embed_query_non_bge_model_omits_prefix(monkeypatch: pytest.MonkeyPatch):
    """Non-BGE models receive the cleaned query without the BGE prefix."""
    fake_model = MagicMock()
    fake_model.encode.return_value = [_unit_vector(settings.embedding_dim)]
    monkeypatch.setattr(
        "ingestion.embeddings.SentenceTransformer", MagicMock(return_value=fake_model)
    )

    embed_query("hello world", model_name="sentence-transformers/all-MiniLM-L6-v2")
    encoded_inputs = fake_model.encode.call_args[0][0]
    assert encoded_inputs == ["hello world"]


@pytest.mark.parametrize("bad_query", ["", "   ", "\n\t"])
def test_embed_query_rejects_empty_or_whitespace(bad_query: str):
    """Empty or whitespace-only queries raise EmbeddingError."""
    with pytest.raises(EmbeddingError, match="empty"):
        embed_query(bad_query)


def test_embed_wraps_model_load_failure(monkeypatch: pytest.MonkeyPatch):
    """Model initialization exceptions are wrapped in EmbeddingError cleanly."""
    monkeypatch.setattr(
        "ingestion.embeddings.SentenceTransformer",
        MagicMock(side_effect=RuntimeError("raw internal huggingface trace")),
    )

    with pytest.raises(EmbeddingError, match="Failed to load embedding model") as exc_info:
        embed_texts(["hello"])
    assert "raw internal huggingface trace" not in str(exc_info.value)


def test_embed_wraps_encode_failure(monkeypatch: pytest.MonkeyPatch):
    """Inference exceptions are wrapped in EmbeddingError without leaking raw traces."""
    fake_model = MagicMock()
    fake_model.encode.side_effect = RuntimeError("cuda oom internal trace")
    monkeypatch.setattr(
        "ingestion.embeddings.SentenceTransformer", MagicMock(return_value=fake_model)
    )

    with pytest.raises(EmbeddingError, match="Failed to generate text embeddings") as exc_info:
        embed_texts(["hello"])
    assert "cuda oom internal trace" not in str(exc_info.value)


def test_embed_rejects_wrong_dimension(monkeypatch: pytest.MonkeyPatch):
    """Dimension mismatch raises EmbeddingError."""
    fake_model = MagicMock()
    fake_model.encode.return_value = [[0.1, 0.2]]
    monkeypatch.setattr(
        "ingestion.embeddings.SentenceTransformer", MagicMock(return_value=fake_model)
    )

    with pytest.raises(EmbeddingError, match="Expected 384-dimensional"):
        embed_texts(["hello"])
