"""Offline unit tests for the local CPU cross-encoder reranker (Day 7, Subgoal 1)."""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import pytest

from config import Settings, settings
from retrieval.reranker import (
    RerankerError,
    clear_reranker_cache,
    rerank_candidates,
)
from schemas import HybridSearchResult


@pytest.fixture(autouse=True)
def reset_reranker_cache():
    """Ensure the lru_cache cross-encoder loader starts and ends clean per test."""
    clear_reranker_cache()
    yield
    clear_reranker_cache()


def _cand(
    chunk_index: int,
    content: str,
    score: float = 0.5,
    chunk_id: uuid.UUID | None = None,
) -> HybridSearchResult:
    return HybridSearchResult(
        chunk_id=chunk_id or uuid.uuid4(),
        document_id=uuid.uuid4(),
        chunk_index=chunk_index,
        page_number=1,
        section_heading=None,
        content=content,
        score=score,
        vector_rank=1,
        lexical_rank=None,
        vector_score=score,
        lexical_score=None,
        sources=["vector"],
    )


def test_settings_reranker_defaults_and_validation(monkeypatch: pytest.MonkeyPatch):
    """Settings defaults RERANKER_MODEL_NAME/LIMIT and rejects invalid values."""
    monkeypatch.delenv("RERANKER_MODEL_NAME", raising=False)
    monkeypatch.delenv("RERANKER_CANDIDATE_LIMIT", raising=False)
    cfg = Settings()
    assert cfg.reranker_model_name == "cross-encoder/ms-marco-MiniLM-L6-v2"
    assert cfg.reranker_candidate_limit == 20

    for bad_model, bad_limit in [
        ("cross-encoder/ms-marco-MiniLM-L6-v2", "0"),
        ("cross-encoder/ms-marco-MiniLM-L6-v2", "-5"),
        ("   ", "20"),
    ]:
        monkeypatch.setenv("RERANKER_MODEL_NAME", bad_model)
        monkeypatch.setenv("RERANKER_CANDIDATE_LIMIT", bad_limit)
        with pytest.raises(ValueError):
            Settings()


def test_rerank_empty_candidates_skips_model_load(monkeypatch: pytest.MonkeyPatch):
    """Empty candidates short-circuit to [] without loading CrossEncoder."""
    ctor = MagicMock()
    monkeypatch.setattr("retrieval.reranker.CrossEncoder", ctor)

    assert rerank_candidates("what is rrf?", [], top_k=5) == []
    ctor.assert_not_called()


def test_rerank_caches_model_reorders_and_truncates(monkeypatch: pytest.MonkeyPatch):
    """Model loads once on CPU, scores (query, content) pairs, reorders, and truncates."""
    fake_model = MagicMock()
    fake_model.predict.side_effect = [
        [0.12, 0.91, 0.45],
        [0.77],
    ]
    ctor = MagicMock(return_value=fake_model)
    monkeypatch.setattr("retrieval.reranker.CrossEncoder", ctor)

    c0 = _cand(0, "low relevance", score=0.9)
    c1 = _cand(1, "high relevance", score=0.2)
    c2 = _cand(2, "medium relevance", score=0.5)

    reranked = rerank_candidates("  hybrid search  ", [c0, c1, c2], top_k=2)
    assert len(reranked) == 2
    assert [r.candidate.chunk_id for r in reranked] == [c1.chunk_id, c2.chunk_id]
    assert [r.rerank_rank for r in reranked] == [1, 2]
    assert reranked[0].rerank_score == pytest.approx(0.91)
    assert reranked[1].rerank_score == pytest.approx(0.45)

    # Single-candidate second call reuses cached model and handles len(candidates) < top_k
    single = rerank_candidates("another query", [c0], top_k=5)
    assert len(single) == 1
    assert single[0].rerank_rank == 1
    assert single[0].rerank_score == pytest.approx(0.77)

    ctor.assert_called_once_with(settings.reranker_model_name, device="cpu")
    first_pairs = fake_model.predict.call_args_list[0][0][0]
    assert first_pairs == [
        ("hybrid search", "low relevance"),
        ("hybrid search", "high relevance"),
        ("hybrid search", "medium relevance"),
    ]


def test_rerank_deterministic_tie_breaking(monkeypatch: pytest.MonkeyPatch):
    """Identical rerank scores break ties by prior RRF score, chunk_index, then chunk_id."""
    fake_model = MagicMock()
    fake_model.predict.return_value = [0.8, 0.8, 0.8]
    monkeypatch.setattr(
        "retrieval.reranker.CrossEncoder", MagicMock(return_value=fake_model)
    )

    c_low_prior = _cand(0, "a", score=0.2)
    c_high_prior_idx2 = _cand(2, "b", score=0.9)
    c_high_prior_idx1 = _cand(1, "c", score=0.9)

    reranked = rerank_candidates(
        "tie query", [c_low_prior, c_high_prior_idx2, c_high_prior_idx1], top_k=3
    )
    assert [r.candidate.chunk_id for r in reranked] == [
        c_high_prior_idx1.chunk_id,
        c_high_prior_idx2.chunk_id,
        c_low_prior.chunk_id,
    ]


@pytest.mark.parametrize("bad_query", ["", "   ", "\n\t"])
def test_rerank_rejects_blank_query(bad_query: str):
    """Blank or whitespace-only query raises RerankerError."""
    with pytest.raises(RerankerError, match="empty"):
        rerank_candidates(bad_query, [_cand(0, "text")], top_k=3)


def test_rerank_wraps_load_predict_and_count_errors(monkeypatch: pytest.MonkeyPatch):
    """Load failures, predict failures, and score count mismatches raise RerankerError."""
    monkeypatch.setattr(
        "retrieval.reranker.CrossEncoder",
        MagicMock(side_effect=RuntimeError("raw hf load trace")),
    )
    with pytest.raises(RerankerError, match="Failed to load reranker model") as exc_load:
        rerank_candidates("query", [_cand(0, "text")], top_k=1)
    assert "raw hf load trace" not in str(exc_load.value)

    clear_reranker_cache()
    fake_model = MagicMock()
    fake_model.predict.side_effect = RuntimeError("raw predict oom")
    monkeypatch.setattr(
        "retrieval.reranker.CrossEncoder", MagicMock(return_value=fake_model)
    )
    with pytest.raises(RerankerError, match="Failed to score candidates") as exc_pred:
        rerank_candidates("query", [_cand(0, "text")], top_k=1)
    assert "raw predict oom" not in str(exc_pred.value)

    clear_reranker_cache()
    bad_count_model = MagicMock()
    bad_count_model.predict.return_value = [0.5, 0.6]
    monkeypatch.setattr(
        "retrieval.reranker.CrossEncoder", MagicMock(return_value=bad_count_model)
    )
    with pytest.raises(RerankerError, match="count did not match"):
        rerank_candidates("query", [_cand(0, "text")], top_k=1)
