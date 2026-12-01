"""Local CPU cross-encoder reranker using sentence-transformers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence

from sentence_transformers import CrossEncoder

from config import settings


class RerankerError(Exception):
    """Raised when loading the cross-encoder model or scoring candidates fails."""


@dataclass(frozen=True)
class RerankedCandidate:
    """A candidate annotated with cross-encoder score and 1-indexed rank."""

    candidate: Any
    rerank_score: float
    rerank_rank: int


@lru_cache(maxsize=2)
def _get_cross_encoder(model_name: str) -> CrossEncoder:
    """Lazily load and cache a CrossEncoder model on CPU."""
    try:
        return CrossEncoder(model_name, device="cpu")
    except Exception as exc:
        raise RerankerError(
            f"Failed to load reranker model '{model_name}'."
        ) from exc


def clear_reranker_cache() -> None:
    """Clear cached cross-encoder models (primarily for test isolation)."""
    _get_cross_encoder.cache_clear()


def rerank_candidates(
    query: str,
    candidates: Sequence[Any],
    top_k: int,
    model_name: str | None = None,
) -> list[RerankedCandidate]:
    """Re-score candidates with a local CPU cross-encoder and return top_k."""
    if not isinstance(query, str) or not query.strip():
        raise RerankerError("Search query must not be empty.")
    if top_k <= 0:
        raise RerankerError("top_k must be > 0.")
    if not candidates:
        return []

    target_model = (model_name or settings.reranker_model_name).strip()
    if not target_model:
        raise RerankerError("Reranker model name must not be empty.")

    cleaned_query = query.strip()
    pairs = [(cleaned_query, cand.content) for cand in candidates]

    model = _get_cross_encoder(target_model)
    try:
        raw_scores = model.predict(pairs, show_progress_bar=False)
    except Exception as exc:
        raise RerankerError("Failed to score candidates with reranker.") from exc

    scores = [float(s) for s in raw_scores]
    if len(scores) != len(candidates):
        raise RerankerError("Reranker score count did not match candidate count.")

    paired = list(zip(candidates, scores))
    paired.sort(
        key=lambda item: (
            -item[1],
            -float(getattr(item[0], "score", 0.0)),
            int(getattr(item[0], "chunk_index", 0)),
            str(getattr(item[0], "chunk_id", "")),
        )
    )

    return [
        RerankedCandidate(
            candidate=cand,
            rerank_score=round(score, 6),
            rerank_rank=rank,
        )
        for rank, (cand, score) in enumerate(paired[:top_k], start=1)
    ]
