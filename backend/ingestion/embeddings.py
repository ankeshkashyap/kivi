"""Local CPU embedding service using sentence-transformers."""

from __future__ import annotations

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from config import settings

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbeddingError(Exception):
    """Raised when loading the embedding model or encoding text fails."""


@lru_cache(maxsize=4)
def _get_model(model_name: str) -> SentenceTransformer:
    """Lazily load and cache a SentenceTransformer model on CPU."""
    try:
        return SentenceTransformer(model_name, device="cpu")
    except Exception as exc:
        raise EmbeddingError(
            f"Failed to load embedding model '{model_name}'."
        ) from exc


def clear_model_cache() -> None:
    """Clear the cached embedding models (primarily for testing)."""
    _get_model.cache_clear()


def embed_texts(
    texts: list[str],
    model_name: str | None = None,
    batch_size: int | None = None,
) -> list[list[float]]:
    """Embed a list of document texts into unit-normalized float vectors on CPU.

    Returns ``[]`` immediately for an empty input list without loading the model.
    """
    if not texts:
        return []

    target_model = (model_name or settings.embedding_model_name).strip()
    target_batch_size = (
        batch_size if batch_size is not None else settings.embedding_batch_size
    )
    if not target_model:
        raise EmbeddingError("Embedding model name must not be empty.")
    if target_batch_size <= 0:
        raise EmbeddingError("Embedding batch size must be > 0.")

    model = _get_model(target_model)
    try:
        raw_vectors = model.encode(
            texts,
            batch_size=target_batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    except Exception as exc:
        raise EmbeddingError("Failed to generate text embeddings.") from exc

    vectors = [[float(x) for x in vec] for vec in raw_vectors]
    if len(vectors) != len(texts):
        raise EmbeddingError("Embedding output count did not match input count.")
    for vec in vectors:
        if len(vec) != settings.embedding_dim:
            raise EmbeddingError(
                f"Expected {settings.embedding_dim}-dimensional embedding, got {len(vec)}."
            )
    return vectors


def embed_query(query: str, model_name: str | None = None) -> list[float]:
    """Embed a single search query into a unit-normalized float vector on CPU.

    Applies the BGE retrieval query prefix when using a BGE model.
    """
    if not isinstance(query, str) or not query.strip():
        raise EmbeddingError("Search query must not be empty.")

    target_model = (model_name or settings.embedding_model_name).strip()
    cleaned = query.strip()
    formatted = (
        f"{_BGE_QUERY_PREFIX}{cleaned}"
        if "bge" in target_model.lower()
        else cleaned
    )
    return embed_texts([formatted], model_name=target_model, batch_size=1)[0]
