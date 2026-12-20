"""Application configuration read from environment variables."""

from __future__ import annotations

import os

from dotenv import load_dotenv

# Load .env from the backend directory (same as alembic/env.py).
load_dotenv()


class Settings:
    """Container for environment-driven configuration.

    Secrets are read from the environment and never hardcoded.
    """

    def __init__(self) -> None:
        self.database_url: str = os.getenv("DATABASE_URL", "")
        self.jwt_secret_key: str = os.getenv("JWT_SECRET_KEY", "")
        self.jwt_algorithm: str = os.getenv("JWT_ALGORITHM", "HS256")
        self.access_token_expires_minutes: int = int(
            os.getenv("ACCESS_TOKEN_EXPIRES_MINUTES", "30")
        )
        self.google_client_id: str = os.getenv("GOOGLE_CLIENT_ID", "")
        self.google_client_secret: str = os.getenv("GOOGLE_CLIENT_SECRET", "")
        self.google_client_id: str = os.getenv("GOOGLE_CLIENT_ID", "")
        self.google_client_secret: str = os.getenv("GOOGLE_CLIENT_SECRET", "")
        self.google_redirect_uri: str = os.getenv(
            "GOOGLE_REDIRECT_URI", "http://localhost:8000/auth/google/callback"
        )
        self.frontend_url: str = os.getenv("FRONTEND_URL", "http://localhost:5173")
        self.cors_origins: str = os.getenv("CORS_ORIGINS", "http://localhost:5173")

        # Ingestion pipeline
        self.redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        self.upload_dir: str = os.getenv("UPLOAD_DIR", "storage/uploads")
        self.max_upload_size_mb: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "25"))
        self.chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
        self.chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
        self.embedding_model_name: str = os.getenv(
            "EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5"
        )
        self.embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "384"))
        self.embedding_batch_size: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))

        # Hybrid retrieval
        self.rrf_k: int = int(os.getenv("RRF_K", "60"))
        self.hybrid_candidate_limit: int = int(
            os.getenv("HYBRID_CANDIDATE_LIMIT", "20")
        )

        # Cross-encoder reranker
        self.reranker_model_name: str = os.getenv(
            "RERANKER_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L6-v2"
        )
        self.reranker_candidate_limit: int = int(
            os.getenv("RERANKER_CANDIDATE_LIMIT", "20")
        )

        # Multi-query expansion (Gemini free tier)
        self.gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
        self.gemini_expansion_model: str = os.getenv(
            "GEMINI_EXPANSION_MODEL", "gemini-3.5-flash-lite"
        )
        self.multi_query_max_variations: int = int(
            os.getenv("MULTI_QUERY_MAX_VARIATIONS", "3")
        )
        self.gemini_timeout_seconds: float = float(
            os.getenv("GEMINI_TIMEOUT_SECONDS", "45.0")
        )
        self.gemini_fallback_models: str = os.getenv(
            "GEMINI_FALLBACK_MODELS",
            "gemini-3.1-flash-lite,gemini-3.6-flash,gemini-3.8-flash",
        )
        self.gemini_max_retries: int = int(os.getenv("GEMINI_MAX_RETRIES", "2"))

        # Answer generation & conversational memory
        self.gemini_generation_model: str = os.getenv(
            "GEMINI_GENERATION_MODEL", "gemini-3.5-flash-lite"
        )
        self.conversation_history_limit: int = int(
            os.getenv("CONVERSATION_HISTORY_LIMIT", "6")
        )
        self.rag_context_max_chars: int = int(
            os.getenv("RAG_CONTEXT_MAX_CHARS", "12000")
        )
        self.rag_default_top_k: int = int(os.getenv("RAG_DEFAULT_TOP_K", "5"))

        # Multimodal vision (Gemini free tier)
        self.enable_vision_interpretation: bool = (
            os.getenv("ENABLE_VISION_INTERPRETATION", "false").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        self.gemini_vision_model: str = os.getenv(
            "GEMINI_VISION_MODEL", "gemini-3.5-flash-lite"
        )
        self.vision_max_batch_size: int = int(
            os.getenv("VISION_MAX_BATCH_SIZE", "4")
        )

        self.validate_chunk_config()
        self.validate_embedding_config()
        self.validate_retrieval_config()
        self.validate_reranker_config()
        self.validate_expansion_config()
        self.validate_generation_config()
        self.validate_vision_config()

    def validate_chunk_config(self) -> None:
        """Ensure chunking parameters are positive and overlap < size."""
        if self.chunk_size <= 0 or self.chunk_overlap <= 0:
            raise ValueError("CHUNK_SIZE and CHUNK_OVERLAP must both be > 0.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be strictly less than CHUNK_SIZE.")

    def validate_embedding_config(self) -> None:
        """Ensure embedding parameters are valid and positive."""
        if self.embedding_dim <= 0 or self.embedding_batch_size <= 0:
            raise ValueError(
                "EMBEDDING_DIM and EMBEDDING_BATCH_SIZE must both be > 0."
            )
        if not self.embedding_model_name.strip():
            raise ValueError("EMBEDDING_MODEL_NAME must not be empty.")

    def validate_retrieval_config(self) -> None:
        """Ensure hybrid retrieval parameters are strictly positive."""
        if self.rrf_k <= 0 or self.hybrid_candidate_limit <= 0:
            raise ValueError(
                "RRF_K and HYBRID_CANDIDATE_LIMIT must both be > 0."
            )

    def validate_reranker_config(self) -> None:
        """Ensure cross-encoder reranker parameters are valid."""
        if self.reranker_candidate_limit <= 0:
            raise ValueError("RERANKER_CANDIDATE_LIMIT must be > 0.")
        if not self.reranker_model_name.strip():
            raise ValueError("RERANKER_MODEL_NAME must not be empty.")

    def validate_expansion_config(self) -> None:
        """Ensure multi-query expansion parameters are valid."""
        if not self.gemini_expansion_model.strip():
            raise ValueError("GEMINI_EXPANSION_MODEL must not be empty.")
        if not (1 <= self.multi_query_max_variations <= 5):
            raise ValueError("MULTI_QUERY_MAX_VARIATIONS must be between 1 and 5.")
        if self.gemini_timeout_seconds <= 0:
            raise ValueError("GEMINI_TIMEOUT_SECONDS must be > 0.")
        if self.gemini_max_retries < 0:
            raise ValueError("GEMINI_MAX_RETRIES must be >= 0.")

    def get_cors_origins(self) -> list[str]:
        """Return deduplicated CORS origins combining CORS_ORIGINS and FRONTEND_URL."""
        seen: set[str] = set()
        origins: list[str] = []
        for raw in [*self.cors_origins.split(","), self.frontend_url]:
            cleaned = raw.strip().rstrip("/")
            if not cleaned or cleaned in seen:
                continue
            seen.add(cleaned)
            origins.append(cleaned)
        return origins

    def get_gemini_fallback_models(
        self, primary_model: str | None = None
    ) -> list[str]:
        """Return deduplicated fallback models excluding ``primary_model``."""
        primary_norm = (primary_model or "").strip().lower()
        seen: set[str] = {primary_norm} if primary_norm else set()
        models: list[str] = []
        for raw in self.gemini_fallback_models.split(","):
            candidate = raw.strip()
            key = candidate.lower()
            if not candidate or key in seen:
                continue
            seen.add(key)
            models.append(candidate)
        return models

    def validate_generation_config(self) -> None:
        """Ensure generation and conversational memory parameters are valid."""
        if not self.gemini_generation_model.strip():
            raise ValueError("GEMINI_GENERATION_MODEL must not be empty.")
        if self.conversation_history_limit < 0:
            raise ValueError("CONVERSATION_HISTORY_LIMIT must be >= 0.")
        if self.rag_context_max_chars <= 0:
            raise ValueError("RAG_CONTEXT_MAX_CHARS must be > 0.")
        if not (1 <= self.rag_default_top_k <= 50):
            raise ValueError("RAG_DEFAULT_TOP_K must be between 1 and 50.")

    def validate_vision_config(self) -> None:
        """Ensure multimodal vision parameters are valid."""
        if not self.gemini_vision_model.strip():
            raise ValueError("GEMINI_VISION_MODEL must not be empty.")
        if not (1 <= self.vision_max_batch_size <= 16):
            raise ValueError("VISION_MAX_BATCH_SIZE must be between 1 and 16.")

    def validate(self) -> None:
        """Fail fast if required configuration is missing."""
        missing = []
        if not self.database_url:
            missing.append("DATABASE_URL")
        if not self.jwt_secret_key:
            missing.append("JWT_SECRET_KEY")
        if missing:
            raise RuntimeError(
                "Missing required environment variables: " + ", ".join(missing)
            )
        self.validate_chunk_config()
        self.validate_embedding_config()
        self.validate_retrieval_config()
        self.validate_reranker_config()
        self.validate_expansion_config()
        self.validate_generation_config()
        self.validate_vision_config()


settings = Settings()