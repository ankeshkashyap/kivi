"""Reusable Gemini free-tier REST client with typed error boundaries."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from config import settings

logger = logging.getLogger(__name__)

_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"


class LLMError(Exception):
    """Base exception for Gemini text generation failures."""


class LLMConfigurationError(LLMError):
    """Raised when GEMINI_API_KEY or model configuration is missing."""


class LLMRateLimitError(LLMError):
    """Raised when Gemini returns HTTP 429 RESOURCE_EXHAUSTED."""


class LLMUnavailableError(LLMError):
    """Raised on network errors, timeouts, or Gemini 5xx responses."""


def generate_text(
    prompt: str,
    *,
    system_instruction: str | None = None,
    model: str | None = None,
    temperature: float = 0.2,
    max_output_tokens: int = 1024,
    response_mime_type: str | None = None,
    response_schema: dict[str, Any] | None = None,
) -> str:
    """Call Gemini generateContent REST endpoint and return generated text."""
    api_key = settings.gemini_api_key.strip()
    if not api_key:
        raise LLMConfigurationError("GEMINI_API_KEY is not configured.")

    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        raise LLMError("Prompt must not be empty.")

    target_model = (model or settings.gemini_generation_model).strip()
    if not target_model:
        raise LLMConfigurationError("Gemini generation model must not be empty.")

    url = f"{_GEMINI_BASE_URL}/{target_model}:generateContent"
    gen_config: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
    }
    if response_mime_type:
        gen_config["responseMimeType"] = response_mime_type
    if response_schema is not None:
        gen_config["responseSchema"] = response_schema

    payload: dict[str, Any] = {
        "contents": [{"parts": [{"text": cleaned_prompt}]}],
        "generationConfig": gen_config,
    }
    if system_instruction and system_instruction.strip():
        payload["system_instruction"] = {
            "parts": [{"text": system_instruction.strip()}]
        }

    try:
        response = httpx.post(
            url,
            headers={
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=settings.gemini_timeout_seconds,
        )
    except httpx.HTTPError as exc:
        logger.warning("Gemini request failed (%s).", type(exc).__name__)
        raise LLMUnavailableError(
            "Gemini service is temporarily unavailable."
        ) from exc

    if response.status_code == 429:
        logger.warning("Gemini rate limit exceeded (HTTP 429).")
        raise LLMRateLimitError("Gemini rate limit exceeded (HTTP 429).")
    if response.status_code >= 500:
        logger.warning("Gemini returned server error HTTP %s.", response.status_code)
        raise LLMUnavailableError(
            f"Gemini service unavailable (HTTP {response.status_code})."
        )
    if response.status_code != 200:
        logger.warning("Gemini rejected request with HTTP %s.", response.status_code)
        raise LLMError(f"Gemini request failed (HTTP {response.status_code}).")

    try:
        data = response.json()
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(
            part["text"] for part in parts if isinstance(part.get("text"), str)
        ).strip()
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise LLMError("Gemini returned an empty or malformed response.") from exc

    if not text:
        raise LLMError("Gemini returned an empty response.")
    return text
