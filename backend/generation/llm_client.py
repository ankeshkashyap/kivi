"""Reusable Gemini free-tier REST client with typed error boundaries."""

from __future__ import annotations

import logging
import random
import time
from typing import Any, Callable, Sequence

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


def _parse_retry_after_seconds(response: httpx.Response) -> float | None:
    """Parse numeric Retry-After header (seconds) safely, returning None if absent."""
    headers = getattr(response, "headers", None)
    if headers is None or not hasattr(headers, "get"):
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if not isinstance(raw, (str, int, float)):
        return None
    try:
        val = float(str(raw).strip())
    except (ValueError, TypeError):
        return None
    if val < 0:
        return None
    return min(val, 10.0)


def post_gemini_with_retry(
    primary_model: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout_seconds: float | None = None,
    max_retries: int | None = None,
    fallback_models: Sequence[str] | None = None,
    max_total_wait_seconds: float = 20.0,
    post_fn: Callable[..., httpx.Response] | None = None,
) -> tuple[httpx.Response, str]:
    """Send a Gemini generateContent request with exponential backoff, jitter, and fallback.

    - Retries transient 429, 5xx (including 503), and httpx.HTTPError (ReadTimeout, etc.)
      with exponential backoff + random jitter, honoring Retry-After headers.
    - Fails fast immediately (0 retries, 0 fallback) on permanent 400/401/403 errors.
    - Automatically fails over through ``fallback_models`` if retries are exhausted.
    """
    resolved_key = (settings.gemini_api_key if api_key is None else api_key).strip()
    if not resolved_key:
        raise LLMConfigurationError("GEMINI_API_KEY is not configured.")

    cleaned_primary = primary_model.strip()
    if not cleaned_primary:
        raise LLMConfigurationError("Gemini generation model must not be empty.")

    if fallback_models is None:
        fallbacks = settings.get_gemini_fallback_models(cleaned_primary)
    else:
        seen = {cleaned_primary.lower()}
        fallbacks = []
        for m in fallback_models:
            c = m.strip()
            if c and c.lower() not in seen:
                seen.add(c.lower())
                fallbacks.append(c)

    model_chain = [cleaned_primary, *fallbacks]
    retries = settings.gemini_max_retries if max_retries is None else max(0, max_retries)
    timeout = (
        settings.gemini_timeout_seconds if timeout_seconds is None else timeout_seconds
    )
    sender = httpx.post if post_fn is None else post_fn

    total_slept = 0.0
    last_error: LLMError | None = None

    for model_idx, model_name in enumerate(model_chain):
        url = f"{_GEMINI_BASE_URL}/{model_name}:generateContent"
        for attempt in range(retries + 1):
            retry_after: float | None = None
            try:
                response = sender(
                    url,
                    headers={
                        "x-goog-api-key": resolved_key,
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=timeout,
                )
            except httpx.HTTPError as exc:
                last_error = LLMUnavailableError(
                    "Gemini service is temporarily unavailable."
                )
                logger.warning(
                    "Gemini model=%s attempt=%d/%d failed (%s).",
                    model_name,
                    attempt + 1,
                    retries + 1,
                    type(exc).__name__,
                )
            else:
                if response.status_code == 200:
                    if model_idx > 0 or attempt > 0:
                        logger.info(
                            "Gemini request succeeded with model=%s (attempt=%d).",
                            model_name,
                            attempt + 1,
                        )
                    return response, model_name

                if response.status_code == 429:
                    retry_after = _parse_retry_after_seconds(response)
                    last_error = LLMRateLimitError(
                        "Gemini rate limit exceeded (HTTP 429)."
                    )
                    logger.warning(
                        "Gemini rate limit exceeded (HTTP 429) on model=%s attempt=%d/%d.",
                        model_name,
                        attempt + 1,
                        retries + 1,
                    )
                elif response.status_code >= 500:
                    retry_after = _parse_retry_after_seconds(response)
                    last_error = LLMUnavailableError(
                        f"Gemini service unavailable (HTTP {response.status_code})."
                    )
                    logger.warning(
                        "Gemini returned HTTP %s on model=%s attempt=%d/%d.",
                        response.status_code,
                        model_name,
                        attempt + 1,
                        retries + 1,
                    )
                else:
                    logger.warning(
                        "Gemini rejected request with permanent HTTP %s on model=%s.",
                        response.status_code,
                        model_name,
                    )
                    raise LLMError(
                        f"Gemini request failed (HTTP {response.status_code})."
                    )

            has_more_attempts_on_model = attempt < retries
            has_fallback_model = model_idx < len(model_chain) - 1
            if not has_more_attempts_on_model and not has_fallback_model:
                break

            base_delay = min(8.0, 0.5 * (2**attempt))
            delay = base_delay + random.uniform(0.0, 0.35 * base_delay)
            if retry_after is not None:
                delay = max(delay, retry_after)

            remaining_budget = max_total_wait_seconds - total_slept
            if remaining_budget <= 0:
                logger.warning(
                    "Gemini retry wait budget (%.1fs) exhausted; failing fast.",
                    max_total_wait_seconds,
                )
                assert last_error is not None
                raise last_error

            sleep_for = min(delay, remaining_budget)
            if sleep_for > 0:
                time.sleep(sleep_for)
                total_slept += sleep_for

            if not has_more_attempts_on_model and has_fallback_model:
                logger.warning(
                    "Exhausted retries on Gemini model=%s; failing over to %s.",
                    model_name,
                    model_chain[model_idx + 1],
                )

    assert last_error is not None
    raise last_error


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

    response, _used_model = post_gemini_with_retry(
        target_model,
        payload,
        api_key=api_key,
        post_fn=httpx.post,
    )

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
