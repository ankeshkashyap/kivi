"""Controlled free-tier Gemini multi-query expansion with graceful fallback."""

from __future__ import annotations

import json
import logging
import re

import httpx

from config import settings

logger = logging.getLogger(__name__)

_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


def _parse_variations(raw_text: str) -> list[str]:
    """Extract candidate query strings from a JSON array or bulleted/numbered lines."""
    cleaned = _FENCE_RE.sub("", raw_text.strip()).strip()
    if not cleaned:
        return []

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, str)]
    except (ValueError, TypeError):
        pass

    lines: list[str] = []
    for line in cleaned.splitlines():
        item = _BULLET_RE.sub("", line).strip().strip("\"'")
        if item:
            lines.append(item)
    return lines


def expand_query(
    query: str,
    max_variations: int | None = None,
) -> tuple[list[str], bool]:
    """Generate up to ``max_variations`` search phrasings via Gemini free tier.

    Always returns ``(queries_to_run, expanded_flag)`` where index 0 is the
    normalized original query. Falls back cleanly to ``([normalized], False)``
    when ``GEMINI_API_KEY`` is missing, Gemini errors/rate-limits, or parsing fails.
    """
    normalized = " ".join(query.split())
    if not normalized:
        return ([], False)

    limit = (
        settings.multi_query_max_variations
        if max_variations is None
        else max_variations
    )
    if limit <= 0:
        return ([normalized], False)

    api_key = settings.gemini_api_key.strip()
    if not api_key:
        logger.warning("GEMINI_API_KEY is not configured; skipping query expansion.")
        return ([normalized], False)

    model = settings.gemini_expansion_model.strip()
    url = f"{_GEMINI_BASE_URL}/{model}:generateContent"
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": (
                            f"Generate up to {limit} concise search query variations "
                            "for retrieving relevant document passages (include abbreviations, "
                            "technical synonyms, and alternative phrasings). "
                            "Return ONLY a JSON array of strings.\n\n"
                            f"Original query: {normalized}"
                        )
                    }
                ]
            }
        ],
        "generationConfig": {"temperature": 0.2},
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
        logger.warning(
            "Gemini query expansion request failed (%s); falling back to original query.",
            type(exc).__name__,
        )
        return ([normalized], False)

    if response.status_code != 200:
        logger.warning(
            "Gemini query expansion returned HTTP %s; falling back to original query.",
            response.status_code,
        )
        return ([normalized], False)

    try:
        data = response.json()
        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
    except (ValueError, KeyError, IndexError, TypeError):
        logger.warning(
            "Failed to parse Gemini query expansion response; falling back to original query."
        )
        return ([normalized], False)

    seen = {normalized.lower()}
    variations: list[str] = []
    for candidate in _parse_variations(str(raw_text)):
        item = " ".join(candidate.split())
        if not item or item.lower() in seen:
            continue
        seen.add(item.lower())
        variations.append(item)
        if len(variations) >= limit:
            break

    if not variations:
        return ([normalized], False)

    return ([normalized, *variations], True)
