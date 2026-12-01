"""Batched Gemini Vision visual description service with graceful quota fallback."""

from __future__ import annotations

import base64
import io
import json
import logging
import re
from typing import Any, Sequence

import httpx
from PIL import Image

from config import settings
from ingestion.multimodal import ExtractedVisual

logger = logging.getLogger(__name__)

_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

_VISION_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "descriptions": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "index": {"type": "INTEGER"},
                    "description": {"type": "STRING"},
                },
                "required": ["index", "description"],
            },
        }
    },
    "required": ["descriptions"],
}


def _detect_mime_type(image_bytes: bytes) -> str:
    """Infer raster MIME type via Pillow, defaulting to image/png."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            fmt = (img.format or "").upper()
        if fmt == "JPEG":
            return "image/jpeg"
        if fmt == "WEBP":
            return "image/webp"
    except Exception:
        pass
    return "image/png"


def describe_visuals_batched(
    visuals: Sequence[ExtractedVisual],
    *,
    model_name: str | None = None,
    max_batch_size: int | None = None,
) -> dict[str, str]:
    """Generate concise search descriptions for image visuals via Gemini Vision.

    Returns ``{content_hash: description}`` and degrades gracefully to partial
    or empty results on missing API key, HTTP 429, timeouts, 5xx, or bad JSON.
    """
    targets = [
        v for v in visuals if v.element_type == "image" and v.image_bytes
    ]
    if not targets:
        return {}

    api_key = settings.gemini_api_key.strip()
    if not api_key:
        logger.warning("GEMINI_API_KEY is not configured; skipping vision descriptions.")
        return {}

    target_model = (model_name or settings.gemini_vision_model).strip()
    batch_size = (
        settings.vision_max_batch_size
        if max_batch_size is None
        else max(1, max_batch_size)
    )
    url = f"{_GEMINI_BASE_URL}/{target_model}:generateContent"

    descriptions: dict[str, str] = {}
    for start in range(0, len(targets), batch_size):
        batch = targets[start : start + batch_size]
        parts: list[dict[str, Any]] = [
            {
                "text": (
                    "Describe each labeled image concisely for document search "
                    "(capture chart axes/trends, diagram components, or visible text). "
                    "Return JSON matching the schema."
                )
            }
        ]
        for idx, vis in enumerate(batch, start=1):
            assert vis.image_bytes is not None
            parts.append({"text": f"Image {idx} (page {vis.page_number or 'N/A'}):"})
            parts.append(
                {
                    "inline_data": {
                        "mime_type": _detect_mime_type(vis.image_bytes),
                        "data": base64.b64encode(vis.image_bytes).decode("ascii"),
                    }
                }
            )

        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
                "responseSchema": _VISION_RESPONSE_SCHEMA,
            },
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
                "Gemini Vision request failed (%s); continuing without remaining vision descriptions.",
                type(exc).__name__,
            )
            continue

        if response.status_code == 429:
            logger.warning(
                "Gemini Vision rate limit exceeded (HTTP 429); stopping vision batching."
            )
            break
        if response.status_code != 200:
            logger.warning(
                "Gemini Vision returned HTTP %s; skipping batch.",
                response.status_code,
            )
            continue

        try:
            data = response.json()
            raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
            cleaned = _FENCE_RE.sub("", str(raw_text).strip()).strip()
            parsed = json.loads(cleaned)
            entries = parsed.get("descriptions", []) if isinstance(parsed, dict) else []
        except (ValueError, KeyError, IndexError, TypeError):
            logger.warning("Failed to parse Gemini Vision JSON response; skipping batch.")
            continue

        for entry in entries:
            if not isinstance(entry, dict):
                continue
            idx = entry.get("index")
            if not isinstance(idx, int) or isinstance(idx, bool):
                continue
            if idx < 1 or idx > len(batch):
                continue
            raw_desc = entry.get("description")
            if not isinstance(raw_desc, str):
                continue
            desc = " ".join(raw_desc.split())
            if desc:
                descriptions[batch[idx - 1].content_hash] = desc

    return descriptions
