"""Follow-up query rewriting using sliding-window conversation history."""

from __future__ import annotations

import logging
from typing import Sequence

from config import settings
from generation.llm_client import LLMError, generate_text
from models import Message

logger = logging.getLogger(__name__)

_REWRITE_SYSTEM_INSTRUCTION = (
    "You rewrite follow-up questions into standalone search queries.\n"
    "Given the conversation history and the latest user question, resolve any "
    "pronouns or implicit references into a concise, self-contained search query.\n"
    "Return ONLY the rewritten search query text with no quotes or explanation."
)


def rewrite_follow_up_query(
    question: str,
    history: Sequence[Message],
) -> tuple[str, bool]:
    """Resolve follow-up references into a standalone search query.

    Skips the LLM call on the first turn (empty ``history``) and falls back
    gracefully to ``(normalized_question, False)`` on any ``LLMError``.
    """
    normalized = " ".join(question.split())
    if not normalized:
        return ("", False)

    limit = settings.conversation_history_limit
    if not history or limit <= 0:
        return (normalized, False)

    recent = list(history)[-limit:]
    history_lines = [
        f"{msg.role.capitalize()}: {' '.join(msg.content.split())}"
        for msg in recent
        if msg.content and msg.content.strip()
    ]
    if not history_lines:
        return (normalized, False)

    prompt = (
        "Conversation history:\n"
        + "\n".join(history_lines)
        + f"\n\nLatest question: {normalized}\nStandalone search query:"
    )

    try:
        rewritten = generate_text(
            prompt,
            system_instruction=_REWRITE_SYSTEM_INSTRUCTION,
            model=settings.gemini_expansion_model,
            temperature=0.0,
            max_output_tokens=128,
        )
    except LLMError as exc:
        logger.warning(
            "Follow-up query rewrite failed (%s); using original question.",
            type(exc).__name__,
        )
        return (normalized, False)

    cleaned = " ".join(rewritten.split()).strip("\"'")
    if not cleaned:
        return (normalized, False)
    return (cleaned, True)
