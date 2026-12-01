"""Structured citation schema, system instruction, and server-side verification."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from generation.context import RAG_SYSTEM_INSTRUCTION

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

CITATION_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "answer": {"type": "STRING"},
        "insufficient_evidence": {"type": "BOOLEAN"},
        "citations": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "evidence_index": {"type": "INTEGER"},
                    "quote": {"type": "STRING"},
                },
                "required": ["evidence_index", "quote"],
            },
        },
    },
    "required": ["answer", "insufficient_evidence", "citations"],
}

CITATION_SYSTEM_INSTRUCTION = (
    f"{RAG_SYSTEM_INSTRUCTION}\n\n"
    "Output format (strict JSON):\n"
    "- Return a JSON object with keys: `answer`, `insufficient_evidence`, `citations`.\n"
    "- In `answer`, cite supporting passages inline using [1], [2], etc. matching "
    'each `<evidence index="N">` block.\n'
    "- In `citations`, include one entry per cited passage with `evidence_index` "
    "(integer N) and `quote` (a concise verbatim excerpt from that block).\n"
    "- If `<evidence>` is empty or insufficient, set `insufficient_evidence` to "
    "`true`, `citations` to `[]`, and explain clearly in `answer`."
)


@dataclass(frozen=True)
class VerifiedCitation:
    """Server-verified citation hydrated from retrieved workspace chunks."""

    evidence_index: int
    document_id: uuid.UUID
    chunk_id: uuid.UUID
    document_title: str
    page_number: int | None
    quote: str


@dataclass(frozen=True)
class StructuredAnswer:
    """Parsed answer and verified citations from structured Gemini output."""

    answer: str
    insufficient_evidence: bool
    citations: list[VerifiedCitation]


def parse_and_verify_citations(
    raw_text: str,
    retrieved_chunks: Sequence[Any],
    document_titles: Mapping[uuid.UUID | str, str],
    max_quote_chars: int = 500,
) -> StructuredAnswer:
    """Parse structured JSON answer and hydrate citations strictly from retrieved chunks.

    Never trusts LLM-supplied document/chunk IDs or page numbers. Falls back
    gracefully to plain text with ``citations=[]`` if JSON is malformed.
    """
    cleaned = _FENCE_RE.sub("", raw_text.strip()).strip()
    try:
        data = json.loads(cleaned)
    except (ValueError, TypeError):
        return StructuredAnswer(
            answer=raw_text.strip(),
            insufficient_evidence=False,
            citations=[],
        )

    if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
        return StructuredAnswer(
            answer=raw_text.strip(),
            insufficient_evidence=False,
            citations=[],
        )

    answer_text = data["answer"].strip()
    if not answer_text:
        return StructuredAnswer(
            answer=raw_text.strip(),
            insufficient_evidence=False,
            citations=[],
        )

    insufficient = bool(data.get("insufficient_evidence", False))
    raw_citations = data.get("citations")
    if not isinstance(raw_citations, list):
        raw_citations = []

    verified: list[VerifiedCitation] = []
    seen: set[tuple[uuid.UUID, str]] = set()

    for item in raw_citations:
        if not isinstance(item, dict):
            continue
        idx = item.get("evidence_index")
        if not isinstance(idx, int) or isinstance(idx, bool):
            continue
        if idx < 1 or idx > len(retrieved_chunks):
            continue

        raw_quote = item.get("quote")
        if not isinstance(raw_quote, str):
            continue
        quote = " ".join(raw_quote.split())
        if not quote:
            continue
        if len(quote) > max_quote_chars:
            quote = quote[: max_quote_chars - 3].rstrip() + "..."

        chunk = retrieved_chunks[idx - 1]
        doc_id = chunk.document_id
        chunk_id = chunk.chunk_id
        dedup_key = (chunk_id, quote.lower())
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        title = (
            document_titles.get(doc_id)
            or document_titles.get(str(doc_id))
            or "Untitled Document"
        )
        verified.append(
            VerifiedCitation(
                evidence_index=idx,
                document_id=doc_id,
                chunk_id=chunk_id,
                document_title=str(title),
                page_number=getattr(chunk, "page_number", None),
                quote=quote,
            )
        )

    return StructuredAnswer(
        answer=answer_text,
        insufficient_evidence=insufficient,
        citations=verified,
    )
