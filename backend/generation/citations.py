"""Structured citation schema, system instruction, and server-side verification."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from generation.context import RAG_SYSTEM_INSTRUCTION

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_CODE_SPAN_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")
_PAREN_RE = re.compile(r"\(([^()\n]+)\)")


def _resolve_parenthetical_indices(
    title: str,
    pages_raw: str | None,
    verified_citations: Sequence[VerifiedCitation],
    retrieved_chunks: Sequence[Any],
    document_titles: Mapping[uuid.UUID | str, str],
) -> list[int]:
    """Map a parenthetical (filename, page) reference to 1-based evidence indices."""
    norm_title = title.strip().lower()
    pages: list[int] = []
    if pages_raw:
        pages = [int(n) for n in re.findall(r"\d+", pages_raw)]

    indices: list[int] = []
    seen_idx: set[int] = set()

    def _add(idx: int) -> None:
        if idx not in seen_idx:
            seen_idx.add(idx)
            indices.append(idx)

    if pages:
        for page_num in pages:
            matched = next(
                (
                    c.evidence_index
                    for c in verified_citations
                    if c.document_title.strip().lower() == norm_title
                    and c.page_number == page_num
                ),
                None,
            )
            if matched is None:
                for idx, chunk in enumerate(retrieved_chunks, start=1):
                    doc_id = getattr(chunk, "document_id", None)
                    c_title = (
                        document_titles.get(doc_id)
                        or document_titles.get(str(doc_id))
                        or ""
                    )
                    if (
                        str(c_title).strip().lower() == norm_title
                        and getattr(chunk, "page_number", None) == page_num
                    ):
                        matched = idx
                        break
            if matched is not None:
                _add(matched)
        return indices

    for c in verified_citations:
        if c.document_title.strip().lower() == norm_title:
            _add(c.evidence_index)
            break
    if not indices:
        for idx, chunk in enumerate(retrieved_chunks, start=1):
            doc_id = getattr(chunk, "document_id", None)
            c_title = (
                document_titles.get(doc_id)
                or document_titles.get(str(doc_id))
                or ""
            )
            if str(c_title).strip().lower() == norm_title:
                _add(idx)
                break
    return indices


def normalize_parenthetical_citations(
    answer: str,
    retrieved_chunks: Sequence[Any],
    document_titles: Mapping[uuid.UUID | str, str],
    verified_citations: Sequence[VerifiedCitation],
) -> str:
    """Replace or strip parenthetical (filename, page) citations outside code blocks."""
    titles = sorted(
        {
            *(str(t).strip() for t in document_titles.values() if str(t).strip()),
            *(c.document_title.strip() for c in verified_citations if c.document_title.strip()),
        },
        key=len,
        reverse=True,
    )
    if not titles or "(" not in answer:
        return answer

    escaped = "|".join(re.escape(t) for t in titles)
    inner_re = re.compile(
        rf"^\s*(?:sources?\s*:\s*)?[\"'“]?({escaped})[\"'”]?"
        rf"(?:\s*,\s*(?:pages?|pp?\.?)\s*([0-9][0-9,\s–-]*))?\s*$",
        re.IGNORECASE,
    )

    def _clean_segment(seg: str) -> str:
        def _replace(match: re.Match[str]) -> str:
            inner_match = inner_re.match(match.group(1))
            if not inner_match:
                return match.group(0)

            matched_title = inner_match.group(1)
            pages_raw = inner_match.group(2)
            indices = _resolve_parenthetical_indices(
                matched_title,
                pages_raw,
                verified_citations,
                retrieved_chunks,
                document_titles,
            )
            if not indices:
                return ""

            before = seg[: match.start()]
            after = seg[match.end() :]
            adjacent_before = re.search(r"\[(\d+)\]\s*$", before)
            adjacent_after = re.match(r"^\s*\[(\d+)\]", after)
            adjacent_nums = {
                int(m.group(1))
                for m in (adjacent_before, adjacent_after)
                if m is not None
            }
            remaining = [idx for idx in indices if idx not in adjacent_nums]
            if not remaining:
                return ""
            return " ".join(f"[{idx}]" for idx in remaining)

        cleaned = _PAREN_RE.sub(_replace, seg)
        # Collapse duplicate adjacent identical markers like "[1] [1]"
        cleaned = re.sub(r"(\[\d+\])(?:\s*\1)+", r"\1", cleaned)
        # Clean stray spaces before punctuation and collapse horizontal runs
        cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        return cleaned

    parts = _CODE_SPAN_RE.split(answer)
    out = [
        part if i % 2 == 1 else _clean_segment(part)
        for i, part in enumerate(parts)
    ]
    return "".join(out).strip()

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
    "- In `answer`, cite supporting passages inline using ONLY numeric bracket markers "
    'like [1], [2] matching each `<evidence index="N">` block. Never include '
    'parenthetical source filenames or page numbers (e.g., ("doc.pdf", page 5) or '
    '(Source: "doc.pdf", page 5)) in `answer`.\n'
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

    normalized_answer = normalize_parenthetical_citations(
        answer=answer_text,
        retrieved_chunks=retrieved_chunks,
        document_titles=document_titles,
        verified_citations=verified,
    )

    return StructuredAnswer(
        answer=normalized_answer,
        insufficient_evidence=insufficient,
        citations=verified,
    )
