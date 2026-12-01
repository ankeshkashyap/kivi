"""Offline unit tests for structured JSON generation & citation verification (Day 9, Subgoal 2)."""

from __future__ import annotations

import json
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from config import settings
from generation.citations import (
    CITATION_RESPONSE_SCHEMA,
    CITATION_SYSTEM_INSTRUCTION,
    parse_and_verify_citations,
)
from generation.llm_client import generate_text


def _chunk(
    doc_id: uuid.UUID,
    chunk_id: uuid.UUID,
    content: str,
    page: int | None = 1,
) -> SimpleNamespace:
    return SimpleNamespace(
        document_id=doc_id,
        chunk_id=chunk_id,
        content=content,
        page_number=page,
    )


def test_generate_text_passes_response_mime_type_and_schema(
    monkeypatch: pytest.MonkeyPatch,
):
    """generate_text forwards responseMimeType and responseSchema into generationConfig."""
    monkeypatch.setattr(settings, "gemini_api_key", "secret-key")
    resp = MagicMock(status_code=200)
    resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": '{"answer":"ok"}'}]}}]
    }
    mock_post = MagicMock(return_value=resp)
    monkeypatch.setattr("generation.llm_client.httpx.post", mock_post)

    out = generate_text(
        "Question",
        system_instruction=CITATION_SYSTEM_INSTRUCTION,
        response_mime_type="application/json",
        response_schema=CITATION_RESPONSE_SCHEMA,
    )
    assert out == '{"answer":"ok"}'
    gen_cfg = mock_post.call_args[1]["json"]["generationConfig"]
    assert gen_cfg["responseMimeType"] == "application/json"
    assert gen_cfg["responseSchema"] == CITATION_RESPONSE_SCHEMA


def test_parse_and_verify_citations_hydrates_server_side_metadata():
    """Hydrates document_id, chunk_id, title, and page strictly from retrieved chunks."""
    d1, d2 = uuid.uuid4(), uuid.uuid4()
    c1, c2 = uuid.uuid4(), uuid.uuid4()
    chunks = [
        _chunk(d1, c1, "RRF combines dense and lexical ranks.", page=3),
        _chunk(d2, c2, "Cross-encoders score query-passage pairs.", page=None),
    ]
    titles = {d1: "hybrid.pdf", d2: "rerank.md"}

    raw = json.dumps(
        {
            "answer": "RRF combines ranks [1] and cross-encoders re-score [2].",
            "insufficient_evidence": False,
            "citations": [
                {
                    "evidence_index": 1,
                    "document_id": str(uuid.uuid4()),  # fake LLM value ignored
                    "page_number": 999,                # fake LLM value ignored
                    "quote": "RRF combines dense and lexical ranks.",
                },
                {
                    "evidence_index": 2,
                    "quote": "Cross-encoders score query-passage pairs.",
                },
            ],
        }
    )

    parsed = parse_and_verify_citations(raw, chunks, titles)
    assert parsed.answer == "RRF combines ranks [1] and cross-encoders re-score [2]."
    assert parsed.insufficient_evidence is False
    assert len(parsed.citations) == 2

    assert parsed.citations[0].evidence_index == 1
    assert parsed.citations[0].document_id == d1
    assert parsed.citations[0].chunk_id == c1
    assert parsed.citations[0].document_title == "hybrid.pdf"
    assert parsed.citations[0].page_number == 3

    assert parsed.citations[1].evidence_index == 2
    assert parsed.citations[1].document_id == d2
    assert parsed.citations[1].chunk_id == c2
    assert parsed.citations[1].document_title == "rerank.md"
    assert parsed.citations[1].page_number is None


def test_parse_and_verify_citations_strips_invalid_indices_and_dedups():
    """Drops out-of-range/non-int/bool indices, deduplicates, and clamps long quotes."""
    d1, c1 = uuid.uuid4(), uuid.uuid4()
    chunks = [_chunk(d1, c1, "Valid passage.", page=1)]
    titles = {d1: "doc.pdf"}

    long_quote = "word " * 150
    raw = json.dumps(
        {
            "answer": "Answer [1].",
            "insufficient_evidence": False,
            "citations": [
                {"evidence_index": 0, "quote": "zero"},
                {"evidence_index": -1, "quote": "negative"},
                {"evidence_index": 99, "quote": "out of range"},
                {"evidence_index": "1", "quote": "string index"},
                {"evidence_index": True, "quote": "boolean true"},
                {"evidence_index": 1, "quote": "   "},
                {"evidence_index": 1, "quote": "Valid passage."},
                {"evidence_index": 1, "quote": "valid   passage."},  # dup
                {"evidence_index": 1, "quote": long_quote},
            ],
        }
    )

    parsed = parse_and_verify_citations(raw, chunks, titles)
    assert len(parsed.citations) == 2
    assert parsed.citations[0].quote == "Valid passage."
    assert len(parsed.citations[1].quote) <= 500
    assert parsed.citations[1].quote.endswith("...")


def test_parse_and_verify_citations_fenced_insufficient_and_malformed_fallback():
    """Handles fenced JSON with insufficient_evidence=True and malformed JSON fallback."""
    d1, c1 = uuid.uuid4(), uuid.uuid4()
    chunks = [_chunk(d1, c1, "Unrelated text.", page=1)]
    titles = {d1: "doc.pdf"}

    fenced = '```json\n{"answer": "Not enough info.", "insufficient_evidence": true, "citations": []}\n```'
    parsed = parse_and_verify_citations(fenced, chunks, titles)
    assert parsed.answer == "Not enough info."
    assert parsed.insufficient_evidence is True
    assert parsed.citations == []

    malformed = '{"answer": "truncated json...'
    fallback = parse_and_verify_citations(malformed, chunks, titles)
    assert fallback.answer == malformed
    assert fallback.insufficient_evidence is False
    assert fallback.citations == []
