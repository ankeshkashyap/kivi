"""Unit tests for the structure-aware recursive chunker (Day 4, Subgoal 3)."""

from __future__ import annotations

import pytest

from ingestion.chunker import ChunkData, chunk_parsed_units
from ingestion.parsers import ParsedUnit


def test_chunk_preserves_paragraph_and_sentence_boundaries():
    """Paragraphs and sentences are kept intact when splitting along natural boundaries."""
    text = (
        "First paragraph has two sentences. Here is the second sentence.\n\n"
        "Second paragraph is also concise. It ends cleanly here."
    )
    unit = ParsedUnit(
        text=text,
        page_number=1,
        section_heading="Intro",
        metadata={"source_type": "pdf", "needs_ocr": False},
    )

    chunks = chunk_parsed_units([unit], chunk_size=75, chunk_overlap=15)
    assert len(chunks) >= 2
    assert all(isinstance(c, ChunkData) for c in chunks)
    assert all(len(c.content) <= 75 for c in chunks)
    assert all(c.char_count == len(c.content) for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.page_number == 1 for c in chunks)
    assert all(c.section_heading == "Intro" for c in chunks)
    assert all(c.metadata == {"source_type": "pdf", "needs_ocr": False} for c in chunks)


def test_chunk_overlap_continuity():
    """Consecutive chunks from the same ParsedUnit share overlapping tail/head text."""
    sentences = " ".join(f"Sentence number {i} adds context." for i in range(1, 10))
    unit = ParsedUnit(text=sentences, page_number=None, section_heading=None)

    chunks = chunk_parsed_units([unit], chunk_size=120, chunk_overlap=30)
    assert len(chunks) >= 3

    # At least one shared word/phrase from the tail of chunk[i] appears at start of chunk[i+1]
    for prev, curr in zip(chunks, chunks[1:]):
        tail_words = prev.content[-30:].strip().split()
        assert any(word in curr.content[:45] for word in tail_words)


def test_chunk_strict_multipage_provenance_isolation():
    """Text from different pages is never merged or overlapped across page boundaries."""
    page1 = ParsedUnit(
        text="Alpha page one content.",
        page_number=1,
        section_heading="Page 1",
        metadata={"source_type": "pdf", "needs_ocr": False},
    )
    page2 = ParsedUnit(
        text="Omega page two content.",
        page_number=2,
        section_heading="Page 2",
        metadata={"source_type": "pdf", "needs_ocr": False},
    )

    # Even with a huge chunk_size, page 1 and page 2 must stay separate chunks
    chunks = chunk_parsed_units([page1, page2], chunk_size=1000, chunk_overlap=150)
    assert len(chunks) == 2
    assert chunks[0].chunk_index == 0
    assert chunks[0].page_number == 1
    assert chunks[0].content == "Alpha page one content."

    assert chunks[1].chunk_index == 1
    assert chunks[1].page_number == 2
    assert chunks[1].content == "Omega page two content."


def test_chunk_oversized_unbroken_string_hard_split():
    """Oversized single-token strings hard-split cleanly without infinite loops."""
    long_token = "A" * 250
    unit = ParsedUnit(text=long_token, page_number=1)

    chunks = chunk_parsed_units([unit], chunk_size=80, chunk_overlap=20)
    assert len(chunks) == 4
    assert all(len(c.content) <= 80 for c in chunks)
    assert [c.chunk_index for c in chunks] == [0, 1, 2, 3]
    # Verify overlap on hard-split slices
    assert chunks[0].content[-20:] == chunks[1].content[:20]


def test_chunk_skips_empty_and_ocr_only_units():
    """Empty input and empty/OCR-only ParsedUnits produce no empty chunks."""
    assert chunk_parsed_units([]) == []

    units = [
        ParsedUnit(text="", page_number=1, metadata={"source_type": "pdf", "needs_ocr": True}),
        ParsedUnit(text="   \n\t  ", page_number=2),
        ParsedUnit(text="Valid digital text.", page_number=3, metadata={"source_type": "pdf", "needs_ocr": False}),
    ]
    chunks = chunk_parsed_units(units, chunk_size=500, chunk_overlap=50)
    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].page_number == 3
    assert chunks[0].content == "Valid digital text."


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (-10, 0),
        (100, -1),
        (100, 100),
        (100, 150),
    ],
)
def test_chunk_invalid_parameters_raise_value_error(chunk_size: int, chunk_overlap: int):
    """Invalid chunk_size or chunk_overlap parameters raise ValueError."""
    unit = ParsedUnit(text="Sample text.")
    with pytest.raises(ValueError):
        chunk_parsed_units([unit], chunk_size=chunk_size, chunk_overlap=chunk_overlap)
