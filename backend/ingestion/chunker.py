"""Structure-aware recursive text chunker with strict page/slide provenance."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ingestion.parsers import ParsedUnit

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class ChunkData:
    """A single chunk ready for persistence or embedding."""

    chunk_index: int
    content: str
    page_number: int | None
    section_heading: str | None
    char_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


def _split_by_level(text: str, level: int) -> tuple[list[str], str]:
    """Split text according to boundary priority level, returning (parts, joiner)."""
    if level == 0:
        return [p.strip() for p in text.split("\n\n") if p.strip()], "\n\n"
    if level == 1:
        return [p.strip() for p in text.split("\n") if p.strip()], "\n"
    if level == 2:
        return [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if p.strip()], " "
    if level == 3:
        return [p for p in text.split(" ") if p], " "
    return [text], ""


def _hard_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split an unbroken string into <= chunk_size slices with overlap."""
    step = chunk_size - chunk_overlap
    chunks: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= length:
            break
        start += step
    return chunks


def _overlap_prefix(previous_chunk: str, chunk_overlap: int) -> str:
    """Extract up to chunk_overlap trailing characters from previous_chunk."""
    if chunk_overlap <= 0 or not previous_chunk:
        return ""
    tail = previous_chunk[-chunk_overlap:]
    # Snap forward to a word boundary if the cut landed mid-word, unless that drops everything.
    if len(previous_chunk) > chunk_overlap and not previous_chunk[-chunk_overlap - 1].isspace():
        space_idx = tail.find(" ")
        if 0 < space_idx < len(tail) - 1:
            tail = tail[space_idx + 1 :]
    return tail.strip()


def _recursive_split(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    level: int = 0,
) -> list[str]:
    """Recursively split text along natural boundaries while preserving overlap."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    if level > 3:
        return _hard_split(cleaned, chunk_size, chunk_overlap)

    parts, joiner = _split_by_level(cleaned, level)
    if len(parts) <= 1:
        return _recursive_split(cleaned, chunk_size, chunk_overlap, level + 1)

    chunks: list[str] = []
    current = ""

    def _flush() -> None:
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        current = ""

    for part in parts:
        if len(part) > chunk_size:
            _flush()
            sub_chunks = _recursive_split(part, chunk_size, chunk_overlap, level + 1)
            chunks.extend(sub_chunks)
            continue

        candidate = f"{current}{joiner}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        _flush()
        overlap = _overlap_prefix(chunks[-1], chunk_overlap) if chunks else ""
        if overlap:
            with_overlap = f"{overlap}{joiner}{part}"
            current = with_overlap if len(with_overlap) <= chunk_size else part
        else:
            current = part

    _flush()
    return chunks


def chunk_parsed_units(
    units: list[ParsedUnit],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[ChunkData]:
    """Split ParsedUnit objects into overlapping ChunkData items without cross-page bleed.

    Args:
        units: Ordered list of ParsedUnit objects from ``parse_document``.
        chunk_size: Maximum character length of each emitted chunk (> 0).
        chunk_overlap: Target character overlap between consecutive chunks from the
            same ParsedUnit (>= 0 and < chunk_size).

    Raises:
        ValueError: If chunk_size <= 0, chunk_overlap < 0, or chunk_overlap >= chunk_size.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly less than chunk_size.")

    emitted: list[ChunkData] = []
    chunk_index = 0

    for unit in units:
        if not unit.text or not unit.text.strip():
            continue

        unit_chunks = _recursive_split(unit.text, chunk_size, chunk_overlap, level=0)
        base_metadata = dict(unit.metadata) if unit.metadata else {}

        for content in unit_chunks:
            stripped = content.strip()
            if not stripped:
                continue
            emitted.append(
                ChunkData(
                    chunk_index=chunk_index,
                    content=stripped,
                    page_number=unit.page_number,
                    section_heading=unit.section_heading,
                    char_count=len(stripped),
                    metadata=dict(base_metadata),
                )
            )
            chunk_index += 1

    return emitted
