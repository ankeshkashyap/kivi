"""Format-specific local document parsers with page/slide/heading provenance."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import pymupdf
from docx import Document as DocxDocument
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph as DocxParagraph
from pptx import Presentation

_MIN_PDF_PAGE_CHARS = 30
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


class DocumentParseError(Exception):
    """Raised when a document cannot be opened, decoded, or parsed."""


@dataclass
class ParsedUnit:
    """A logical extracted unit of text with provenance metadata."""

    text: str
    page_number: int | None = None
    section_heading: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _normalize_text(text: str) -> str:
    """Normalize CRLF/CR line endings to LF."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _read_text_with_fallback(path: Path) -> str:
    """Read a text file, falling back gracefully on non-UTF-8 encodings."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DocumentParseError(f"Could not read file: {path.name}") from exc

    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return _normalize_text(raw.decode(encoding))
        except UnicodeDecodeError:
            continue

    return _normalize_text(raw.decode("latin-1", errors="replace"))


def _parse_pdf(path: Path) -> list[ParsedUnit]:
    """Extract text page-by-page from a PDF using PyMuPDF (1-based pages)."""
    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise DocumentParseError(f"Failed to open PDF '{path.name}': {exc}") from exc

    try:
        if doc.needs_pass:
            raise DocumentParseError(
                f"PDF '{path.name}' is encrypted or password-protected."
            )

        units: list[ParsedUnit] = []
        for page_idx, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            cleaned = _normalize_text(raw_text).strip()
            if len(cleaned) < _MIN_PDF_PAGE_CHARS:
                units.append(
                    ParsedUnit(
                        text="",
                        page_number=page_idx,
                        section_heading=None,
                        metadata={"source_type": "pdf", "needs_ocr": True},
                    )
                )
            else:
                units.append(
                    ParsedUnit(
                        text=cleaned,
                        page_number=page_idx,
                        section_heading=None,
                        metadata={"source_type": "pdf", "needs_ocr": False},
                    )
                )
        return units
    except DocumentParseError:
        raise
    except Exception as exc:
        raise DocumentParseError(f"Failed to parse PDF '{path.name}': {exc}") from exc
    finally:
        doc.close()


def _format_table_rows(rows: list[list[str]]) -> list[str]:
    """Format non-empty table rows into pipe-delimited lines."""
    lines: list[str] = []
    for row in rows:
        cells = [cell.strip() for cell in row if cell and cell.strip()]
        if cells:
            lines.append(" | ".join(cells))
    return lines


def _parse_docx(path: Path) -> list[ParsedUnit]:
    """Extract headings, paragraphs, and tables in document order from DOCX."""
    try:
        doc = DocxDocument(str(path))
    except Exception as exc:
        raise DocumentParseError(f"Failed to open DOCX '{path.name}': {exc}") from exc

    units: list[ParsedUnit] = []
    current_heading: str | None = None
    buffer: list[str] = []

    def _flush() -> None:
        nonlocal buffer
        joined = "\n\n".join(buffer).strip()
        if joined:
            units.append(
                ParsedUnit(
                    text=joined,
                    page_number=None,
                    section_heading=current_heading,
                    metadata={"source_type": "docx"},
                )
            )
        buffer = []

    try:
        for child in doc.element.body.iterchildren():
            tag = child.tag
            if tag.endswith("}p"):
                para = DocxParagraph(child, doc)
                text = _normalize_text(para.text).strip()
                if not text:
                    continue
                style_name = (para.style.name or "") if para.style else ""
                if style_name.startswith("Heading"):
                    _flush()
                    current_heading = text
                    buffer.append(text)
                else:
                    buffer.append(text)
            elif tag.endswith("}tbl"):
                table = DocxTable(child, doc)
                table_rows = [
                    [cell.text for cell in row.cells] for row in table.rows
                ]
                lines = _format_table_rows(table_rows)
                if lines:
                    buffer.append("\n".join(lines))

        _flush()
    except Exception as exc:
        raise DocumentParseError(f"Failed to parse DOCX '{path.name}': {exc}") from exc

    return units


def _parse_pptx(path: Path) -> list[ParsedUnit]:
    """Extract slide title, body text frames, and tables with 1-based slide numbers."""
    try:
        prs = Presentation(str(path))
    except Exception as exc:
        raise DocumentParseError(f"Failed to open PPTX '{path.name}': {exc}") from exc

    units: list[ParsedUnit] = []
    try:
        for slide_idx, slide in enumerate(prs.slides, start=1):
            title_shape = slide.shapes.title
            slide_title: str | None = None
            if title_shape is not None and title_shape.has_text_frame:
                raw_title = _normalize_text(title_shape.text).strip()
                slide_title = raw_title or None

            parts: list[str] = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    frame_lines = [
                        _normalize_text(p.text).strip()
                        for p in shape.text_frame.paragraphs
                        if p.text and p.text.strip()
                    ]
                    if frame_lines:
                        parts.append("\n".join(frame_lines))
                if shape.has_table:
                    table_rows = [
                        [cell.text for cell in row.cells]
                        for row in shape.table.rows
                    ]
                    table_lines = _format_table_rows(table_rows)
                    if table_lines:
                        parts.append("\n".join(table_lines))

            slide_text = "\n\n".join(parts).strip()
            if slide_text:
                units.append(
                    ParsedUnit(
                        text=slide_text,
                        page_number=slide_idx,
                        section_heading=slide_title,
                        metadata={"source_type": "pptx"},
                    )
                )
    except Exception as exc:
        raise DocumentParseError(f"Failed to parse PPTX '{path.name}': {exc}") from exc

    return units


def _parse_txt(path: Path) -> list[ParsedUnit]:
    """Extract normalized plain text from a .txt file."""
    text = _read_text_with_fallback(path).strip()
    if not text:
        return []
    return [
        ParsedUnit(
            text=text,
            page_number=None,
            section_heading=None,
            metadata={"source_type": "txt"},
        )
    ]


def _parse_md(path: Path) -> list[ParsedUnit]:
    """Extract Markdown sections while tracking # heading hierarchy."""
    text = _read_text_with_fallback(path)
    if not text.strip():
        return []

    units: list[ParsedUnit] = []
    heading_stack: dict[int, str] = {}
    current_heading: str | None = None
    buffer: list[str] = []
    in_code_block = False

    def _flush() -> None:
        nonlocal buffer
        joined = "\n".join(buffer).strip()
        if joined:
            units.append(
                ParsedUnit(
                    text=joined,
                    page_number=None,
                    section_heading=current_heading,
                    metadata={"source_type": "md"},
                )
            )
        buffer = []

    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            buffer.append(line)
            continue

        if not in_code_block:
            match = _MD_HEADING_RE.match(stripped)
            if match:
                _flush()
                level = len(match.group(1))
                title = match.group(2).strip()
                heading_stack[level] = title
                for deeper in [lvl for lvl in heading_stack if lvl > level]:
                    del heading_stack[deeper]
                current_heading = " > ".join(
                    heading_stack[lvl] for lvl in sorted(heading_stack)
                )
                buffer.append(line)
                continue

        buffer.append(line)

    _flush()
    return units


def _parse_csv(_path: Path) -> list[ParsedUnit]:
    """Skip CSV text extraction (deferred to Day 11 analytical engine)."""
    return []


_PARSERS: dict[str, Callable[[Path], list[ParsedUnit]]] = {
    "pdf": _parse_pdf,
    "docx": _parse_docx,
    "pptx": _parse_pptx,
    "txt": _parse_txt,
    "md": _parse_md,
    "csv": _parse_csv,
}


def parse_document(file_path: str | Path, file_type: str) -> list[ParsedUnit]:
    """Parse a local document into a list of ParsedUnit objects.

    Args:
        file_path: Path to the local document on disk.
        file_type: Extension or format name (e.g. ``'pdf'`` or ``'.pdf'``).

    Raises:
        DocumentParseError: If the file is missing, unsupported, encrypted, or corrupted.
    """
    normalized_type = file_type.strip().lstrip(".").lower()
    parser = _PARSERS.get(normalized_type)
    if parser is None:
        raise DocumentParseError(f"Unsupported file type: {file_type!r}")

    path = Path(file_path)
    if not path.is_file():
        raise DocumentParseError(f"File not found: {path}")

    return parser(path)
