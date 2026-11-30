"""Unit tests for local CPU-only document parsers (Day 4, Subgoal 2)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from docx import Document as DocxDocument
from pptx import Presentation
from pptx.util import Inches

from ingestion.parsers import DocumentParseError, ParsedUnit, parse_document


# ---------------------------------------------------------------------------
# PDF tests
# ---------------------------------------------------------------------------


def test_parse_multipage_pdf(tmp_path: Path):
    """Multi-page PDF extracts text with 1-based page numbers and needs_ocr=False."""
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "Page one contains enough digital text for extraction.")
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Page two also has plenty of readable digital text.")
    doc.save(str(pdf_path))
    doc.close()

    units = parse_document(pdf_path, "pdf")
    assert len(units) == 2
    assert isinstance(units[0], ParsedUnit)
    assert units[0].page_number == 1
    assert "Page one contains" in units[0].text
    assert units[0].metadata == {"source_type": "pdf", "needs_ocr": False}

    assert units[1].page_number == 2
    assert "Page two also has" in units[1].text
    assert units[1].metadata == {"source_type": "pdf", "needs_ocr": False}


def test_parse_pdf_blank_page_flagged_for_ocr(tmp_path: Path):
    """Low-text or blank PDF pages (< 30 stripped chars) emit needs_ocr=True."""
    pdf_path = tmp_path / "blank_and_text.pdf"
    doc = pymupdf.open()
    doc.new_page()  # blank page 1
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Short")  # < 30 chars
    page3 = doc.new_page()
    page3.insert_text((72, 72), "Page three has sufficient digital text content.")
    doc.save(str(pdf_path))
    doc.close()

    units = parse_document(pdf_path, ".pdf")
    assert len(units) == 3

    assert units[0].page_number == 1
    assert units[0].text == ""
    assert units[0].metadata == {"source_type": "pdf", "needs_ocr": True}

    assert units[1].page_number == 2
    assert units[1].text == ""
    assert units[1].metadata == {"source_type": "pdf", "needs_ocr": True}

    assert units[2].page_number == 3
    assert "Page three has sufficient" in units[2].text
    assert units[2].metadata == {"source_type": "pdf", "needs_ocr": False}


def test_parse_pdf_encrypted_raises(tmp_path: Path):
    """Encrypted/password-protected PDF raises DocumentParseError."""
    pdf_path = tmp_path / "encrypted.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Secret content that requires a password.")
    doc.save(
        str(pdf_path),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="secret123",
        owner_pw="owner123",
    )
    doc.close()

    with pytest.raises(DocumentParseError, match="encrypted|password"):
        parse_document(pdf_path, "pdf")


def test_parse_pdf_corrupted_raises(tmp_path: Path):
    """Corrupted PDF bytes raise DocumentParseError cleanly."""
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4\nnot-actually-a-valid-pdf-body")

    with pytest.raises(DocumentParseError):
        parse_document(bad_pdf, "pdf")


# ---------------------------------------------------------------------------
# DOCX tests
# ---------------------------------------------------------------------------


def test_parse_docx_headings_paragraphs_and_tables_in_order(tmp_path: Path):
    """DOCX extracts headings, paragraphs, and tables in order with section_heading."""
    docx_path = tmp_path / "sample.docx"
    doc = DocxDocument()
    doc.add_heading("Overview", level=1)
    doc.add_paragraph("First paragraph under overview.")

    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Metric"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "Recall@5"
    table.cell(1, 1).text = "0.92"

    doc.add_heading("Architecture", level=2)
    doc.add_paragraph("PostgreSQL with pgvector.")
    doc.save(str(docx_path))

    units = parse_document(docx_path, "docx")
    assert len(units) == 2

    assert units[0].section_heading == "Overview"
    assert units[0].page_number is None
    assert "First paragraph under overview." in units[0].text
    assert "Metric | Value" in units[0].text
    assert "Recall@5 | 0.92" in units[0].text
    assert units[0].metadata == {"source_type": "docx"}

    assert units[1].section_heading == "Architecture"
    assert "PostgreSQL with pgvector." in units[1].text


# ---------------------------------------------------------------------------
# PPTX tests
# ---------------------------------------------------------------------------


def test_parse_pptx_slides_tables_and_blank_slide(tmp_path: Path):
    """PPTX extracts slide title, body, and tables with 1-based slide numbers."""
    pptx_path = tmp_path / "deck.pptx"
    prs = Presentation()

    # Slide 1: Title + body
    slide1 = prs.slides.add_slide(prs.slide_layouts[1])
    slide1.shapes.title.text = "Kivi Architecture"
    slide1.placeholders[1].text = "Local-first RAG pipeline."

    # Slide 2: Completely blank slide (should be skipped without crashing)
    prs.slides.add_slide(prs.slide_layouts[6])

    # Slide 3: Title + table
    slide3 = prs.slides.add_slide(prs.slide_layouts[5])
    slide3.shapes.title.text = "Benchmarks"
    tbl_shape = slide3.shapes.add_table(2, 2, Inches(1), Inches(2), Inches(4), Inches(1.5))
    tbl_shape.table.cell(0, 0).text = "Stage"
    tbl_shape.table.cell(0, 1).text = "Latency"
    tbl_shape.table.cell(1, 0).text = "Parse"
    tbl_shape.table.cell(1, 1).text = "12ms"

    prs.save(str(pptx_path))

    units = parse_document(pptx_path, "pptx")
    assert len(units) == 2

    assert units[0].page_number == 1
    assert units[0].section_heading == "Kivi Architecture"
    assert "Local-first RAG pipeline." in units[0].text
    assert units[0].metadata == {"source_type": "pptx"}

    assert units[1].page_number == 3
    assert units[1].section_heading == "Benchmarks"
    assert "Stage | Latency" in units[1].text
    assert "Parse | 12ms" in units[1].text


# ---------------------------------------------------------------------------
# TXT & Markdown tests
# ---------------------------------------------------------------------------


def test_parse_txt_normalizes_line_endings_and_handles_latin1(tmp_path: Path):
    """TXT normalizes CRLF to LF and falls back gracefully on non-UTF-8 bytes."""
    txt_crlf = tmp_path / "crlf.txt"
    txt_crlf.write_bytes(b"Line one\r\nLine two\r\n")

    units = parse_document(txt_crlf, "txt")
    assert len(units) == 1
    assert units[0].text == "Line one\nLine two"
    assert units[0].page_number is None
    assert units[0].section_heading is None
    assert units[0].metadata == {"source_type": "txt"}

    # Latin-1 encoded file (0xe9 = 'é' in latin-1, invalid standalone UTF-8)
    txt_latin1 = tmp_path / "latin1.txt"
    txt_latin1.write_bytes(b"Caf\xe9 notes")
    latin_units = parse_document(txt_latin1, "txt")
    assert len(latin_units) == 1
    assert "Caf" in latin_units[0].text


def test_parse_markdown_tracks_heading_hierarchy(tmp_path: Path):
    """Markdown parser tracks # heading hierarchy and ignores # in code blocks."""
    md_path = tmp_path / "guide.md"
    md_path.write_text(
        "# Kivi Guide\r\n"
        "Intro text.\r\n\r\n"
        "## Setup\r\n"
        "```bash\r\n"
        "# not a heading\r\n"
        "docker compose up -d\r\n"
        "```\r\n\r\n"
        "## Usage\r\n"
        "Run queries.\r\n",
        encoding="utf-8",
    )

    units = parse_document(md_path, "md")
    assert len(units) == 3

    assert units[0].section_heading == "Kivi Guide"
    assert "Intro text." in units[0].text
    assert units[0].metadata == {"source_type": "md"}

    assert units[1].section_heading == "Kivi Guide > Setup"
    assert "# not a heading" in units[1].text

    assert units[2].section_heading == "Kivi Guide > Usage"
    assert "Run queries." in units[2].text


# ---------------------------------------------------------------------------
# CSV & error-handling tests
# ---------------------------------------------------------------------------


def test_parse_csv_returns_empty_list(tmp_path: Path):
    """CSV files return [] without raising (deferred to Day 11 analytical engine)."""
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("col_a,col_b\n1,2\n", encoding="utf-8")

    units = parse_document(csv_path, "csv")
    assert units == []


def test_parse_missing_file_and_unsupported_type_raise(tmp_path: Path):
    """Missing file path and unsupported file_type both raise DocumentParseError."""
    with pytest.raises(DocumentParseError, match="File not found"):
        parse_document(tmp_path / "does_not_exist.txt", "txt")

    sample = tmp_path / "file.bin"
    sample.write_bytes(b"1234")
    with pytest.raises(DocumentParseError, match="Unsupported file type"):
        parse_document(sample, "exe")
