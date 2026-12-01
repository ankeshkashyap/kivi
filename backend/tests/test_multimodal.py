"""Offline tests for scanned-page OCR, image extraction, and chunking integration (Day 10, Subgoal 2)."""

from __future__ import annotations

import io
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
import pytesseract
from PIL import Image
from sqlalchemy import select

from conftest import TestingSessionLocal
from ingestion.multimodal import extract_pdf_multimodal
from ingestion.parsers import parse_document
from models import Document, DocumentChunk, DocumentVisual, IngestionJob, User, Workspace
from tasks import process_document_task, set_session_local


def _png_bytes(color: tuple[int, int, int] = (200, 40, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (24, 24), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_scanned_page_triggers_ocr_while_digital_page_skips(tmp_path: Path):
    """Digital pages skip OCR; low-text pages run OCR with page_number provenance."""
    pdf_path = tmp_path / "mixed.pdf"
    doc = pymupdf.open()

    # Page 1: rich digital text (>= 30 chars)
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "Digital page with plenty of extractable text for Kivi RAG.",
    )

    # Page 2: blank/scanned page (< 30 chars)
    doc.new_page()
    doc.save(str(pdf_path))
    doc.close()

    units = parse_document(pdf_path, "pdf")
    assert units[0].metadata["needs_ocr"] is False
    assert units[1].metadata["needs_ocr"] is True

    with patch(
        "ingestion.multimodal.pytesseract.image_to_string",
        return_value="Scanned OCR text from page two.",
    ) as mock_ocr:
        enriched, visuals = extract_pdf_multimodal(pdf_path, units)

    # OCR called once (only for page 2, not digital page 1)
    mock_ocr.assert_called_once()
    assert len(enriched) == 2
    assert enriched[0].page_number == 1
    assert enriched[1].page_number == 2
    assert enriched[1].text == "Scanned OCR text from page two."
    assert enriched[1].metadata["ocr_extracted"] is True
    assert len(visuals) == 1
    assert visuals[0].element_type == "page_scan"
    assert visuals[0].page_number == 2
    assert visuals[0].extracted_text == "Scanned OCR text from page two."


def test_missing_tesseract_binary_falls_back_gracefully(tmp_path: Path):
    """Missing Tesseract binary logs warning and never crashes ingestion."""
    pdf_path = tmp_path / "scan.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(str(pdf_path))
    doc.close()

    units = parse_document(pdf_path, "pdf")
    with patch(
        "ingestion.multimodal.pytesseract.image_to_string",
        side_effect=pytesseract.TesseractNotFoundError(),
    ):
        enriched, visuals = extract_pdf_multimodal(pdf_path, units)

    assert len(enriched) == 1
    assert enriched[0].text == ""
    assert len(visuals) == 1
    assert visuals[0].element_type == "page_scan"
    assert visuals[0].extracted_text is None


def test_embedded_image_extraction_and_sha256_dedup(tmp_path: Path):
    """Extracts embedded images with page_number and deduplicates identical sha256 hashes."""
    pdf_path = tmp_path / "images.pdf"
    img_a = _png_bytes((255, 0, 0))
    img_b = _png_bytes((0, 128, 255))

    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Page one has two copies of image A and enough text.")
    p1.insert_image(pymupdf.Rect(72, 100, 140, 168), stream=img_a)

    p2 = doc.new_page()
    p2.insert_text((72, 72), "Page two repeats image A and adds image B with enough text.")
    p2.insert_image(pymupdf.Rect(72, 100, 140, 168), stream=img_a)
    p2.insert_image(pymupdf.Rect(160, 100, 228, 168), stream=img_b)
    doc.save(str(pdf_path))
    doc.close()

    units = parse_document(pdf_path, "pdf")
    enriched, visuals = extract_pdf_multimodal(pdf_path, units)

    assert len(enriched) == 2
    image_visuals = [v for v in visuals if v.element_type == "image"]
    # Duplicate image A on page 2 is skipped -> only 2 unique image hashes
    assert len(image_visuals) == 2
    assert image_visuals[0].page_number == 1
    assert image_visuals[1].page_number == 2
    assert image_visuals[0].content_hash != image_visuals[1].content_hash


def test_task_wires_ocr_and_visuals_into_chunks_and_db(tmp_path: Path):
    """process_document_task persists DocumentVisual rows and indexes OCR text into chunks."""
    pdf_path = tmp_path / "scanned.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(str(pdf_path))
    doc.close()

    set_session_local(TestingSessionLocal)
    db = TestingSessionLocal()
    try:
        user = User(email="ocr@example.com", password_hash="hashed")
        db.add(user)
        db.flush()
        ws = Workspace(name="OCR WS", owner_id=user.id)
        db.add(ws)
        db.flush()
        document = Document(
            workspace_id=ws.id,
            filename="scanned.pdf",
            file_type="pdf",
            file_size_bytes=pdf_path.stat().st_size,
            storage_path=str(pdf_path),
            content_hash="a" * 64,
            status="queued",
        )
        db.add(document)
        db.flush()
        job = IngestionJob(
            document_id=document.id,
            workspace_id=ws.id,
            status="queued",
            stage="queued",
        )
        db.add(job)
        db.commit()
        job_id = str(job.id)
        doc_id = document.id
    finally:
        db.close()

    with (
        patch(
            "ingestion.multimodal.pytesseract.image_to_string",
            return_value="OCR extracted finding from scanned page one.",
        ),
        patch("tasks.embed_texts", return_value=[[0.1] * 384]),
    ):
        process_document_task(job_id)

    db = TestingSessionLocal()
    try:
        chunks = db.execute(
            select(DocumentChunk).where(DocumentChunk.document_id == doc_id)
        ).scalars().all()
        visuals = db.execute(
            select(DocumentVisual).where(DocumentVisual.document_id == doc_id)
        ).scalars().all()

        assert len(chunks) == 1
        assert chunks[0].page_number == 1
        assert "OCR extracted finding" in chunks[0].content
        assert len(visuals) == 1
        assert visuals[0].element_type == "page_scan"
        assert visuals[0].extracted_text == "OCR extracted finding from scanned page one."
    finally:
        db.close()
