"""Unit tests for Celery ingestion tasks (Day 5, Subgoal 3)."""

from __future__ import annotations

import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
import pytest
from sqlalchemy import select

from config import settings
from conftest import TestingSessionLocal
from ingestion.embeddings import EmbeddingError
from ingestion.parsers import DocumentParseError
from models import Document, DocumentChunk, IngestionJob
from tasks import process_document_task, set_session_local


def _fake_embed_texts(texts: list[str], **_kwargs) -> list[list[float]]:
    return [[0.01 * (i + 1)] * settings.embedding_dim for i in range(len(texts))]


@pytest.fixture(autouse=True)
def task_db_session():
    """Override the session factory for tasks with the shared test session."""
    set_session_local(TestingSessionLocal)
    yield
    from database import SessionLocal as DefaultSessionLocal

    set_session_local(DefaultSessionLocal)


def _create_doc_and_job(
    db,
    *,
    filename: str,
    file_type: str,
    storage_path: Path,
) -> tuple[Document, IngestionJob]:
    workspace_id = uuid.uuid4()
    document = Document(
        workspace_id=workspace_id,
        filename=filename,
        file_type=file_type,
        file_size_bytes=storage_path.stat().st_size if storage_path.exists() else 0,
        storage_path=str(storage_path),
        content_hash="a" * 64,
        status="queued",
    )
    db.add(document)
    db.flush()

    job = IngestionJob(
        document_id=document.id,
        workspace_id=workspace_id,
        status="queued",
        stage="queued",
    )
    db.add(job)
    db.commit()
    db.refresh(document)
    db.refresh(job)
    return document, job


def test_process_document_task_transitions_to_completed(tmp_path: Path):
    """process_document_task parses, chunks, embeds, and persists chunks."""
    txt_file = tmp_path / "test.txt"
    txt_file.write_text("Hello Kivi ingestion pipeline.", encoding="utf-8")

    db = TestingSessionLocal()
    try:
        document, job = _create_doc_and_job(
            db, filename="test.txt", file_type="txt", storage_path=txt_file
        )
        with patch("tasks.embed_texts", side_effect=_fake_embed_texts) as mock_embed:
            process_document_task(str(job.id))

        mock_embed.assert_called_once()
        db.refresh(job)
        db.refresh(document)

        assert document.status == "completed"
        assert job.status == "completed"
        assert job.stage == "completed"
        assert job.error_message is None

        chunks = db.execute(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document.id)
            .order_by(DocumentChunk.chunk_index.asc())
        ).scalars().all()
        assert len(chunks) == 1
        assert chunks[0].content == "Hello Kivi ingestion pipeline."
        assert chunks[0].workspace_id == document.workspace_id
        assert len(chunks[0].embedding) == settings.embedding_dim
        assert chunks[0].embedding_model == settings.embedding_model_name
    finally:
        db.close()


def test_process_document_task_pdf_and_idempotency(tmp_path: Path):
    """End-to-end multi-page PDF ingestion and idempotent re-run replace chunks/embeddings cleanly."""
    pdf_path = tmp_path / "multi.pdf"
    pdf = pymupdf.open()
    p1 = pdf.new_page()
    p1.insert_text((72, 72), "Page one has sufficient digital text for chunking.")
    p2 = pdf.new_page()
    p2.insert_text((72, 72), "Page two also has sufficient digital text for chunking.")
    pdf.save(str(pdf_path))
    pdf.close()

    db = TestingSessionLocal()
    try:
        document, job = _create_doc_and_job(
            db, filename="multi.pdf", file_type="pdf", storage_path=pdf_path
        )

        with patch("tasks.embed_texts", side_effect=_fake_embed_texts):
            process_document_task(str(job.id))
            process_document_task(str(job.id))  # second run must be idempotent

        db.refresh(job)
        db.refresh(document)
        assert job.status == "completed"
        assert document.status == "completed"

        chunks = db.execute(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document.id)
            .order_by(DocumentChunk.chunk_index.asc())
        ).scalars().all()
        assert len(chunks) == 2
        assert [c.chunk_index for c in chunks] == [0, 1]
        assert [c.page_number for c in chunks] == [1, 2]
        assert all(len(c.embedding) == settings.embedding_dim for c in chunks)
    finally:
        db.close()


def test_process_document_task_markdown_preserves_headings(tmp_path: Path):
    """Markdown ingestion persists section_heading provenance and embeddings."""
    md_path = tmp_path / "notes.md"
    md_path.write_text("# Architecture\nFastAPI backend.\n\n## Storage\nPostgreSQL.", encoding="utf-8")

    db = TestingSessionLocal()
    try:
        document, job = _create_doc_and_job(
            db, filename="notes.md", file_type="md", storage_path=md_path
        )
        with patch("tasks.embed_texts", side_effect=_fake_embed_texts):
            process_document_task(str(job.id))

        chunks = db.execute(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document.id)
            .order_by(DocumentChunk.chunk_index.asc())
        ).scalars().all()
        assert len(chunks) == 2
        assert chunks[0].section_heading == "Architecture"
        assert chunks[1].section_heading == "Architecture > Storage"
        assert all(c.embedding_model == settings.embedding_model_name for c in chunks)
    finally:
        db.close()


def test_process_document_task_csv_completes_without_calling_embed(tmp_path: Path):
    """CSV documents complete cleanly with 0 text chunks and never call embed_texts."""
    csv_path = tmp_path / "metrics.csv"
    csv_path.write_text("col_a,col_b\n1,2\n", encoding="utf-8")

    db = TestingSessionLocal()
    try:
        document, job = _create_doc_and_job(
            db, filename="metrics.csv", file_type="csv", storage_path=csv_path
        )
        with patch("tasks.embed_texts", MagicMock()) as mock_embed:
            process_document_task(str(job.id))

        mock_embed.assert_not_called()
        db.refresh(job)
        db.refresh(document)
        assert job.status == "completed"
        assert document.status == "completed"

        chunk_count = db.query(DocumentChunk).filter(DocumentChunk.document_id == document.id).count()
        assert chunk_count == 0
    finally:
        db.close()


def test_process_document_task_embedding_error_marks_failed(tmp_path: Path):
    """EmbeddingError rolls back cleanly and marks job and document as failed."""
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Some content to embed.", encoding="utf-8")

    db = TestingSessionLocal()
    try:
        document, job = _create_doc_and_job(
            db, filename="notes.txt", file_type="txt", storage_path=txt_file
        )
        with patch("tasks.embed_texts", side_effect=EmbeddingError("Embedding model unavailable.")):
            with pytest.raises(EmbeddingError):
                process_document_task(str(job.id))

        db.refresh(job)
        db.refresh(document)
        assert job.status == "failed"
        assert document.status == "failed"
        assert job.error_message == "Embedding model unavailable."
        assert db.query(DocumentChunk).filter(DocumentChunk.document_id == document.id).count() == 0
    finally:
        db.close()


def test_process_document_task_handles_missing_job():
    """Test that process_document_task handles missing job_id gracefully."""
    process_document_task(str(uuid.uuid4()))
    process_document_task("not-a-uuid")


def test_process_document_task_handles_missing_document():
    """Test that process_document_task handles missing document gracefully."""
    db = TestingSessionLocal()
    try:
        workspace_id = uuid.uuid4()
        job = IngestionJob(
            document_id=uuid.uuid4(),
            workspace_id=workspace_id,
            status="queued",
            stage="queued",
        )
        db.add(job)
        db.commit()
        db.refresh(job)

        process_document_task(str(job.id))

        db.refresh(job)
        assert job.status == "queued"
    finally:
        db.close()


def test_process_document_task_corrupted_pdf_marks_failed(tmp_path: Path):
    """Corrupted PDF marks job and document failed with a sanitized error_message."""
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4\nnot-valid-pdf")

    db = TestingSessionLocal()
    try:
        document, job = _create_doc_and_job(
            db, filename="corrupt.pdf", file_type="pdf", storage_path=bad_pdf
        )

        with pytest.raises(DocumentParseError):
            process_document_task(str(job.id))

        db.refresh(job)
        db.refresh(document)
        assert job.status == "failed"
        assert document.status == "failed"
        assert job.error_message is not None
        assert str(tmp_path) not in job.error_message
    finally:
        db.close()


def test_process_document_task_missing_file_marks_failed_without_path_leak(tmp_path: Path):
    """Missing file on disk marks job/document failed without leaking local paths."""
    missing_path = tmp_path / "secret_dir" / "gone.txt"

    db = TestingSessionLocal()
    try:
        document, job = _create_doc_and_job(
            db, filename="gone.txt", file_type="txt", storage_path=missing_path
        )

        with pytest.raises(DocumentParseError):
            process_document_task(str(job.id))

        db.refresh(job)
        db.refresh(document)
        assert job.status == "failed"
        assert document.status == "failed"
        assert job.error_message == "Document file not found in storage."
        assert str(tmp_path) not in job.error_message
    finally:
        db.close()
