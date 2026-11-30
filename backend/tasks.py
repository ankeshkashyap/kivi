"""Celery tasks for document ingestion."""

from __future__ import annotations

import re
import uuid

from sqlalchemy import delete

from celery_app import celery_app
from config import settings
from database import SessionLocal as DefaultSessionLocal
from ingestion.chunker import chunk_parsed_units
from ingestion.embeddings import EmbeddingError, embed_texts
from ingestion.parsers import DocumentParseError, parse_document
from models import Document, DocumentChunk, IngestionJob

# Allow overriding SessionLocal for testing
SessionLocal = DefaultSessionLocal

_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s'\"]+|/(?:[^\s'\"]+/)+[^\s'\"]*")


def set_session_local(session_factory):
    """Override the session factory for testing."""
    global SessionLocal
    SessionLocal = session_factory


def _sanitize_error_message(exc: Exception) -> str:
    """Return a user-safe error message without stack traces or filesystem paths."""
    if isinstance(exc, DocumentParseError):
        msg = str(exc)
        if msg.startswith("File not found:"):
            return "Document file not found in storage."
        sanitized = _PATH_RE.sub("<file>", msg)
        return sanitized[:500]
    if isinstance(exc, EmbeddingError):
        return _PATH_RE.sub("<file>", str(exc))[:500]
    return "Document processing failed due to an internal error."


@celery_app.task(name="process_document_task")
def process_document_task(job_id: str) -> None:
    """Parse a workspace document, chunk text with provenance, and persist chunks."""
    db = SessionLocal()
    parsed_job_id: uuid.UUID | None = None
    try:
        try:
            parsed_job_id = uuid.UUID(job_id)
        except (ValueError, TypeError):
            return

        job = db.get(IngestionJob, parsed_job_id)
        if job is None:
            return

        document = db.get(Document, job.document_id)
        if document is None:
            return

        # Stage 1: Extract text with page/slide/heading provenance
        job.status = "extracting"
        job.stage = "extracting"
        document.status = "processing"
        db.commit()

        units = parse_document(document.storage_path, document.file_type)

        # Stage 2: Structure-aware recursive chunking
        job.status = "chunking"
        job.stage = "chunking"
        db.commit()

        chunks = chunk_parsed_units(
            units,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

        # Stage 3: Local CPU embeddings (skip when document produced 0 chunks)
        vectors: list[list[float]] = []
        if chunks:
            job.status = "embedding"
            job.stage = "embedding"
            db.commit()

            vectors = embed_texts(
                [chunk.content for chunk in chunks],
                model_name=settings.embedding_model_name,
                batch_size=settings.embedding_batch_size,
            )

        # Idempotent replace: clear prior chunks for this document before inserting
        db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.document_id == document.id,
                DocumentChunk.workspace_id == document.workspace_id,
            )
        )
        if chunks:
            db.add_all(
                [
                    DocumentChunk(
                        document_id=document.id,
                        workspace_id=document.workspace_id,
                        chunk_index=chunk.chunk_index,
                        content=chunk.content,
                        page_number=chunk.page_number,
                        section_heading=chunk.section_heading,
                        char_count=chunk.char_count,
                        metadata_json=chunk.metadata,
                        embedding=vec,
                        embedding_model=settings.embedding_model_name,
                    )
                    for chunk, vec in zip(chunks, vectors)
                ]
            )

        job.status = "completed"
        job.stage = "completed"
        job.error_message = None
        document.status = "completed"
        db.commit()
    except Exception as exc:
        try:
            db.rollback()
            if parsed_job_id is not None:
                job = db.get(IngestionJob, parsed_job_id)
                if job is not None:
                    job.status = "failed"
                    job.error_message = _sanitize_error_message(exc)
                    document = db.get(Document, job.document_id)
                    if document is not None:
                        document.status = "failed"
                    db.commit()
        except Exception:
            pass
        raise
    finally:
        db.close()
