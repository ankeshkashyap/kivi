"""Celery tasks for document ingestion."""

from __future__ import annotations

import re
import uuid

from sqlalchemy import delete, select

from celery_app import celery_app
from config import settings
from database import SessionLocal as DefaultSessionLocal
from generation.llm_client import LLMRateLimitError, LLMUnavailableError
from ingestion.chunker import chunk_parsed_units
from ingestion.embeddings import EmbeddingError, embed_texts
from ingestion.multimodal import ExtractedVisual, extract_pdf_multimodal
from ingestion.parsers import DocumentParseError, ParsedUnit, parse_document
from ingestion.vision import describe_visuals_batched
from models import Document, DocumentChunk, DocumentVisual, IngestionJob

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


@celery_app.task(name="process_document_task", bind=True, max_retries=4)
def process_document_task(self, job_id: str) -> None:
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

        extracted_visuals: list[ExtractedVisual] = []
        cached_by_hash: dict[str, tuple[str, str | None]] = {}
        if document.file_type.lower() == "pdf":
            units, extracted_visuals = extract_pdf_multimodal(
                document.storage_path, units
            )
            if extracted_visuals:
                vision_model = settings.gemini_vision_model.strip()
                hashes = [v.content_hash for v in extracted_visuals]
                cached_rows = db.execute(
                    select(DocumentVisual).where(
                        DocumentVisual.content_hash.in_(hashes),
                        DocumentVisual.model_name == vision_model,
                        DocumentVisual.description.is_not(None),
                    )
                ).scalars().all()
                for row in cached_rows:
                    if row.content_hash not in cached_by_hash and row.description:
                        cached_by_hash[row.content_hash] = (
                            row.description,
                            row.model_name,
                        )

                if settings.enable_vision_interpretation:
                    uncached_images = [
                        v
                        for v in extracted_visuals
                        if v.element_type == "image"
                        and v.content_hash not in cached_by_hash
                    ]
                    if uncached_images:
                        generated = describe_visuals_batched(
                            uncached_images,
                            model_name=vision_model,
                            max_batch_size=settings.vision_max_batch_size,
                            raise_on_transient=True,
                        )
                        for content_hash, desc in generated.items():
                            cached_by_hash[content_hash] = (desc, vision_model)

                for vis in extracted_visuals:
                    cached = cached_by_hash.get(vis.content_hash)
                    visual_text = cached[0] if cached else None
                    if visual_text and vis.element_type != "page_scan":
                        units.append(
                            ParsedUnit(
                                text=visual_text,
                                page_number=vis.page_number,
                                section_heading=f"Visual ({vis.element_type})",
                                metadata={
                                    "source_type": "visual",
                                    "element_type": vis.element_type,
                                },
                            )
                        )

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

        # Idempotent replace: clear prior chunks & visuals for this document
        db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.document_id == document.id,
                DocumentChunk.workspace_id == document.workspace_id,
            )
        )
        db.execute(
            delete(DocumentVisual).where(
                DocumentVisual.document_id == document.id,
                DocumentVisual.workspace_id == document.workspace_id,
            )
        )
        if extracted_visuals:
            db.add_all(
                [
                    DocumentVisual(
                        workspace_id=document.workspace_id,
                        document_id=document.id,
                        page_number=vis.page_number,
                        element_type=vis.element_type,
                        content_hash=vis.content_hash,
                        extracted_text=vis.extracted_text,
                        description=(
                            cached_by_hash[vis.content_hash][0]
                            if vis.content_hash in cached_by_hash
                            else None
                        ),
                        model_name=(
                            cached_by_hash[vis.content_hash][1]
                            if vis.content_hash in cached_by_hash
                            else None
                        ),
                    )
                    for vis in extracted_visuals
                ]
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
    except (LLMRateLimitError, LLMUnavailableError) as exc:
        db.rollback()
        if parsed_job_id is not None:
            job = db.get(IngestionJob, parsed_job_id)
            if job is not None:
                job.status = "retrying"
                job.stage = "retrying"
                job.error_message = None
                db.commit()
        retries = int(getattr(self.request, "retries", 0) or 0)
        countdown = min(300, 15 * (2**retries))
        raise self.retry(exc=exc, countdown=countdown)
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
