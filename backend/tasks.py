"""Celery tasks for document ingestion."""
from __future__ import annotations

import uuid

from celery import Celery
from celery_app import celery_app
from database import SessionLocal as DefaultSessionLocal
from models import Document, IngestionJob


# Allow overriding SessionLocal for testing
SessionLocal = DefaultSessionLocal


def set_session_local(session_factory):
    """Override the session factory for testing."""
    global SessionLocal
    SessionLocal = session_factory


@celery_app.task(name="process_document_task")
def process_document_task(job_id: str) -> None:
    """Stub ingestion task: transitions queued job and document to completed."""
    db = SessionLocal()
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

        job.status = "extracting"
        job.stage = "extracting"
        db.commit()

        job.status = "completed"
        job.stage = "completed"
        document.status = "completed"
        db.commit()
    except Exception as exc:
        try:
            job = db.get(IngestionJob, parsed_job_id)
            if job is not None:
                job.status = "failed"
                job.error_message = str(exc)[:500]
                db.commit()
            document = db.get(Document, job.document_id) if job else None
            if document is not None:
                document.status = "failed"
                db.commit()
        except Exception:
            pass
        raise
    finally:
        db.close()