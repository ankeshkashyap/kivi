"""Secure document upload endpoint — strictly scoped to the authenticated owner's workspace."""

from __future__ import annotations

import hashlib
import os
import re
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from routers.auth import get_current_user
from config import settings
from database import get_db
from models import Document, DocumentChunk, IngestionJob, User, Workspace
from schemas import (
    DocumentChunkResponse,
    DocumentResponse,
    DocumentUploadResponse,
    IngestionJobResponse,
)
from tasks import process_document_task

router = APIRouter(prefix="/workspaces/{workspace_id}", tags=["documents"])

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ALLOWED_EXTENSIONS: set[str] = {"pdf", "docx", "pptx", "txt", "md", "csv"}

# Magic-byte signatures for binary formats (first N bytes → expected prefix)
MAGIC_BYTES: dict[str, bytes] = {
    "pdf": b"%PDF",
    "docx": b"PK\x03\x04",   # ZIP-based (Office Open XML)
    "pptx": b"PK\x03\x04",   # ZIP-based (Office Open XML)
}

CHUNK_SIZE = 64 * 1024  # 64 KB

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_UNSAFE_RE = re.compile(r"[^\w\s.\-]", re.UNICODE)


def _sanitize_filename(raw: str) -> str:
    """Strip directory components and unsafe characters from a filename.

    Path-traversal attacks like ``../../etc/passwd.txt`` are reduced to
    ``passwd.txt``.  Characters that are not word chars, spaces, dots, or
    hyphens are removed.  The result is stripped and limited to 200 chars.
    """
    # Remove directory components (handles both / and \\)
    base = os.path.basename(raw.replace("\\", "/"))
    # Strip unsafe characters
    safe = _UNSAFE_RE.sub("", base).strip()
    return safe[:200] if safe else "upload"


def _get_owned_workspace(
    workspace_id: uuid.UUID,
    db: Session,
    current_user: User,
) -> Workspace:
    """Return the workspace if it exists and belongs to current_user, else 404."""
    ws = db.execute(
        select(Workspace).where(
            Workspace.id == workspace_id,
            Workspace.owner_id == current_user.id,
        )
    ).scalar_one_or_none()
    if ws is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workspace not found")
    return ws


# ---------------------------------------------------------------------------
# Upload endpoint
# ---------------------------------------------------------------------------


@router.post(
    "/documents",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    workspace_id: uuid.UUID,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentUploadResponse:
    """Upload a document to a workspace.

    Validates extension, enforces size limit, computes SHA-256, persists to
    disk, creates Document + IngestionJob rows, and fires the Celery task.
    Returns 202 Accepted with DocumentUploadResponse.
    """
    # 1. Ownership check — 404 for missing or other-owner workspaces
    _get_owned_workspace(workspace_id, db, current_user)

    # 2. Extension validation
    original_name = file.filename or "upload"
    safe_name = _sanitize_filename(original_name)
    ext = safe_name.rsplit(".", 1)[-1].lower() if "." in safe_name else ""

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '.{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    # 3. Stream file: enforce size limit + compute SHA-256 + capture first bytes
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    hasher = hashlib.sha256()
    total_bytes = 0
    first_chunk: bytes | None = None
    chunks: list[bytes] = []

    while True:
        chunk = await file.read(CHUNK_SIZE)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"File exceeds the {settings.max_upload_size_mb} MB size limit.",
            )
        hasher.update(chunk)
        if first_chunk is None:
            first_chunk = chunk
        chunks.append(chunk)

    # 4. Reject empty files
    if total_bytes == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    # 5. Magic-byte validation for binary formats
    if ext in MAGIC_BYTES and first_chunk is not None:
        expected = MAGIC_BYTES[ext]
        if not first_chunk[: len(expected)].startswith(expected):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File content does not match expected format for .{ext}.",
            )

    content_hash = hasher.hexdigest()

    # 6. Persist to disk: UPLOAD_DIR/<workspace_id>/<doc_uuid>_<safe_name>
    doc_id = uuid.uuid4()
    upload_root = Path(settings.upload_dir)
    ws_dir = upload_root / str(workspace_id)
    ws_dir.mkdir(parents=True, exist_ok=True)

    stored_filename = f"{doc_id}_{safe_name}"
    dest_path = ws_dir / stored_filename
    storage_path = str(dest_path)

    try:
        with open(dest_path, "wb") as fh:
            for chunk in chunks:
                fh.write(chunk)
    except OSError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save uploaded file.",
        ) from exc

    # 7. Create Document + IngestionJob in a single transaction
    document = Document(
        id=doc_id,
        workspace_id=workspace_id,
        filename=safe_name,
        file_type=ext,
        file_size_bytes=total_bytes,
        storage_path=storage_path,
        content_hash=content_hash,
        status="queued",
    )
    db.add(document)
    db.flush()  # assign PK without committing yet

    job = IngestionJob(
        workspace_id=workspace_id,
        document_id=document.id,
        status="queued",
        stage="queued",
    )
    db.add(job)
    db.commit()
    db.refresh(document)
    db.refresh(job)

    # 8. Fire Celery task (mocked in tests)
    process_document_task.delay(str(job.id))

    return DocumentUploadResponse(
        document=DocumentResponse.model_validate(document),
        job=IngestionJobResponse.model_validate(job),
    )


# ---------------------------------------------------------------------------
# List, Job Polling, and Delete endpoints (Day 3, Subgoal 4)
# ---------------------------------------------------------------------------


@router.get("/documents", response_model=list[DocumentResponse])
def list_documents(
    workspace_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[Document]:
    """List all documents in the authenticated user's workspace, newest first."""
    _get_owned_workspace(workspace_id, db, current_user)
    result = db.execute(
        select(Document)
        .where(Document.workspace_id == workspace_id)
        .order_by(Document.created_at.desc())
    )
    return list(result.scalars().all())


@router.get("/jobs/{job_id}", response_model=IngestionJobResponse)
def get_ingestion_job(
    workspace_id: uuid.UUID,
    job_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> IngestionJob:
    """Poll the status of an ingestion job scoped to the user's workspace."""
    _get_owned_workspace(workspace_id, db, current_user)
    job = db.execute(
        select(IngestionJob).where(
            IngestionJob.id == job_id,
            IngestionJob.workspace_id == workspace_id,
        )
    ).scalar_one_or_none()
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Ingestion job not found",
        )
    return job


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    workspace_id: uuid.UUID,
    document_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> None:
    """Delete a document, its ingestion jobs, and its stored file on disk."""
    _get_owned_workspace(workspace_id, db, current_user)
    document = db.execute(
        select(Document).where(
            Document.id == document_id,
            Document.workspace_id == workspace_id,
        )
    ).scalar_one_or_none()
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )

    storage_path = Path(document.storage_path)

    # Delete associated chunks and jobs explicitly so SQLite and Postgres behave identically
    db.execute(
        delete(DocumentChunk).where(
            DocumentChunk.document_id == document.id,
            DocumentChunk.workspace_id == workspace_id,
        )
    )
    db.execute(
        delete(IngestionJob).where(
            IngestionJob.document_id == document.id,
            IngestionJob.workspace_id == workspace_id,
        )
    )
    db.delete(document)
    db.commit()

    # Safely remove local file if it exists (no error if already missing)
    storage_path.unlink(missing_ok=True)


@router.get(
    "/documents/{document_id}/chunks",
    response_model=list[DocumentChunkResponse],
)
def list_document_chunks(
    workspace_id: uuid.UUID,
    document_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[DocumentChunk]:
    """List extracted chunks for a workspace document ordered by chunk_index."""
    _get_owned_workspace(workspace_id, db, current_user)
    document = db.execute(
        select(Document).where(
            Document.id == document_id,
            Document.workspace_id == workspace_id,
        )
    ).scalar_one_or_none()
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )

    result = db.execute(
        select(DocumentChunk)
        .where(
            DocumentChunk.document_id == document_id,
            DocumentChunk.workspace_id == workspace_id,
        )
        .order_by(DocumentChunk.chunk_index.asc())
    )
    return list(result.scalars().all())
