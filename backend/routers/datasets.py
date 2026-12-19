"""Workspace-isolated CSV dataset upload and management routes."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from analytics.engine import AnalyticalValidationError
from analytics.planner import AnalyticalPlanParseError, query_csv_dataset
from analytics.schema_inspector import CsvValidationError, inspect_csv_bytes
from config import settings
from database import get_db
from generation.chat_service import _auto_title
from generation.llm_client import (
    LLMConfigurationError,
    LLMError,
    LLMRateLimitError,
    LLMUnavailableError,
)
from models import Conversation, CsvDataset, Message, User
from routers.auth import get_current_user
from routers.chat import _get_owned_conversation
from routers.documents import _get_owned_workspace, _sanitize_filename
from schemas import CsvDatasetResponse, CsvQueryRequest, CsvQueryResponse

router = APIRouter(
    prefix="/workspaces/{workspace_id}/datasets",
    tags=["datasets"],
)


def _get_owned_dataset(
    workspace_id: uuid.UUID,
    dataset_id: uuid.UUID,
    db: Session,
    current_user: User,
) -> CsvDataset:
    _get_owned_workspace(workspace_id, db, current_user)
    dataset = db.execute(
        select(CsvDataset).where(
            CsvDataset.id == dataset_id,
            CsvDataset.workspace_id == workspace_id,
        )
    ).scalar_one_or_none()
    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found",
        )
    return dataset


@router.post(
    "/upload",
    response_model=CsvDatasetResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_csv_dataset(
    workspace_id: uuid.UUID,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> CsvDataset:
    """Validate, inspect, store, and register a workspace CSV dataset."""
    _get_owned_workspace(workspace_id, db, current_user)

    original_name = file.filename or "dataset.csv"
    safe_name = _sanitize_filename(original_name)
    ext = safe_name.rsplit(".", 1)[-1].lower() if "." in safe_name else ""
    if ext != "csv":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .csv files are supported for dataset uploads.",
        )

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    raw_bytes = await file.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"CSV file exceeds maximum size of {settings.max_upload_size_mb} MB.",
        )

    try:
        row_count, col_count, columns_schema = inspect_csv_bytes(raw_bytes)
    except CsvValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    dataset_id = uuid.uuid4()
    dest_dir = Path(settings.upload_dir) / str(workspace_id) / "datasets"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{dataset_id}_{safe_name}"
    dest_path.write_bytes(raw_bytes)

    dataset = CsvDataset(
        id=dataset_id,
        workspace_id=workspace_id,
        name=safe_name,
        storage_path=str(dest_path),
        file_size_bytes=len(raw_bytes),
        row_count=row_count,
        column_count=col_count,
        columns_schema=columns_schema,
    )
    try:
        db.add(dataset)
        db.commit()
        db.refresh(dataset)
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise
    return dataset


@router.get("", response_model=list[CsvDatasetResponse])
def list_csv_datasets(
    workspace_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[CsvDataset]:
    """List CSV datasets belonging to an owned workspace."""
    _get_owned_workspace(workspace_id, db, current_user)
    rows = db.execute(
        select(CsvDataset)
        .where(CsvDataset.workspace_id == workspace_id)
        .order_by(CsvDataset.created_at.desc())
    ).scalars().all()
    return list(rows)


@router.get("/{dataset_id}", response_model=CsvDatasetResponse)
def get_csv_dataset(
    workspace_id: uuid.UUID,
    dataset_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> CsvDataset:
    """Return metadata and inspected schema for a single CSV dataset."""
    return _get_owned_dataset(workspace_id, dataset_id, db, current_user)


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_csv_dataset(
    workspace_id: uuid.UUID,
    dataset_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> None:
    """Delete a CSV dataset record and remove its local file."""
    dataset = _get_owned_dataset(workspace_id, dataset_id, db, current_user)
    storage_path = Path(dataset.storage_path)
    db.delete(dataset)
    db.commit()
    storage_path.unlink(missing_ok=True)


@router.post("/{dataset_id}/query", response_model=CsvQueryResponse)
def query_dataset(
    workspace_id: uuid.UUID,
    dataset_id: uuid.UUID,
    payload: CsvQueryRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> CsvQueryResponse:
    """Run a natural-language analytical query over an owned CSV dataset."""
    dataset = _get_owned_dataset(workspace_id, dataset_id, db, current_user)
    conversation: Conversation | None = None
    if payload.conversation_id is not None:
        conversation = _get_owned_conversation(
            workspace_id, payload.conversation_id, db, current_user
        )

    try:
        result = query_csv_dataset(dataset=dataset, question=payload.question)
    except (AnalyticalPlanParseError, AnalyticalValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except LLMRateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except (LLMConfigurationError, LLMUnavailableError, LLMError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    if conversation is not None:
        now = datetime.now(timezone.utc)
        analytics_payload = {
            "dataset_id": str(result.dataset_id),
            "dataset_name": dataset.name,
            "plan": result.plan.model_dump(mode="json"),
            "columns": result.columns,
            "rows": result.rows,
            "row_count": result.row_count,
            "summary_metrics": result.summary_metrics,
            "chart": result.chart.model_dump(mode="json") if result.chart else None,
            "explanation_degraded": result.explanation_degraded,
        }
        user_msg = Message(
            conversation_id=conversation.id,
            role="user",
            content=payload.question,
            created_at=now,
        )
        assistant_msg = Message(
            conversation_id=conversation.id,
            role="assistant",
            content=result.explanation,
            analytics_payload=analytics_payload,
            created_at=datetime.now(timezone.utc),
        )
        db.add(user_msg)
        db.add(assistant_msg)
        if conversation.title == "New Conversation":
            conversation.title = _auto_title(payload.question)
        conversation.updated_at = datetime.now(timezone.utc)
        db.commit()

    return result
