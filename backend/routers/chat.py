"""Workspace-isolated conversation CRUD routes."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Body, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from database import get_db
from generation.chat_service import run_chat_turn
from generation.llm_client import (
    LLMConfigurationError,
    LLMError,
    LLMRateLimitError,
    LLMUnavailableError,
)
from ingestion.embeddings import EmbeddingError, embed_query
from models import Conversation, Message, User
from routers.auth import get_current_user
from routers.documents import _get_owned_workspace
from schemas import (
    ChatRequest,
    ChatResponse,
    ConversationCreate,
    ConversationDetailResponse,
    ConversationResponse,
)

router = APIRouter(
    prefix="/workspaces/{workspace_id}/conversations",
    tags=["conversations"],
)


def _get_owned_conversation(
    workspace_id: uuid.UUID,
    conversation_id: uuid.UUID,
    db: Session,
    current_user: User,
) -> Conversation:
    """Return a conversation only if it belongs to the user's owned workspace."""
    _get_owned_workspace(workspace_id, db, current_user)
    conv = db.execute(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.workspace_id == workspace_id,
            Conversation.user_id == current_user.id,
        )
    ).scalar_one_or_none()
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    return conv


@router.post(
    "",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_conversation(
    workspace_id: uuid.UUID,
    payload: ConversationCreate = Body(default_factory=ConversationCreate),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Conversation:
    """Create a new conversation inside the authenticated user's workspace."""
    _get_owned_workspace(workspace_id, db, current_user)
    conv = Conversation(
        workspace_id=workspace_id,
        user_id=current_user.id,
        title=payload.title,
    )
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return conv


@router.get("", response_model=list[ConversationResponse])
def list_conversations(
    workspace_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[Conversation]:
    """List conversations in a workspace ordered by most recently updated."""
    _get_owned_workspace(workspace_id, db, current_user)
    rows = db.execute(
        select(Conversation)
        .where(
            Conversation.workspace_id == workspace_id,
            Conversation.user_id == current_user.id,
        )
        .order_by(Conversation.updated_at.desc(), Conversation.created_at.desc())
    ).scalars().all()
    return list(rows)


@router.get("/{conversation_id}", response_model=ConversationDetailResponse)
def get_conversation(
    workspace_id: uuid.UUID,
    conversation_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ConversationDetailResponse:
    """Return a conversation with its messages ordered chronologically."""
    conv = _get_owned_conversation(workspace_id, conversation_id, db, current_user)
    messages = db.execute(
        select(Message)
        .options(selectinload(Message.citations))
        .where(Message.conversation_id == conv.id)
        .order_by(Message.created_at.asc())
    ).scalars().all()
    return ConversationDetailResponse(
        id=conv.id,
        workspace_id=conv.workspace_id,
        user_id=conv.user_id,
        title=conv.title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        messages=list(messages),
    )


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(
    workspace_id: uuid.UUID,
    conversation_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> None:
    """Delete a conversation and cascade-delete its messages."""
    conv = _get_owned_conversation(workspace_id, conversation_id, db, current_user)
    db.delete(conv)
    db.commit()


@router.post("/{conversation_id}/messages", response_model=ChatResponse)
def send_chat_message(
    workspace_id: uuid.UUID,
    conversation_id: uuid.UUID,
    payload: ChatRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ChatResponse:
    """Run a grounded RAG chat turn inside an owned conversation."""
    conv = _get_owned_conversation(workspace_id, conversation_id, db, current_user)

    try:
        return run_chat_turn(
            db=db,
            conversation=conv,
            request=payload,
            embed_fn=embed_query,
        )
    except LLMRateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except (
        LLMConfigurationError,
        LLMUnavailableError,
        LLMError,
        EmbeddingError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
