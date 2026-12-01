"""Grounded chat turn orchestration with memory, retrieval, and persistence."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Callable

from sqlalchemy import select
from sqlalchemy.orm import Session

from config import settings
from generation.citations import (
    CITATION_RESPONSE_SCHEMA,
    CITATION_SYSTEM_INSTRUCTION,
    VerifiedCitation,
    parse_and_verify_citations,
)
from generation.context import build_rag_context
from generation.llm_client import generate_text
from generation.query_rewriter import rewrite_follow_up_query
from ingestion.embeddings import embed_query
from models import Citation, Conversation, Document, Message
from retrieval.pipeline import advanced_search
from schemas import (
    ChatRequest,
    ChatResponse,
    CitationResponse,
    EvidenceChunk,
    MessageResponse,
)

INSUFFICIENT_EVIDENCE_REPLY = (
    "I could not find relevant information in the uploaded workspace "
    "documents to answer this question."
)


def _auto_title(question: str, max_len: int = 80) -> str:
    """Derive a concise conversation title from the first user question."""
    cleaned = " ".join(question.split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def _load_recent_history(
    db: Session,
    conversation_id: uuid.UUID,
    limit: int,
) -> list[Message]:
    if limit <= 0:
        return []
    rows = db.execute(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.desc())
        .limit(limit)
    ).scalars().all()
    return list(reversed(rows))


def run_chat_turn(
    db: Session,
    conversation: Conversation,
    request: ChatRequest,
    *,
    embed_fn: Callable[[str], list[float]] = embed_query,
) -> ChatResponse:
    """Execute a grounded RAG chat turn and persist both messages atomically."""
    history = _load_recent_history(
        db=db,
        conversation_id=conversation.id,
        limit=settings.conversation_history_limit,
    )
    standalone_query, query_rewritten = rewrite_follow_up_query(
        question=request.question,
        history=history,
    )

    effective_top_k = (
        request.top_k if request.top_k is not None else settings.rag_default_top_k
    )
    search_resp = advanced_search(
        db=db,
        workspace_id=conversation.workspace_id,
        query=standalone_query,
        top_k=effective_top_k,
        document_id=request.document_id,
        use_reranker=request.use_reranker,
        use_query_expansion=request.use_query_expansion,
        embed_fn=embed_fn,
    )

    if not search_resp.results:
        insufficient_evidence = True
        answer_text = INSUFFICIENT_EVIDENCE_REPLY
        evidence_items: list[EvidenceChunk] = []
        verified_citations: list[VerifiedCitation] = []
    else:
        doc_ids = list({r.document_id for r in search_resp.results})
        doc_rows = db.execute(
            select(Document.id, Document.filename).where(Document.id.in_(doc_ids))
        ).all()
        doc_titles = {row.id: row.filename for row in doc_rows}

        context_str = build_rag_context(search_resp.results, doc_titles)
        history_section = ""
        if history:
            turns = "\n".join(
                f"{m.role.capitalize()}: {' '.join(m.content.split())}"
                for m in history
            )
            history_section = (
                "Recent conversation (for context only, not primary evidence):\n"
                f"{turns}\n\n"
            )

        prompt = (
            f"{history_section}"
            f"Retrieved evidence:\n{context_str}\n\n"
            f"User question: {request.question}"
        )
        raw_output = generate_text(
            prompt,
            system_instruction=CITATION_SYSTEM_INSTRUCTION,
            model=settings.gemini_generation_model,
            response_mime_type="application/json",
            response_schema=CITATION_RESPONSE_SCHEMA,
        )
        structured = parse_and_verify_citations(
            raw_text=raw_output,
            retrieved_chunks=search_resp.results,
            document_titles=doc_titles,
        )
        answer_text = structured.answer
        insufficient_evidence = structured.insufficient_evidence
        verified_citations = structured.citations
        evidence_items = [
            EvidenceChunk(
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                document_title=doc_titles.get(r.document_id, "Untitled Document"),
                chunk_index=r.chunk_index,
                page_number=r.page_number,
                section_heading=r.section_heading,
                content=r.content,
                score=r.score,
                sources=r.sources,
            )
            for r in search_resp.results
        ]

    now = datetime.now(timezone.utc)
    user_msg = Message(
        conversation_id=conversation.id,
        role="user",
        content=request.question,
        standalone_query=standalone_query,
        created_at=now,
    )
    assistant_msg = Message(
        conversation_id=conversation.id,
        role="assistant",
        content=answer_text,
        standalone_query=None,
        created_at=datetime.now(timezone.utc),
    )
    db.add(user_msg)
    db.add(assistant_msg)
    db.flush()

    for cit in verified_citations:
        db.add(
            Citation(
                message_id=assistant_msg.id,
                document_id=cit.document_id,
                chunk_id=cit.chunk_id,
                evidence_index=cit.evidence_index,
                document_title=cit.document_title,
                page_number=cit.page_number,
                quote=cit.quote,
            )
        )

    if conversation.title == "New Conversation":
        conversation.title = _auto_title(request.question)
    conversation.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(user_msg)
    db.refresh(assistant_msg)

    citation_responses = [
        CitationResponse.model_validate(c) for c in assistant_msg.citations
    ]
    return ChatResponse(
        conversation_id=conversation.id,
        user_message=MessageResponse.model_validate(user_msg),
        assistant_message=MessageResponse.model_validate(assistant_msg),
        standalone_query=standalone_query,
        query_rewritten=query_rewritten,
        insufficient_evidence=insufficient_evidence,
        evidence=evidence_items,
        citations=citation_responses,
    )
