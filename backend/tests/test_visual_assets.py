"""Offline tests for DocumentVisual model, caching, and cascade deletion (Day 10, Subgoal 1)."""

from __future__ import annotations

import uuid

from sqlalchemy import select, text

from conftest import TestingSessionLocal
from models import Document, DocumentVisual, User, Workspace
from schemas import DocumentVisualResponse


def _seed_workspace_and_doc(db, email: str = "alice@example.com") -> tuple[Workspace, Document]:
    user = User(email=email, password_hash="hashed")
    db.add(user)
    db.flush()
    ws = Workspace(name="Visual WS", owner_id=user.id)
    db.add(ws)
    db.flush()
    doc = Document(
        workspace_id=ws.id,
        filename="diagram.pdf",
        file_type="pdf",
        file_size_bytes=1024,
        storage_path=f"storage/uploads/{ws.id}/diagram.pdf",
        content_hash="a" * 64,
        status="completed",
    )
    db.add(doc)
    db.flush()
    return ws, doc


def test_document_visual_persistence_nullable_fields_and_schema():
    """DocumentVisual persists populated and nullable fields and serializes cleanly."""
    db = TestingSessionLocal()
    try:
        db.execute(text("PRAGMA foreign_keys=ON"))
        ws, doc = _seed_workspace_and_doc(db)

        full = DocumentVisual(
            workspace_id=ws.id,
            document_id=doc.id,
            page_number=2,
            element_type="image",
            content_hash="b" * 64,
            extracted_text="Architecture diagram",
            description="Flowchart showing hybrid RRF and reranker.",
            model_name="gemini-3.8-flash",
        )
        minimal = DocumentVisual(
            workspace_id=ws.id,
            document_id=doc.id,
            page_number=None,
            element_type="page_scan",
            content_hash="c" * 64,
            extracted_text=None,
            description=None,
            model_name=None,
        )
        db.add_all([full, minimal])
        db.commit()
        db.refresh(full)
        db.refresh(minimal)

        resp_full = DocumentVisualResponse.model_validate(full)
        assert resp_full.page_number == 2
        assert resp_full.element_type == "image"
        assert resp_full.description == "Flowchart showing hybrid RRF and reranker."

        resp_min = DocumentVisualResponse.model_validate(minimal)
        assert resp_min.page_number is None
        assert resp_min.extracted_text is None
        assert resp_min.description is None
        assert resp_min.model_name is None
    finally:
        db.execute(text("PRAGMA foreign_keys=OFF"))
        db.close()


def test_document_visual_content_hash_lookup_and_reuse():
    """Content-hash + model_name lookup reuses existing cached descriptions."""
    db = TestingSessionLocal()
    try:
        db.execute(text("PRAGMA foreign_keys=ON"))
        ws, doc = _seed_workspace_and_doc(db)

        shared_hash = "d" * 64
        cached = DocumentVisual(
            workspace_id=ws.id,
            document_id=doc.id,
            page_number=1,
            element_type="image",
            content_hash=shared_hash,
            extracted_text=None,
            description="Bar chart comparing Recall@5 across retrievers.",
            model_name="gemini-3.8-flash",
        )
        db.add(cached)
        db.commit()

        hit = db.execute(
            select(DocumentVisual).where(
                DocumentVisual.content_hash == shared_hash,
                DocumentVisual.model_name == "gemini-3.8-flash",
                DocumentVisual.description.is_not(None),
            )
        ).scalar_one_or_none()

        assert hit is not None
        assert hit.description == "Bar chart comparing Recall@5 across retrievers."
    finally:
        db.execute(text("PRAGMA foreign_keys=OFF"))
        db.close()


def test_document_visual_cascade_delete_on_document_and_workspace():
    """Deleting a Document or Workspace cascades cleanly to DocumentVisual rows."""
    db = TestingSessionLocal()
    try:
        db.execute(text("PRAGMA foreign_keys=ON"))
        ws1, doc1 = _seed_workspace_and_doc(db, email="alice@example.com")
        ws2, doc2 = _seed_workspace_and_doc(db, email="bob@example.com")

        v1 = DocumentVisual(
            workspace_id=ws1.id,
            document_id=doc1.id,
            page_number=1,
            element_type="page_scan",
            content_hash="e" * 64,
        )
        v2 = DocumentVisual(
            workspace_id=ws2.id,
            document_id=doc2.id,
            page_number=1,
            element_type="table",
            content_hash="f" * 64,
        )
        db.add_all([v1, v2])
        db.commit()

        # Deleting doc1 removes v1 only
        db.delete(doc1)
        db.commit()
        remaining = db.execute(select(DocumentVisual)).scalars().all()
        assert [r.id for r in remaining] == [v2.id]

        # Deleting ws2 removes doc2 and v2
        db.delete(ws2)
        db.commit()
        assert db.execute(select(DocumentVisual)).scalars().all() == []
    finally:
        db.execute(text("PRAGMA foreign_keys=OFF"))
        db.close()
