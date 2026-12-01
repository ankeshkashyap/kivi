"""add_document_visuals_table

Revision ID: 299c4120fb5b
Revises: f960ae1409c1
Create Date: 2026-12-02 04:20:43.602516

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '299c4120fb5b'
down_revision: Union[str, Sequence[str], None] = 'f960ae1409c1'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "document_visuals",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=True),
        sa.Column("element_type", sa.String(length=32), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("extracted_text", sa.Text(), nullable=True),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("model_name", sa.String(length=255), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["document_id"], ["documents.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id"], ["workspaces.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_document_visuals_content_hash",
        "document_visuals",
        ["content_hash"],
        unique=False,
    )
    op.create_index(
        "ix_document_visuals_document_id",
        "document_visuals",
        ["document_id"],
        unique=False,
    )
    op.create_index(
        "ix_document_visuals_hash_model",
        "document_visuals",
        ["content_hash", "model_name"],
        unique=False,
    )
    op.create_index(
        "ix_document_visuals_workspace_id",
        "document_visuals",
        ["workspace_id"],
        unique=False,
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_document_visuals_workspace_id", table_name="document_visuals")
    op.drop_index("ix_document_visuals_hash_model", table_name="document_visuals")
    op.drop_index("ix_document_visuals_document_id", table_name="document_visuals")
    op.drop_index("ix_document_visuals_content_hash", table_name="document_visuals")
    op.drop_table("document_visuals")
