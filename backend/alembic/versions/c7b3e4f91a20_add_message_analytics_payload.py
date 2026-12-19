"""add_message_analytics_payload

Revision ID: c7b3e4f91a20
Revises: a6a5496686d3
Create Date: 2026-12-19 16:10:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "c7b3e4f91a20"
down_revision: Union[str, Sequence[str], None] = "a6a5496686d3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add nullable JSON analytics_payload column to messages."""
    op.add_column(
        "messages",
        sa.Column("analytics_payload", sa.JSON(), nullable=True),
    )


def downgrade() -> None:
    """Remove analytics_payload column from messages."""
    op.drop_column("messages", "analytics_payload")
