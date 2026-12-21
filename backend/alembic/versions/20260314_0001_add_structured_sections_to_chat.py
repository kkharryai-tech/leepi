"""Add structured_sections column to chat_messages for SmartCards.

Stores SmartCard structured output sections (table, metric, timeline, etc.)
alongside chat message content. Nullable JSON — NULL when no SmartCards
were generated for the response.

Revision ID: 0016
Revises: 0015
"""

import sqlalchemy as sa
from alembic import op

revision = "0016"
down_revision = "0015"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "chat_messages",
        sa.Column("structured_sections", sa.JSON(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("chat_messages", "structured_sections")
