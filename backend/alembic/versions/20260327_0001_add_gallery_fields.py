"""Add gallery fields to execution_shares for public nano-app gallery.

Revision ID: 0018
Revises: 0017
Create Date: 2026-03-27
"""

from alembic import op
import sqlalchemy as sa

revision = "0018"
down_revision = "0017"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "execution_shares",
        sa.Column("is_gallery_listed", sa.Boolean(), nullable=False, server_default="false"),
    )
    op.add_column(
        "execution_shares",
        sa.Column("gallery_title", sa.String(200), nullable=True),
    )
    op.add_column(
        "execution_shares",
        sa.Column("creator_display_name", sa.String(100), nullable=True),
    )
    op.create_index(
        "ix_shares_gallery",
        "execution_shares",
        ["is_gallery_listed", "is_active", "is_deleted"],
    )


def downgrade() -> None:
    op.drop_index("ix_shares_gallery", table_name="execution_shares")
    op.drop_column("execution_shares", "creator_display_name")
    op.drop_column("execution_shares", "gallery_title")
    op.drop_column("execution_shares", "is_gallery_listed")
