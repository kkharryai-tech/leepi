"""Add source_type and source_url to documents table.

Supports URL and YouTube ingestion — documents can now track their origin
(file upload, web URL, or YouTube transcript).

Revision ID: 0004
Revises: 0003
Create Date: 2026-02-10
"""

from alembic import op
import sqlalchemy as sa

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("source_type", sa.String(20), server_default="file", nullable=False),
    )
    op.add_column(
        "documents",
        sa.Column("source_url", sa.String(2000), nullable=True),
    )
    op.create_index(
        "idx_documents_source_type",
        "documents",
        ["org_id", "source_type"],
    )


def downgrade() -> None:
    op.drop_index("idx_documents_source_type", table_name="documents")
    op.drop_column("documents", "source_url")
    op.drop_column("documents", "source_type")
