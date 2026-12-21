"""Add content_hash column to documents for deduplication.

SHA-256 hash (64 hex chars) of file content, nullable, indexed.
Used to detect duplicate uploads within an org.

Idempotent: uses IF NOT EXISTS to handle Docker create_all() path
where column may already exist from Base.metadata.create_all().

Revision ID: 0013
Revises: 0012
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect as sa_inspect

revision = "0013"
down_revision = "0012"
branch_labels = None
depends_on = None


def upgrade() -> None:
    conn = op.get_bind()
    inspector = sa_inspect(conn)
    columns = [c["name"] for c in inspector.get_columns("documents")]

    if "content_hash" not in columns:
        op.add_column(
            "documents",
            sa.Column("content_hash", sa.String(64), nullable=True),
        )

    indexes = [idx["name"] for idx in inspector.get_indexes("documents")]
    if "ix_documents_content_hash" not in indexes:
        op.create_index("ix_documents_content_hash", "documents", ["content_hash"])


def downgrade() -> None:
    conn = op.get_bind()
    inspector = sa_inspect(conn)

    indexes = [idx["name"] for idx in inspector.get_indexes("documents")]
    if "ix_documents_content_hash" in indexes:
        op.drop_index("ix_documents_content_hash", table_name="documents")

    columns = [c["name"] for c in inspector.get_columns("documents")]
    if "content_hash" in columns:
        op.drop_column("documents", "content_hash")
