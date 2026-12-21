"""Create kg_sync_status table for Neo4j sync tracking.

Tracks per-document Neo4j projection status (PENDING/SYNCED/FAILED/ABANDONED).
Used by sync_neo4j_for_document Celery task and sweep_pending_neo4j_syncs beat task.

Revision ID: 0017
Revises: 0016
"""

import sqlalchemy as sa
from alembic import op

revision = "0017"
down_revision = "0016"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "kg_sync_status",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("created_at", sa.DateTime, nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime, nullable=False, server_default=sa.func.now()),
        sa.Column("org_id", sa.String(36), nullable=False),
        sa.Column("created_by_id", sa.String(36), nullable=True),
        sa.Column("is_deleted", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("deleted_at", sa.DateTime, nullable=True),
        sa.Column("deleted_by_id", sa.String(36), nullable=True),
        sa.Column("version", sa.Integer, nullable=False, server_default="1"),
        sa.Column("updated_by_id", sa.String(36), nullable=True),
        sa.Column("document_id", sa.String(36), nullable=False, unique=True, index=True),
        sa.Column("sync_status", sa.String(20), nullable=False, server_default="PENDING"),
        sa.Column("last_attempt_at", sa.DateTime, nullable=True),
        sa.Column("retry_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("error_message", sa.Text, nullable=True),
    )
    op.create_index(
        "ix_kg_sync_status_org_status",
        "kg_sync_status",
        ["org_id", "sync_status"],
    )


def downgrade() -> None:
    op.drop_index("ix_kg_sync_status_org_status", table_name="kg_sync_status")
    op.drop_table("kg_sync_status")
