"""Fix JSON → JSONB on KG columns for PostgreSQL || concatenation.

The || operator only works with JSONB, not JSON. Previous migration 0014
added chunk_ids as JSON. This migration alters both chunk_ids and
evidence_chunk_ids to JSONB.

Revision ID: 0015
Revises: 0014
"""

import sqlalchemy as sa
from alembic import op

revision = "0015"
down_revision = "0014"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Fix chunk_ids: JSON → JSONB (needed for || in ON CONFLICT upserts)
    op.execute(
        "ALTER TABLE graph_entity_documents "
        "ALTER COLUMN chunk_ids TYPE JSONB USING chunk_ids::jsonb"
    )

    # Fix evidence_chunk_ids: JSON → JSONB (same || issue)
    op.execute(
        "ALTER TABLE graph_edges "
        "ALTER COLUMN evidence_chunk_ids TYPE JSONB "
        "USING evidence_chunk_ids::jsonb"
    )


def downgrade() -> None:
    op.execute(
        "ALTER TABLE graph_edges "
        "ALTER COLUMN evidence_chunk_ids TYPE JSON "
        "USING evidence_chunk_ids::json"
    )
    op.execute(
        "ALTER TABLE graph_entity_documents "
        "ALTER COLUMN chunk_ids TYPE JSON "
        "USING chunk_ids::json"
    )
