"""Add chunk_ids JSONB column to graph_entity_documents + fix evidence_chunk_ids type.

JSONB (not JSON) required for PostgreSQL || concatenation in upsert queries.
Enables entity→chunk lookup for GraphRAG retrieval (lexical graph pattern).

Idempotent: checks column existence before adding. Alters existing JSON→JSONB.

Revision ID: 0014
Revises: 0013
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.dialects.postgresql import JSONB

revision = "0014"
down_revision = "0013"
branch_labels = None
depends_on = None


def upgrade() -> None:
    conn = op.get_bind()
    inspector = sa_inspect(conn)

    # Add chunk_ids as JSONB (not JSON — needed for || concatenation in upserts)
    columns = [c["name"] for c in inspector.get_columns("graph_entity_documents")]
    if "chunk_ids" not in columns:
        op.add_column(
            "graph_entity_documents",
            sa.Column(
                "chunk_ids",
                JSONB(),
                nullable=True,
                server_default=sa.text("'[]'::jsonb"),
            ),
        )
    else:
        # Column exists but may be JSON type — alter to JSONB
        op.execute(
            "ALTER TABLE graph_entity_documents "
            "ALTER COLUMN chunk_ids TYPE JSONB USING chunk_ids::jsonb"
        )

    # Fix evidence_chunk_ids on graph_edges: JSON → JSONB (same || issue)
    edge_columns = {
        c["name"]: c for c in inspector.get_columns("graph_edges")
    }
    if "evidence_chunk_ids" in edge_columns:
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
    op.drop_column("graph_entity_documents", "chunk_ids")
