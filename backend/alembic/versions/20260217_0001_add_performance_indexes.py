"""Add performance indexes for Phase 4 hardening.

- idx_documents_org_user: (org_id, created_by_id) on documents table
  Speeds up "my documents" queries that filter by owner within org.

- idx_edges_org_target: (org_id, target_entity_id) on graph_edges table
  Speeds up reverse graph traversal (find edges pointing TO an entity).

Revision ID: 0006
Revises: 0005
Create Date: 2026-02-17
"""

from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index(
        "idx_documents_org_user",
        "documents",
        ["org_id", "created_by_id"],
    )
    op.create_index(
        "idx_edges_org_target",
        "graph_edges",
        ["org_id", "target_entity_id"],
    )


def downgrade() -> None:
    op.drop_index("idx_edges_org_target", table_name="graph_edges")
    op.drop_index("idx_documents_org_user", table_name="documents")
