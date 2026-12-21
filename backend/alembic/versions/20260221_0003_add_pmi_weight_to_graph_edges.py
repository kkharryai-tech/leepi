"""Add pmi_weight column to graph_edges table.

Stores pre-computed PMI (Pointwise Mutual Information) scores for
co-occurrence edges. Used for noise filtering at index time and
fast API lookups. Query-time PMI is recomputed from current frequencies.

Revision ID: 0010
Revises: 0009
"""

import sqlalchemy as sa
from alembic import op

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "graph_edges",
        sa.Column("pmi_weight", sa.Float(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("graph_edges", "pmi_weight")
