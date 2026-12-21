"""Add document intelligence columns for LLM-generated summary, vertical, and type.

These columns are populated during the upload pipeline by DocumentIntelligenceService.
auto_summary: 2-3 sentence LLM summary of document content.
detected_vertical: Free-text vertical (e.g., "healthcare", "culinary", "architecture").
document_type: Free-text document type (e.g., "medical_report", "recipe", "blueprint").

Revision ID: 0011
Revises: 0010
"""

import sqlalchemy as sa
from alembic import op

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("auto_summary", sa.Text(), nullable=True))
    op.add_column("documents", sa.Column("detected_vertical", sa.String(50), nullable=True))
    op.add_column("documents", sa.Column("document_type", sa.String(50), nullable=True))


def downgrade() -> None:
    op.drop_column("documents", "document_type")
    op.drop_column("documents", "detected_vertical")
    op.drop_column("documents", "auto_summary")
