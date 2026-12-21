"""Add custom_workflows table for user-created workflow definitions.

Stores JSON workflow definitions created via the visual workflow builder.
Each workflow is org-scoped with tenant isolation, soft delete, and audit fields.

Revision ID: 0005
Revises: 0004
Create Date: 2026-02-11
"""

from alembic import op
import sqlalchemy as sa

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "custom_workflows",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=True),
        sa.Column("org_id", sa.String(36), sa.ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("created_by_id", sa.String(36), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("is_deleted", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("deleted_by_id", sa.String(36), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("updated_by_id", sa.String(36), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("version", sa.Integer, nullable=False, server_default="1"),
        # Domain-specific columns
        sa.Column("name", sa.String(100), nullable=False),
        sa.Column("vertical", sa.String(50), nullable=False),
        sa.Column("description", sa.Text, nullable=True, server_default=""),
        sa.Column("definition", sa.JSON, nullable=False),
        sa.Column("is_published", sa.Boolean, nullable=False, server_default=sa.false()),
    )

    op.create_index("ix_custom_workflows_org_name", "custom_workflows", ["org_id", "name"])
    op.create_index("ix_custom_workflows_org_vertical", "custom_workflows", ["org_id", "vertical"])
    op.create_index("ix_custom_workflows_name", "custom_workflows", ["name"])


def downgrade() -> None:
    op.drop_index("ix_custom_workflows_name", table_name="custom_workflows")
    op.drop_index("ix_custom_workflows_org_vertical", table_name="custom_workflows")
    op.drop_index("ix_custom_workflows_org_name", table_name="custom_workflows")
    op.drop_table("custom_workflows")
