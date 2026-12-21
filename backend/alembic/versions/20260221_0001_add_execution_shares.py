"""Add execution_shares table for shareable workflow result links.

Token-based public access to completed workflow execution results.
Anyone with the share_token can view sections without authentication.

Revision ID: 0008
Revises: 0007
Create Date: 2026-02-21
"""

from alembic import op
import sqlalchemy as sa

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "execution_shares",
        # BaseModel fields
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=True),
        # TenantAwareMixin fields
        sa.Column("org_id", sa.String(36), sa.ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("created_by_id", sa.String(36), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        # SoftDeleteMixin fields
        sa.Column("is_deleted", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("deleted_by_id", sa.String(36), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        # AuditMixin fields
        sa.Column("updated_by_id", sa.String(36), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("version", sa.Integer, nullable=False, server_default="1"),
        # Domain-specific columns
        sa.Column("share_token", sa.String(64), unique=True, nullable=False),
        sa.Column("execution_id", sa.String(36), sa.ForeignKey("workflow_executions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("access_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("is_active", sa.Boolean, nullable=False, server_default=sa.true()),
    )
    # Indexes
    op.create_index("ix_execution_shares_token", "execution_shares", ["share_token"], unique=True)
    op.create_index("ix_execution_shares_execution", "execution_shares", ["execution_id"])
    op.create_index("ix_execution_shares_org", "execution_shares", ["org_id"])


def downgrade() -> None:
    op.drop_index("ix_execution_shares_org", table_name="execution_shares")
    op.drop_index("ix_execution_shares_execution", table_name="execution_shares")
    op.drop_index("ix_execution_shares_token", table_name="execution_shares")
    op.drop_table("execution_shares")
