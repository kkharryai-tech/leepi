"""Add connected_accounts table for third-party app connectors.

Stores org↔Nango connection mapping. Tokens live in Nango's own PostgreSQL
(AES-GCM encrypted). We only store the mapping + display metadata.

Revision ID: 0007
Revises: 0006
Create Date: 2026-02-20
"""

from alembic import op
import sqlalchemy as sa

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "connected_accounts",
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
        # Domain-specific columns
        sa.Column("provider", sa.String(50), nullable=False),
        sa.Column("nango_connection_id", sa.String(255), nullable=False),
        sa.Column("nango_integration_id", sa.String(255), nullable=False),
        sa.Column("provider_account_name", sa.String(255), nullable=False),
        sa.Column("status", sa.String(20), nullable=False, server_default="active"),
        sa.Column("last_import_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("metadata_json", sa.Text, nullable=False, server_default="{}"),
    )

    # Unique constraint: one connection per provider per org
    op.create_unique_constraint(
        "uq_connected_account_org_provider",
        "connected_accounts",
        ["org_id", "provider"],
    )

    # Indexes for common queries
    op.create_index("ix_connected_accounts_org_status", "connected_accounts", ["org_id", "status"])
    op.create_index("ix_connected_accounts_org_provider", "connected_accounts", ["org_id", "provider"])


def downgrade() -> None:
    op.drop_index("ix_connected_accounts_org_provider", table_name="connected_accounts")
    op.drop_index("ix_connected_accounts_org_status", table_name="connected_accounts")
    op.drop_constraint("uq_connected_account_org_provider", "connected_accounts", type_="unique")
    op.drop_table("connected_accounts")
