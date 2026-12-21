"""Add chat_session_shares table for shareable chat session links.

Token-based public access to chat session conversations.
Anyone with the share_token can view messages without authentication.
Snapshot-based: only messages created before shared_at are included.

Revision ID: 0009
Revises: 0008
Create Date: 2026-02-21
"""

from alembic import op
import sqlalchemy as sa

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "chat_session_shares",
        # BaseModel fields
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=True),
        # TenantAwareMixin fields
        sa.Column("org_id", sa.String(36), sa.ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("created_by_id", sa.String(36), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        # SoftDeleteMixin fields
        sa.Column("is_deleted", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("deleted_by_id", sa.String(36), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        # Domain fields
        sa.Column("share_token", sa.String(64), unique=True, nullable=False),
        sa.Column("session_id", sa.String(36), sa.ForeignKey("chat_sessions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("access_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column("shared_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    # Indexes
    op.create_index("ix_chat_session_shares_token", "chat_session_shares", ["share_token"])
    op.create_index("ix_chat_session_shares_session", "chat_session_shares", ["session_id"])
    op.create_index("ix_chat_session_shares_org", "chat_session_shares", ["org_id"])


def downgrade() -> None:
    op.drop_index("ix_chat_session_shares_org", table_name="chat_session_shares")
    op.drop_index("ix_chat_session_shares_session", table_name="chat_session_shares")
    op.drop_index("ix_chat_session_shares_token", table_name="chat_session_shares")
    op.drop_table("chat_session_shares")
