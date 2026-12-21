"""Create workflow_executions and workflow_quota_usage tables.

Revision ID: 0003
Revises: 0002
Create Date: 2026-02-09

Agent Orchestrator Phase 1 — foundation tables for YAML-driven
workflow execution tracking and monthly quota enforcement.
"""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "workflow_executions",
        # BaseModel fields
        sa.Column("id", sa.String(36), primary_key=True, nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=True,
        ),
        # TenantAwareMixin fields
        sa.Column(
            "org_id",
            sa.String(36),
            sa.ForeignKey("organizations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "created_by_id",
            sa.String(36),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        # SoftDeleteMixin fields
        sa.Column("is_deleted", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "deleted_by_id",
            sa.String(36),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        # AuditMixin fields
        sa.Column(
            "updated_by_id",
            sa.String(36),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("version", sa.Integer, nullable=False, server_default="1"),
        # WorkflowExecution-specific fields
        sa.Column("workflow_name", sa.String(100), nullable=False),
        sa.Column("vertical", sa.String(50), nullable=False),
        sa.Column(
            "status", sa.String(20), nullable=False, server_default="pending"
        ),
        sa.Column("input_query", sa.Text, nullable=False),
        sa.Column("document_ids", sa.JSON, nullable=True),
        sa.Column("result_summary", sa.Text, nullable=True),
        sa.Column("structured_data", sa.JSON, nullable=True),
        sa.Column("steps_completed", sa.Integer, nullable=False, server_default="0"),
        sa.Column("steps_total", sa.Integer, nullable=False, server_default="0"),
        sa.Column("execution_time_ms", sa.Integer, nullable=True),
        sa.Column("error_message", sa.Text, nullable=True),
        sa.Column("chat_message_id", sa.String(36), nullable=True),
        sa.Column("idempotency_key", sa.String(64), nullable=True),
        sa.Column("partial_results", sa.JSON, nullable=True),
        sa.Column("checkpoint_state", sa.JSON, nullable=True),
        sa.Column("definition_snapshot", sa.JSON, nullable=True),
    )

    # Individual column indexes
    op.create_index(
        "ix_workflow_executions_workflow_name",
        "workflow_executions",
        ["workflow_name"],
    )
    op.create_index(
        "ix_workflow_executions_vertical",
        "workflow_executions",
        ["vertical"],
    )
    op.create_index(
        "ix_workflow_executions_idempotency_key",
        "workflow_executions",
        ["idempotency_key"],
    )

    # Composite indexes for common query patterns
    op.create_index(
        "ix_workflow_executions_org_status",
        "workflow_executions",
        ["org_id", "status"],
    )
    op.create_index(
        "ix_workflow_executions_org_vertical",
        "workflow_executions",
        ["org_id", "vertical"],
    )

    op.create_table(
        "workflow_quota_usage",
        # BaseModel fields
        sa.Column("id", sa.String(36), primary_key=True, nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=True,
        ),
        # TenantAwareMixin fields
        sa.Column(
            "org_id",
            sa.String(36),
            sa.ForeignKey("organizations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "created_by_id",
            sa.String(36),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        # SoftDeleteMixin fields
        sa.Column("is_deleted", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "deleted_by_id",
            sa.String(36),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        # AuditMixin fields
        sa.Column(
            "updated_by_id",
            sa.String(36),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("version", sa.Integer, nullable=False, server_default="1"),
        # WorkflowQuotaUsage-specific fields
        sa.Column("month_year", sa.String(7), nullable=False),
        sa.Column(
            "execution_count", sa.Integer, nullable=False, server_default="0"
        ),
        # Constraints
        sa.UniqueConstraint("org_id", "month_year", name="uq_workflow_quota_org_month"),
    )


def downgrade() -> None:
    op.drop_table("workflow_quota_usage")
    op.drop_index("ix_workflow_executions_org_vertical", table_name="workflow_executions")
    op.drop_index("ix_workflow_executions_org_status", table_name="workflow_executions")
    op.drop_index("ix_workflow_executions_idempotency_key", table_name="workflow_executions")
    op.drop_index("ix_workflow_executions_vertical", table_name="workflow_executions")
    op.drop_index("ix_workflow_executions_workflow_name", table_name="workflow_executions")
    op.drop_table("workflow_executions")
