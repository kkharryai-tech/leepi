"""Add custom_workflow_id FK to workflow_executions.

Links each execution to the custom workflow that produced it,
enabling "show latest results" when clicking saved workflows.

Revision ID: 0012
Revises: 0011
"""

import sqlalchemy as sa
from alembic import op

revision = "0012"
down_revision = "0011"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "workflow_executions",
        sa.Column("custom_workflow_id", sa.String(36), nullable=True),
    )
    op.create_foreign_key(
        "fk_execution_custom_workflow",
        "workflow_executions",
        "custom_workflows",
        ["custom_workflow_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index(
        "ix_workflow_executions_custom_workflow_id",
        "workflow_executions",
        ["custom_workflow_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_workflow_executions_custom_workflow_id",
        table_name="workflow_executions",
    )
    op.drop_constraint(
        "fk_execution_custom_workflow",
        "workflow_executions",
        type_="foreignkey",
    )
    op.drop_column("workflow_executions", "custom_workflow_id")
