"""Baseline schema — stamp existing database.

Revision ID: 0001
Revises:
Create Date: 2026-02-08

This is an empty migration that represents the current database state.
Run `alembic stamp 0001` on the production database to mark it as
"up to date" without executing any operations.
"""

from alembic import op  # noqa: F401

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    """No-op: existing schema is the baseline."""
    pass


def downgrade() -> None:
    """No-op: cannot downgrade past baseline."""
    pass
