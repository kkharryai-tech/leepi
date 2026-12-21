"""SQLAlchemy models for Agent Orchestrator module.

WorkflowExecution tracks each workflow run. WorkflowQuotaUsage
tracks monthly execution counts per org for tier enforcement.
CustomWorkflow stores user-created workflow definitions from the
visual builder.
All inherit TenantBaseModel for multi-tenant isolation, soft delete,
and audit fields.
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import Boolean, DateTime, ForeignKey, String, Text, Integer, Index, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSON
from sqlalchemy.orm import Mapped, mapped_column

from app.platform.database.base_model import TenantBaseModel


class WorkflowExecution(TenantBaseModel):
    """Records a single workflow execution with state checkpointing.

    Attributes:
        workflow_name: YAML workflow definition name.
        vertical: Content vertical — free-text, any industry (see platform.config.verticals).
        status: Execution status (pending, running, completed, failed, cancelled).
        input_query: User's original query.
        document_ids: List of document IDs being processed.
        result_summary: Human-readable summary of the result.
        structured_data: JSON output from the workflow.
        steps_completed: Number of steps completed so far.
        steps_total: Total steps in the workflow.
        execution_time_ms: Total execution time in milliseconds.
        error_message: Error details if execution failed.
        chat_message_id: Optional link to the chat message that triggered this.
        custom_workflow_id: FK to custom_workflows — links execution to saved workflow.
        idempotency_key: Client-provided dedup key for at-most-once execution.
        partial_results: Data from completed steps when workflow fails mid-execution.
        checkpoint_state: Serialized state for resume-from-checkpoint (future).
        definition_snapshot: Frozen YAML definition at execution start.
    """

    __tablename__ = "workflow_executions"

    workflow_name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    vertical: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    input_query: Mapped[str] = mapped_column(Text, nullable=False)
    document_ids: Mapped[Optional[list]] = mapped_column(JSON, default=list)
    result_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    structured_data: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    steps_completed: Mapped[int] = mapped_column(Integer, default=0)
    steps_total: Mapped[int] = mapped_column(Integer, default=0)
    execution_time_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    chat_message_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    custom_workflow_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("custom_workflows.id", ondelete="SET NULL"),
        nullable=True, index=True,
    )
    idempotency_key: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, index=True
    )
    partial_results: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    checkpoint_state: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    definition_snapshot: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    __table_args__ = (
        Index("ix_workflow_executions_org_status", "org_id", "status"),
        Index("ix_workflow_executions_org_vertical", "org_id", "vertical"),
    )

    def __init__(self, **kwargs):
        """Initialize with Python-level defaults for non-nullable integer fields."""
        kwargs.setdefault("steps_completed", 0)
        kwargs.setdefault("steps_total", 0)
        kwargs.setdefault("is_deleted", False)
        super().__init__(**kwargs)


class WorkflowQuotaUsage(TenantBaseModel):
    """Monthly workflow execution count per organization.

    Used to enforce tier-based workflow execution quotas.
    One row per (org_id, month_year) combination.

    Attributes:
        month_year: Month in "YYYY-MM" format (e.g., "2026-02").
        execution_count: Number of workflow executions this month.
    """

    __tablename__ = "workflow_quota_usage"

    month_year: Mapped[str] = mapped_column(String(7), nullable=False)
    execution_count: Mapped[int] = mapped_column(Integer, default=0)

    __table_args__ = (
        UniqueConstraint("org_id", "month_year", name="uq_workflow_quota_org_month"),
    )

    def __init__(self, **kwargs):
        """Initialize with Python-level defaults for non-nullable integer fields."""
        kwargs.setdefault("execution_count", 0)
        kwargs.setdefault("is_deleted", False)
        super().__init__(**kwargs)


class CustomWorkflow(TenantBaseModel):
    """User-created workflow definition from the visual builder.

    Stores the full JSON workflow definition (matching WorkflowDefinition
    schema) that the GraphCompiler can compile into a LangGraph StateGraph.
    Scoped per organization — names must be unique within an org.

    Attributes:
        name: Unique workflow name within the org (1-100 chars, snake_case).
        vertical: Content vertical — free-text, any industry (see platform.config.verticals).
        description: Human-readable description of the workflow.
        definition: Full JSON workflow definition (steps, rag_config, etc.).
        is_published: Whether the workflow is visible to other org members.
    """

    __tablename__ = "custom_workflows"

    name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    vertical: Mapped[str] = mapped_column(String(50), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True, default="")
    definition: Mapped[dict] = mapped_column(JSON, nullable=False)
    is_published: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    __table_args__ = (
        Index("ix_custom_workflows_org_name", "org_id", "name"),
        Index("ix_custom_workflows_org_vertical", "org_id", "vertical"),
    )

    def __init__(self, **kwargs):
        """Initialize with Python-level defaults."""
        kwargs.setdefault("is_deleted", False)
        kwargs.setdefault("is_published", False)
        kwargs.setdefault("description", "")
        super().__init__(**kwargs)


class ExecutionShare(TenantBaseModel):
    """Shareable link for a workflow execution result.

    Token-based public access to completed workflow results.
    Anyone with the token can view the result without authentication.

    Attributes:
        share_token: Unique URL-safe token (32 chars, 192-bit entropy).
        execution_id: FK to the workflow execution being shared.
        expires_at: Optional expiry timestamp (None = never expires).
        access_count: Number of times the shared link has been accessed.
        is_active: Whether the share is active (False = revoked).
    """

    __tablename__ = "execution_shares"

    share_token: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True
    )
    execution_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("workflow_executions.id", ondelete="CASCADE"),
        nullable=False,
    )
    expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    access_count: Mapped[int] = mapped_column(Integer, default=0)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)

    # Gallery fields — opt-in public listing for /gallery page
    is_gallery_listed: Mapped[bool] = mapped_column(Boolean, default=False)
    gallery_title: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    creator_display_name: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    __table_args__ = (
        Index("ix_execution_shares_execution", "execution_id"),
        Index("ix_execution_shares_org", "org_id"),
        Index("ix_shares_gallery", "is_gallery_listed", "is_active", "is_deleted"),
    )

    def __init__(self, **kwargs):
        """Initialize with Python-level defaults."""
        kwargs.setdefault("access_count", 0)
        kwargs.setdefault("is_active", True)
        kwargs.setdefault("is_deleted", False)
        kwargs.setdefault("is_gallery_listed", False)
        super().__init__(**kwargs)
