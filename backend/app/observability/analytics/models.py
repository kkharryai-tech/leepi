"""
SQLAlchemy models for the analytics module.

Models:
- UsageEvent: Raw usage events for tracking
- UsageAggregate: Pre-computed usage aggregates
- CostBreakdown: Detailed cost breakdown
- UserEngagement: User engagement metrics
- DashboardSnapshot: Cached dashboard data
"""

from datetime import date, datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    BigInteger,
    Date,
    DateTime,
    Float,
    Index,
    Integer,
    JSON,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.sql import func

from app.platform.database.base_model import BaseModel


class EventType:
    """Event type constants for usage tracking."""

    DOCUMENT_UPLOADED = "document_uploaded"
    DOCUMENT_PROCESSED = "document_processed"
    QUERY_EXECUTED = "query_executed"
    CHAT_MESSAGE = "chat_message"
    SEARCH_EXECUTED = "search_executed"
    EXPORT_REQUESTED = "export_requested"
    FEEDBACK_SUBMITTED = "feedback_submitted"


class PeriodType:
    """Period type constants for aggregation."""

    HOURLY = "hourly"
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"


class UsageEvent(BaseModel):
    """
    Raw usage event model.

    Captures individual usage events for tracking and analytics.
    Events are later aggregated for efficient querying.

    Attributes:
        organization_id: Organization that owns this event
        user_id: User who triggered the event (nullable for system events)
        event_type: Type of event (document_uploaded, query_executed, etc.)
        resource_type: Type of resource involved (document, chat, search)
        resource_id: ID of the resource involved
        tokens_used: Number of tokens used (for LLM operations)
        storage_bytes: Storage change in bytes
        duration_ms: Operation duration in milliseconds
        estimated_cost_usd: Estimated cost of the operation
        metadata_json: Additional event-specific data
        event_timestamp: When the event occurred
    """

    __tablename__ = "usage_events"

    # Organization and user
    organization_id: Mapped[str] = mapped_column(
        String(36),
        nullable=False,
    )
    user_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        nullable=True,
    )

    # Event info
    event_type: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    # Resource
    resource_type: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    resource_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)

    # Metrics
    tokens_used: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    storage_bytes: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    duration_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Cost
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    # Context
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    # Timestamp with precision
    event_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=func.now(),
    )

    __table_args__ = (
        Index("idx_usage_events_org_time", "organization_id", "event_timestamp"),
        Index("idx_usage_events_type_time", "event_type", "event_timestamp"),
        Index("idx_usage_events_user", "user_id", "event_timestamp"),
    )


class UsageAggregate(BaseModel):
    """
    Pre-computed usage aggregates model.

    Stores aggregated usage data for efficient dashboard queries.
    Aggregates are computed hourly, daily, weekly, and monthly.

    Attributes:
        organization_id: Organization for this aggregate
        period_type: Aggregation period (hourly, daily, weekly, monthly)
        period_start: Start of the aggregation period
        period_end: End of the aggregation period
        document_uploads: Number of documents uploaded
        documents_processed: Number of documents processed
        queries_executed: Number of queries executed
        chat_messages: Number of chat messages sent
        searches_executed: Number of searches executed
        total_tokens_used: Total tokens consumed
        embedding_tokens: Tokens used for embeddings
        completion_tokens: Tokens used for completions
        storage_added_bytes: Storage added in bytes
        storage_removed_bytes: Storage removed in bytes
        avg_query_latency_ms: Average query latency
        avg_search_latency_ms: Average search latency
        p95_query_latency_ms: 95th percentile query latency
        total_cost_usd: Total cost for the period
        llm_cost_usd: LLM costs
        embedding_cost_usd: Embedding costs
        storage_cost_usd: Storage costs
        active_users: Count of active users
        unique_users: List of unique user IDs
    """

    __tablename__ = "usage_aggregates"

    organization_id: Mapped[str] = mapped_column(
        String(36),
        nullable=False,
    )

    # Time bucket
    period_type: Mapped[str] = mapped_column(String(20), nullable=False)
    period_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    period_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    # Counts
    document_uploads: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    documents_processed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    queries_executed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    chat_messages: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    searches_executed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    # Tokens
    total_tokens_used: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    embedding_tokens: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    completion_tokens: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)

    # Storage
    storage_added_bytes: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    storage_removed_bytes: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)

    # Performance
    avg_query_latency_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_search_latency_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    p95_query_latency_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Cost
    total_cost_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    llm_cost_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    embedding_cost_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    storage_cost_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    # Users
    active_users: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    unique_users: Mapped[List[Any]] = mapped_column(JSON, default=list, nullable=False)

    __table_args__ = (
        UniqueConstraint(
            "organization_id",
            "period_type",
            "period_start",
            name="uq_usage_aggregate",
        ),
    )


class CostBreakdown(BaseModel):
    """
    Detailed cost breakdown model.

    Provides granular cost information by model, feature, and user.

    Attributes:
        organization_id: Organization for this breakdown
        period_type: Aggregation period
        period_start: Start of the period
        costs_by_model: Cost breakdown by LLM model
        costs_by_feature: Cost breakdown by feature (rag, chat, search)
        costs_by_user: Cost breakdown by user (top users)
        tokens_by_model: Token usage by model
    """

    __tablename__ = "cost_breakdowns"

    organization_id: Mapped[str] = mapped_column(
        String(36),
        nullable=False,
    )

    # Time bucket
    period_type: Mapped[str] = mapped_column(String(20), nullable=False)
    period_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    # LLM costs by model
    costs_by_model: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    # {"gpt-4": 10.50, "gpt-3.5-turbo": 2.30, ...}

    # Costs by feature
    costs_by_feature: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    # {"rag": 8.00, "chat": 4.00, "search": 0.80, ...}

    # Costs by user (top users)
    costs_by_user: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    # Token breakdown
    tokens_by_model: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    __table_args__ = (
        UniqueConstraint(
            "organization_id",
            "period_type",
            "period_start",
            name="uq_cost_breakdown",
        ),
    )


class UserEngagement(BaseModel):
    """
    User engagement metrics model.

    Tracks daily engagement metrics per user.

    Attributes:
        organization_id: Organization for this engagement
        user_id: User being tracked
        date: Date of the engagement
        sessions: Number of sessions
        queries: Number of queries
        documents_uploaded: Number of documents uploaded
        chat_messages: Number of chat messages
        time_spent_seconds: Time spent in seconds
        engagement_score: Computed engagement score
    """

    __tablename__ = "user_engagements"

    organization_id: Mapped[str] = mapped_column(
        String(36),
        nullable=False,
    )
    user_id: Mapped[str] = mapped_column(
        String(36),
        nullable=False,
    )

    # Time bucket
    engagement_date: Mapped[date] = mapped_column(Date, nullable=False)

    # Activity
    sessions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    queries: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    documents_uploaded: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    chat_messages: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    time_spent_seconds: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    # Engagement score (computed)
    engagement_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    __table_args__ = (
        UniqueConstraint(
            "organization_id",
            "user_id",
            "engagement_date",
            name="uq_user_engagement",
        ),
        Index("idx_engagement_org_date", "organization_id", "engagement_date"),
    )


class DashboardSnapshot(BaseModel):
    """
    Cached dashboard data model.

    Stores pre-computed dashboard data for fast loading.

    Attributes:
        organization_id: Organization for this snapshot
        dashboard_type: Type of dashboard (overview, usage, cost, engagement)
        data: Snapshot data as JSON
        generated_at: When the snapshot was generated
        valid_until: When the snapshot expires
    """

    __tablename__ = "dashboard_snapshots"

    organization_id: Mapped[str] = mapped_column(
        String(36),
        nullable=False,
    )

    dashboard_type: Mapped[str] = mapped_column(String(50), nullable=False)

    # Snapshot data (JSON for flexibility)
    data: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)

    # Validity
    generated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=func.now(),
    )
    valid_until: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    __table_args__ = (
        UniqueConstraint(
            "organization_id",
            "dashboard_type",
            name="uq_dashboard_snapshot",
        ),
    )

    @property
    def is_valid(self) -> bool:
        """Check if the snapshot is still valid."""
        return datetime.utcnow() < self.valid_until
