"""
SQLAlchemy models for the logging module.

Models:
- LogRecord: Individual log entries from backend, database, and frontend
"""

from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy import DateTime, Index, Integer, String, Text, JSON
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.sql import func

from app.platform.database.base_model import BaseModel


class LogLevel:
    """Log level constants."""
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class LogSource:
    """Log source constants."""
    BACKEND = "backend"
    DATABASE = "database"
    FRONTEND = "frontend"


class LogRecord(BaseModel):
    """
    Log record model.

    Captures logs from all sources: backend pipeline errors, database
    query issues, and frontend errors/logs.

    Attributes:
        org_id: Organization that owns this log (nullable for system logs)
        user_id: User who triggered the log (nullable)
        source: Source of the log (backend, database, frontend)
        level: Log level (debug, info, warning, error, critical)
        log_type: Specific type (rag_failure, slow_query, react_error, etc.)
        message: Log message
        stack_trace: Optional stack trace
        metadata_json: Additional context as JSON
        correlation_id: For tracing across services
        logged_at: When the log was created
    """

    __tablename__ = "log_records"

    # Organization scope (nullable for system-wide logs)
    org_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        nullable=True,
    )
    user_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        nullable=True,
        index=True,
    )

    # Log classification
    source: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )
    level: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )
    log_type: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
    )

    # Content
    message: Mapped[str] = mapped_column(Text, nullable=False)
    stack_trace: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Context
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(
        JSON, default=dict, nullable=False
    )
    correlation_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        nullable=True,
        index=True,
    )

    # Timestamp
    logged_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=func.now(),
    )

    __table_args__ = (
        Index("idx_log_records_org_time", "org_id", "logged_at"),
        Index("idx_log_records_source_level", "source", "level", "logged_at"),
        Index("idx_log_records_type_time", "log_type", "logged_at"),
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API responses."""
        return {
            "id": self.id,
            "org_id": self.org_id,
            "user_id": self.user_id,
            "source": self.source,
            "level": self.level,
            "log_type": self.log_type,
            "message": self.message,
            "stack_trace": self.stack_trace,
            "metadata": self.metadata_json,
            "correlation_id": self.correlation_id,
            "logged_at": self.logged_at.isoformat() if self.logged_at else None,
        }
