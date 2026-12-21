"""
SQLAlchemy models for the audit module.

Provides audit log model for tracking all significant actions.
"""

from datetime import datetime
from typing import Optional, Dict, Any
from uuid import uuid4

from sqlalchemy import (
    String,
    DateTime,
    Text,
    Index,
    JSON,
)
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.sql import func

from app.platform.database.connection import Base


class AuditLog(Base):
    """
    Audit log model for tracking all significant actions.

    Captures who did what, when, where, and what changed.
    This is append-only - audit logs should never be modified or deleted.

    Attributes:
        id: Unique identifier (UUID)
        org_id: Organization context
        user_id: User who performed the action
        action: Action performed (e.g., "document.created", "member.invited")
        resource_type: Type of resource (e.g., "document", "user", "organization")
        resource_id: ID of the affected resource
        old_values: State before the action (for updates)
        new_values: State after the action
        ip_address: IP address of the request
        user_agent: User agent string
        request_id: Correlation ID for request tracing
        endpoint: API endpoint called
        method: HTTP method
        status_code: Response status code
        timestamp: When the action occurred
        extra_data: Additional context
    """

    __tablename__ = "audit_logs"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    org_id: Mapped[str] = mapped_column(
        String(36),
        nullable=False,
    )
    user_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        nullable=True,  # Can be null for system actions
    )
    action: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )
    resource_type: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )
    resource_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        nullable=True,
    )
    old_values: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        JSON,
        nullable=True,
    )
    new_values: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        JSON,
        nullable=True,
    )
    ip_address: Mapped[Optional[str]] = mapped_column(
        String(45),  # IPv6 max length
        nullable=True,
        index=True,
    )
    user_agent: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )
    request_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        nullable=True,
        index=True,
    )
    endpoint: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
    )
    method: Mapped[Optional[str]] = mapped_column(
        String(10),
        nullable=True,
    )
    status_code: Mapped[Optional[str]] = mapped_column(
        String(3),
        nullable=True,
    )
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    extra_data: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        JSON,
        nullable=True,
        default=dict,
    )

    __table_args__ = (
        # Composite indexes for common queries
        Index("ix_audit_logs_org_timestamp", "org_id", "timestamp"),
        Index("ix_audit_logs_org_action", "org_id", "action"),
        Index("ix_audit_logs_org_resource", "org_id", "resource_type", "resource_id"),
        Index("ix_audit_logs_org_user", "org_id", "user_id"),
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert audit log to dictionary."""
        return {
            "id": self.id,
            "org_id": self.org_id,
            "user_id": self.user_id,
            "action": self.action,
            "resource_type": self.resource_type,
            "resource_id": self.resource_id,
            "old_values": self.old_values,
            "new_values": self.new_values,
            "ip_address": self.ip_address,
            "user_agent": self.user_agent,
            "request_id": self.request_id,
            "endpoint": self.endpoint,
            "method": self.method,
            "status_code": self.status_code,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "extra_data": self.extra_data or {},
        }

    def to_csv_row(self) -> Dict[str, str]:
        """Convert audit log to CSV row (string values only)."""
        return {
            "id": self.id,
            "org_id": self.org_id,
            "user_id": self.user_id or "",
            "action": self.action,
            "resource_type": self.resource_type,
            "resource_id": self.resource_id or "",
            "ip_address": self.ip_address or "",
            "request_id": self.request_id or "",
            "endpoint": self.endpoint or "",
            "method": self.method or "",
            "status_code": self.status_code or "",
            "timestamp": self.timestamp.isoformat() if self.timestamp else "",
        }

    def __repr__(self) -> str:
        return (
            f"<AuditLog(id={self.id}, org_id={self.org_id}, "
            f"action={self.action}, resource={self.resource_type}:{self.resource_id})>"
        )
