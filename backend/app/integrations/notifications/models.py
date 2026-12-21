"""
SQLAlchemy models for the notifications module.

Defines the Notification model for in-app notification storage.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSON
from sqlalchemy.orm import Mapped, mapped_column

try:
    from app.platform.database import Base
except ImportError:
    from sqlalchemy.orm import declarative_base
    Base = declarative_base()


class NotificationType(str, Enum):
    """Types of notifications."""

    # Invitation notifications
    INVITATION_SENT = "invitation_sent"
    INVITATION_RECEIVED = "invitation_received"
    INVITATION_ACCEPTED = "invitation_accepted"
    INVITATION_EXPIRED = "invitation_expired"

    # Member notifications
    MEMBER_ADDED = "member_added"
    MEMBER_REMOVED = "member_removed"
    MEMBER_ROLE_CHANGED = "role_changed"

    # Ownership notifications
    OWNERSHIP_TRANSFERRED = "ownership_transferred"
    OWNERSHIP_RECEIVED = "ownership_received"

    # Team notifications
    TEAM_CREATED = "team_created"
    TEAM_DELETED = "team_deleted"

    # Organization notifications
    ORGANIZATION_DELETED = "organization_deleted"

    # Folder sharing notifications
    FOLDER_SHARED = "folder_shared"
    FOLDER_ACCESS_CHANGED = "folder_access_changed"
    FOLDER_ACCESS_REVOKED = "folder_access_revoked"

    # Nudge notifications
    NUDGE_INVITE_TEAM = "nudge_invite_team"
    NUDGE_COMPLETE_PROFILE = "nudge_complete_profile"
    NUDGE_PENDING_INVITES = "nudge_pending_invites"
    NUDGE_UPGRADE_PLAN = "nudge_upgrade_plan"

    # System notifications
    WELCOME = "welcome"
    SYSTEM = "system"


class NotificationPriority(str, Enum):
    """Priority levels for notifications."""

    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


class Notification(Base):
    """
    In-app notification model.

    Stores notifications for users with support for different types,
    rich data payloads, and read status tracking.
    """

    __tablename__ = "notifications"

    # Primary key
    id: Mapped[str] = mapped_column(String(36), primary_key=True)

    # User association
    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Notification content
    type: Mapped[str] = mapped_column(String(50), nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)

    # Rich data payload (org_id, org_name, inviter_name, etc.)
    data: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    # Status
    is_read: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    read_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Priority and action
    priority: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default=NotificationPriority.NORMAL.value,
    )
    action_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)

    # Grouping (for notification batching)
    group_key: Mapped[Optional[str]] = mapped_column(String(100), nullable=True, index=True)

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=datetime.utcnow,
    )
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Soft delete
    is_deleted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    deleted_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Indexes for common queries
    __table_args__ = (
        Index("ix_notifications_user_unread", "user_id", "is_read", "is_deleted"),
        Index("ix_notifications_user_created", "user_id", "created_at"),
        Index("ix_notifications_type_created", "type", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<Notification(id={self.id}, user_id={self.user_id}, type={self.type})>"

    @property
    def type_enum(self) -> NotificationType:
        """Get the notification type as enum."""
        try:
            return NotificationType(self.type)
        except ValueError:
            return NotificationType.SYSTEM

    @property
    def priority_enum(self) -> NotificationPriority:
        """Get the priority as enum."""
        try:
            return NotificationPriority(self.priority)
        except ValueError:
            return NotificationPriority.NORMAL

    @property
    def is_expired(self) -> bool:
        """Check if the notification has expired."""
        if self.expires_at is None:
            return False
        return datetime.utcnow() > self.expires_at

    def mark_as_read(self) -> None:
        """Mark the notification as read."""
        if not self.is_read:
            self.is_read = True
            self.read_at = datetime.utcnow()

    def mark_as_unread(self) -> None:
        """Mark the notification as unread."""
        self.is_read = False
        self.read_at = None

    def soft_delete(self) -> None:
        """Soft delete the notification."""
        self.is_deleted = True
        self.deleted_at = datetime.utcnow()

    def to_dict(self) -> Dict[str, Any]:
        """Convert notification to dictionary."""
        return {
            "id": self.id,
            "user_id": self.user_id,
            "type": self.type,
            "title": self.title,
            "message": self.message,
            "data": self.data or {},
            "is_read": self.is_read,
            "read_at": self.read_at.isoformat() if self.read_at else None,
            "priority": self.priority,
            "action_url": self.action_url,
            "group_key": self.group_key,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
        }
