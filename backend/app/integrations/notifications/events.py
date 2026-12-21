"""
Domain events for the notifications module.

These events are emitted when notification-related actions occur.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any

from app.platform.events.base import DomainEvent


@dataclass
class NotificationCreated(DomainEvent):
    """
    Emitted when a notification is created.

    Subscribers might use this to:
    - Send push notifications
    - Update real-time UI via WebSocket
    """
    notification_id: str = ""
    notification_type: str = ""
    title: str = ""
    priority: str = "normal"

    @property
    def event_type(self) -> str:
        return "notification.created"


@dataclass
class NotificationRead(DomainEvent):
    """
    Emitted when a notification is marked as read.

    Subscribers might use this to:
    - Update unread count in real-time
    """
    notification_id: str = ""

    @property
    def event_type(self) -> str:
        return "notification.read"


@dataclass
class NotificationDeleted(DomainEvent):
    """
    Emitted when a notification is deleted.
    """
    notification_id: str = ""

    @property
    def event_type(self) -> str:
        return "notification.deleted"


@dataclass
class EmailSent(DomainEvent):
    """
    Emitted when an email is sent.

    Used for tracking email delivery.
    """
    email_type: str = ""
    to_email: str = ""
    success: bool = True
    error_message: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "email.sent"


@dataclass
class NudgeSent(DomainEvent):
    """
    Emitted when a nudge notification is sent.

    Used for tracking nudge effectiveness.
    """
    nudge_type: str = ""
    target_user_id: str = ""

    @property
    def event_type(self) -> str:
        return "nudge.sent"
