"""
Notifications module for Leepi.ai.

Provides in-app notifications, email delivery, and event-driven
notification dispatch for tenant-related events.
"""

from app.integrations.notifications.models import Notification, NotificationType
from app.integrations.notifications.schemas import (
    NotificationResponse,
    NotificationListResponse,
    UnreadCountResponse,
    MarkReadRequest,
)
from app.integrations.notifications.service import (
    NotificationService,
    INotificationService,
)
from app.integrations.notifications.repository import (
    NotificationRepository,
    INotificationRepository,
)
from app.integrations.notifications.router import router

__all__ = [
    # Models
    "Notification",
    "NotificationType",
    # Schemas
    "NotificationResponse",
    "NotificationListResponse",
    "UnreadCountResponse",
    "MarkReadRequest",
    # Service
    "NotificationService",
    "INotificationService",
    # Repository
    "NotificationRepository",
    "INotificationRepository",
    # Router
    "router",
]
