"""
Repository layer for the notifications module.

Provides async data access for notification operations.

History:
    - Feb 2026: Migrated from sync .query() to async select() pattern.
                Fixed type annotations (Session → AsyncSession).
                Added comprehensive logging.
"""

from datetime import datetime, timedelta
from typing import List, Tuple, Optional, Dict

from sqlalchemy import select, func, or_, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.logging import get_logger
from app.integrations.notifications.models import Notification, NotificationType
from app.platform.utils.pagination import PaginationParams


# =============================================================================
# Module Logger
# =============================================================================

logger = get_logger(__name__)


# =============================================================================
# Repository Protocol Interface
# =============================================================================

class INotificationRepository:
    """Protocol defining the notification repository interface."""

    async def create(self, notification: Notification) -> Notification:
        """Create a new notification."""
        ...

    async def create_bulk(self, notifications: List[Notification]) -> List[Notification]:
        """Create multiple notifications."""
        ...

    async def get_by_id(self, notification_id: str) -> Optional[Notification]:
        """Get notification by ID."""
        ...

    async def get_by_id_and_user(
        self,
        notification_id: str,
        user_id: str,
    ) -> Optional[Notification]:
        """Get notification by ID for a specific user."""
        ...

    async def list_by_user(
        self,
        user_id: str,
        pagination: PaginationParams,
        is_read: Optional[bool] = None,
        notification_type: Optional[str] = None,
    ) -> Tuple[List[Notification], int]:
        """List notifications for a user."""
        ...

    async def count_unread(self, user_id: str) -> int:
        """Count unread notifications for a user."""
        ...

    async def count_unread_by_type(self, user_id: str) -> Dict[str, int]:
        """Count unread notifications by type for a user."""
        ...

    async def mark_as_read(self, notification: Notification) -> Notification:
        """Mark a notification as read."""
        ...

    async def mark_many_as_read(
        self,
        user_id: str,
        notification_ids: List[str],
    ) -> int:
        """Mark multiple notifications as read."""
        ...

    async def mark_all_as_read(self, user_id: str) -> int:
        """Mark all notifications as read for a user."""
        ...

    async def soft_delete(self, notification: Notification) -> Notification:
        """Soft delete a notification."""
        ...

    async def soft_delete_many(
        self,
        user_id: str,
        notification_ids: List[str],
    ) -> int:
        """Soft delete multiple notifications."""
        ...

    async def delete_expired(self) -> int:
        """Delete expired notifications."""
        ...

    async def get_by_group_key(
        self,
        user_id: str,
        group_key: str,
    ) -> Optional[Notification]:
        """Get notification by group key."""
        ...


# =============================================================================
# Repository Implementation
# =============================================================================

class NotificationRepository:
    """
    Repository for notification data access.

    Uses async/await pattern with SQLAlchemy 2.0 select() syntax.
    Provides CRUD operations and queries for notifications.
    """

    def __init__(self, db: AsyncSession):
        """Initialize the repository with an async database session."""
        self.db = db
        self._logger = get_logger(__name__)

    async def create(self, notification: Notification) -> Notification:
        """Create a new notification."""
        self._logger.debug(
            "Creating notification",
            user_id=notification.user_id,
            type=notification.type,
        )
        
        self.db.add(notification)
        await self.db.commit()
        await self.db.refresh(notification)
        
        self._logger.info(
            "Created notification",
            notification_id=notification.id,
        )
        return notification

    async def create_bulk(self, notifications: List[Notification]) -> List[Notification]:
        """Create multiple notifications."""
        self._logger.debug("Bulk creating notifications", count=len(notifications))
        
        for notification in notifications:
            self.db.add(notification)
        await self.db.commit()
        for notification in notifications:
            await self.db.refresh(notification)
        
        self._logger.info("Bulk created notifications", count=len(notifications))
        return notifications

    async def get_by_id(self, notification_id: str) -> Optional[Notification]:
        """Get notification by ID (excludes soft-deleted)."""
        self._logger.debug("Fetching notification", notification_id=notification_id)
        
        stmt = (
            select(Notification)
            .where(Notification.id == notification_id)
            .where(Notification.is_deleted == False)  # noqa: E712
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_id_and_user(
        self,
        notification_id: str,
        user_id: str,
    ) -> Optional[Notification]:
        """Get notification by ID for a specific user."""
        self._logger.debug(
            "Fetching notification for user",
            notification_id=notification_id,
            user_id=user_id,
        )
        
        stmt = (
            select(Notification)
            .where(Notification.id == notification_id)
            .where(Notification.user_id == user_id)
            .where(Notification.is_deleted == False)  # noqa: E712
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_user(
        self,
        user_id: str,
        pagination: PaginationParams,
        is_read: Optional[bool] = None,
        notification_type: Optional[str] = None,
    ) -> Tuple[List[Notification], int]:
        """List notifications for a user with filtering and pagination."""
        self._logger.debug(
            "Listing notifications for user",
            user_id=user_id,
            is_read=is_read,
            notification_type=notification_type,
        )
        
        # Base filters
        base_filters = [
            Notification.user_id == user_id,
            Notification.is_deleted == False,  # noqa: E712
            or_(
                Notification.expires_at.is_(None),
                Notification.expires_at > datetime.utcnow(),
            ),
        ]

        # Optional filters
        if is_read is not None:
            base_filters.append(Notification.is_read == is_read)

        if notification_type is not None:
            base_filters.append(Notification.type == notification_type)

        # Count query
        count_stmt = (
            select(func.count())
            .select_from(Notification)
            .where(*base_filters)
        )
        count_result = await self.db.execute(count_stmt)
        total = count_result.scalar() or 0

        # Data query with pagination
        stmt = (
            select(Notification)
            .where(*base_filters)
            .order_by(Notification.created_at.desc())
            .offset(pagination.offset)
            .limit(pagination.limit)
        )
        result = await self.db.execute(stmt)
        notifications = list(result.scalars().all())

        self._logger.debug("Listed notifications", count=len(notifications), total=total)
        return notifications, total

    async def count_unread(self, user_id: str) -> int:
        """Count unread notifications for a user."""
        self._logger.debug("Counting unread notifications", user_id=user_id)
        
        stmt = (
            select(func.count())
            .select_from(Notification)
            .where(
                Notification.user_id == user_id,
                Notification.is_read == False,  # noqa: E712
                Notification.is_deleted == False,  # noqa: E712
            )
            .where(
                or_(
                    Notification.expires_at.is_(None),
                    Notification.expires_at > datetime.utcnow(),
                )
            )
        )
        result = await self.db.execute(stmt)
        count = result.scalar() or 0
        
        self._logger.debug("Counted unread", count=count)
        return count

    async def count_unread_by_type(self, user_id: str) -> Dict[str, int]:
        """Count unread notifications by type for a user."""
        self._logger.debug("Counting unread by type", user_id=user_id)
        
        stmt = (
            select(Notification.type, func.count(Notification.id).label("count"))
            .where(
                Notification.user_id == user_id,
                Notification.is_read == False,  # noqa: E712
                Notification.is_deleted == False,  # noqa: E712
            )
            .where(
                or_(
                    Notification.expires_at.is_(None),
                    Notification.expires_at > datetime.utcnow(),
                )
            )
            .group_by(Notification.type)
        )
        result = await self.db.execute(stmt)
        return {row.type: row.count for row in result}

    async def mark_as_read(self, notification: Notification) -> Notification:
        """Mark a notification as read."""
        self._logger.debug("Marking notification as read", notification_id=notification.id)
        
        notification.mark_as_read()
        await self.db.commit()
        await self.db.refresh(notification)
        
        self._logger.info("Marked notification as read", notification_id=notification.id)
        return notification

    async def mark_many_as_read(
        self,
        user_id: str,
        notification_ids: List[str],
    ) -> int:
        """Mark multiple notifications as read using bulk update."""
        self._logger.debug(
            "Marking many as read",
            user_id=user_id,
            count=len(notification_ids),
        )
        
        stmt = (
            update(Notification)
            .where(
                Notification.id.in_(notification_ids),
                Notification.user_id == user_id,
                Notification.is_read == False,  # noqa: E712
                Notification.is_deleted == False,  # noqa: E712
            )
            .values(is_read=True, read_at=datetime.utcnow())
        )
        result = await self.db.execute(stmt)
        await self.db.commit()
        
        count = result.rowcount
        self._logger.info("Marked many as read", count=count)
        return count

    async def mark_all_as_read(self, user_id: str) -> int:
        """Mark all notifications as read for a user."""
        self._logger.debug("Marking all as read", user_id=user_id)
        
        stmt = (
            update(Notification)
            .where(
                Notification.user_id == user_id,
                Notification.is_read == False,  # noqa: E712
                Notification.is_deleted == False,  # noqa: E712
            )
            .values(is_read=True, read_at=datetime.utcnow())
        )
        result = await self.db.execute(stmt)
        await self.db.commit()
        
        count = result.rowcount
        self._logger.info("Marked all as read", count=count)
        return count

    async def soft_delete(self, notification: Notification) -> Notification:
        """Soft delete a notification."""
        self._logger.debug("Soft deleting notification", notification_id=notification.id)
        
        notification.soft_delete()
        await self.db.commit()
        await self.db.refresh(notification)
        
        self._logger.info("Soft deleted notification", notification_id=notification.id)
        return notification

    async def soft_delete_many(
        self,
        user_id: str,
        notification_ids: List[str],
    ) -> int:
        """Soft delete multiple notifications using bulk update."""
        self._logger.debug(
            "Soft deleting many",
            user_id=user_id,
            count=len(notification_ids),
        )
        
        stmt = (
            update(Notification)
            .where(
                Notification.id.in_(notification_ids),
                Notification.user_id == user_id,
                Notification.is_deleted == False,  # noqa: E712
            )
            .values(is_deleted=True, deleted_at=datetime.utcnow())
        )
        result = await self.db.execute(stmt)
        await self.db.commit()
        
        count = result.rowcount
        self._logger.info("Soft deleted many", count=count)
        return count

    async def delete_expired(self) -> int:
        """Delete (soft) expired notifications."""
        self._logger.debug("Deleting expired notifications")
        
        stmt = (
            update(Notification)
            .where(
                Notification.expires_at.isnot(None),
                Notification.expires_at < datetime.utcnow(),
                Notification.is_deleted == False,  # noqa: E712
            )
            .values(is_deleted=True, deleted_at=datetime.utcnow())
        )
        result = await self.db.execute(stmt)
        await self.db.commit()
        
        count = result.rowcount
        self._logger.info("Deleted expired notifications", count=count)
        return count

    async def get_by_group_key(
        self,
        user_id: str,
        group_key: str,
    ) -> Optional[Notification]:
        """Get most recent notification by group key."""
        self._logger.debug(
            "Fetching by group key",
            user_id=user_id,
            group_key=group_key,
        )
        
        stmt = (
            select(Notification)
            .where(
                Notification.user_id == user_id,
                Notification.group_key == group_key,
                Notification.is_deleted == False,  # noqa: E712
            )
            .order_by(Notification.created_at.desc())
            .limit(1)
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def exists_recent(
        self,
        user_id: str,
        notification_type: str,
        group_key: Optional[str] = None,
        within_minutes: int = 60,
    ) -> bool:
        """Check if a similar notification was sent recently."""
        self._logger.debug(
            "Checking recent notification",
            user_id=user_id,
            notification_type=notification_type,
            within_minutes=within_minutes,
        )
        
        cutoff = datetime.utcnow() - timedelta(minutes=within_minutes)

        filters = [
            Notification.user_id == user_id,
            Notification.type == notification_type,
            Notification.created_at >= cutoff,
            Notification.is_deleted == False,  # noqa: E712
        ]

        if group_key:
            filters.append(Notification.group_key == group_key)

        stmt = (
            select(func.count())
            .select_from(Notification)
            .where(*filters)
        )
        result = await self.db.execute(stmt)
        count = result.scalar() or 0
        
        return count > 0
