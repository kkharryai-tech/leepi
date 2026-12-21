"""
Integration tests for notification repository.
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4

from app.integrations.notifications.models import (
    Notification,
    NotificationType,
    NotificationPriority,
)
from app.integrations.notifications.repository import NotificationRepository
from app.platform.utils.pagination import PaginationParams


class TestNotificationRepositoryCreate:
    """Tests for creating notifications."""

    @pytest.mark.asyncio
    async def test_create_notification(self, db_session, sample_user_id):
        """Test creating a notification."""
        repo = NotificationRepository(db_session)
        notification = Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.WELCOME.value,
            title="Welcome!",
            message="Welcome to Leepi.ai",
            data={"org_name": "Test Org"},
        )

        result = await repo.create(notification)

        assert result.id is not None
        assert result.user_id == sample_user_id
        assert result.is_read is False

    @pytest.mark.asyncio
    async def test_create_bulk_notifications(self, db_session):
        """Test creating multiple notifications."""
        repo = NotificationRepository(db_session)
        user_ids = [str(uuid4()) for _ in range(3)]
        notifications = [
            Notification(
                id=str(uuid4()),
                user_id=uid,
                type=NotificationType.TEAM_CREATED.value,
                title="New Team",
                message="Team created",
                data={},
            )
            for uid in user_ids
        ]

        result = await repo.create_bulk(notifications)

        assert len(result) == 3
        for n in result:
            assert n.id is not None


class TestNotificationRepositoryRead:
    """Tests for reading notifications."""

    @pytest.mark.asyncio
    async def test_get_by_id(self, db_session, sample_user_id):
        """Test getting notification by ID."""
        repo = NotificationRepository(db_session)
        notification = Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.WELCOME.value,
            title="Test",
            message="Test",
            data={},
        )
        await repo.create(notification)

        result = await repo.get_by_id(notification.id)

        assert result is not None
        assert result.id == notification.id

    @pytest.mark.asyncio
    async def test_get_by_id_not_found(self, db_session):
        """Test getting non-existent notification."""
        repo = NotificationRepository(db_session)

        result = await repo.get_by_id("non-existent-id")

        assert result is None

    @pytest.mark.asyncio
    async def test_get_by_id_and_user(self, db_session, sample_user_id):
        """Test getting notification by ID for specific user."""
        repo = NotificationRepository(db_session)
        notification = Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.WELCOME.value,
            title="Test",
            message="Test",
            data={},
        )
        await repo.create(notification)

        result = await repo.get_by_id_and_user(notification.id, sample_user_id)

        assert result is not None
        assert result.user_id == sample_user_id

    @pytest.mark.asyncio
    async def test_get_by_id_and_user_wrong_user(self, db_session, sample_user_id):
        """Test getting notification with wrong user ID."""
        repo = NotificationRepository(db_session)
        notification = Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.WELCOME.value,
            title="Test",
            message="Test",
            data={},
        )
        await repo.create(notification)

        result = await repo.get_by_id_and_user(notification.id, str(uuid4()))

        assert result is None

    @pytest.mark.asyncio
    async def test_list_by_user(self, db_session, sample_user_id):
        """Test listing notifications for a user."""
        repo = NotificationRepository(db_session)

        # Create notifications
        for i in range(5):
            notification = Notification(
                id=str(uuid4()),
                user_id=sample_user_id,
                type=NotificationType.WELCOME.value,
                title=f"Test {i}",
                message="Test",
                data={},
            )
            await repo.create(notification)

        pagination = PaginationParams(page=1, per_page=10)
        notifications, total = await repo.list_by_user(sample_user_id, pagination)

        assert len(notifications) == 5
        assert total == 5

    @pytest.mark.asyncio
    async def test_list_by_user_with_pagination(self, db_session, sample_user_id):
        """Test listing notifications with pagination."""
        repo = NotificationRepository(db_session)

        for i in range(10):
            notification = Notification(
                id=str(uuid4()),
                user_id=sample_user_id,
                type=NotificationType.WELCOME.value,
                title=f"Test {i}",
                message="Test",
                data={},
            )
            await repo.create(notification)

        pagination = PaginationParams(page=1, per_page=5)
        notifications, total = await repo.list_by_user(sample_user_id, pagination)

        assert len(notifications) == 5
        assert total == 10

    @pytest.mark.asyncio
    async def test_list_by_user_filter_unread(self, db_session, sample_user_id):
        """Test listing only unread notifications."""
        repo = NotificationRepository(db_session)

        # Create read and unread notifications
        for i in range(3):
            notification = Notification(
                id=str(uuid4()),
                user_id=sample_user_id,
                type=NotificationType.WELCOME.value,
                title=f"Unread {i}",
                message="Test",
                data={},
                is_read=False,
            )
            await repo.create(notification)

        for i in range(2):
            notification = Notification(
                id=str(uuid4()),
                user_id=sample_user_id,
                type=NotificationType.WELCOME.value,
                title=f"Read {i}",
                message="Test",
                data={},
                is_read=True,
                read_at=datetime.utcnow(),
            )
            await repo.create(notification)

        pagination = PaginationParams(page=1, per_page=10)
        notifications, total = await repo.list_by_user(
            sample_user_id, pagination, is_read=False
        )

        assert len(notifications) == 3
        assert total == 3

    @pytest.mark.asyncio
    async def test_list_excludes_expired(self, db_session, sample_user_id):
        """Test that expired notifications are excluded."""
        repo = NotificationRepository(db_session)

        # Create non-expired notification
        valid = Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.WELCOME.value,
            title="Valid",
            message="Test",
            data={},
            expires_at=datetime.utcnow() + timedelta(days=1),
        )
        await repo.create(valid)

        # Create expired notification
        expired = Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.NUDGE_INVITE_TEAM.value,
            title="Expired",
            message="Test",
            data={},
            expires_at=datetime.utcnow() - timedelta(days=1),
        )
        await repo.create(expired)

        pagination = PaginationParams(page=1, per_page=10)
        notifications, total = await repo.list_by_user(sample_user_id, pagination)

        assert total == 1
        assert notifications[0].title == "Valid"


class TestNotificationRepositoryCount:
    """Tests for counting notifications."""

    @pytest.mark.asyncio
    async def test_count_unread(self, db_session, sample_user_id):
        """Test counting unread notifications."""
        repo = NotificationRepository(db_session)

        for i in range(5):
            notification = Notification(
                id=str(uuid4()),
                user_id=sample_user_id,
                type=NotificationType.WELCOME.value,
                title=f"Test {i}",
                message="Test",
                data={},
                is_read=i < 2,  # 2 read, 3 unread
            )
            await repo.create(notification)

        count = await repo.count_unread(sample_user_id)

        assert count == 3

    @pytest.mark.asyncio
    async def test_count_unread_by_type(self, db_session, sample_user_id):
        """Test counting unread notifications by type."""
        repo = NotificationRepository(db_session)

        types = [
            NotificationType.WELCOME,
            NotificationType.WELCOME,
            NotificationType.INVITATION_RECEIVED,
            NotificationType.MEMBER_ADDED,
            NotificationType.MEMBER_ADDED,
            NotificationType.MEMBER_ADDED,
        ]

        for i, t in enumerate(types):
            notification = Notification(
                id=str(uuid4()),
                user_id=sample_user_id,
                type=t.value,
                title=f"Test {i}",
                message="Test",
                data={},
                is_read=False,
            )
            await repo.create(notification)

        counts = await repo.count_unread_by_type(sample_user_id)

        assert counts[NotificationType.WELCOME.value] == 2
        assert counts[NotificationType.INVITATION_RECEIVED.value] == 1
        assert counts[NotificationType.MEMBER_ADDED.value] == 3


class TestNotificationRepositoryUpdate:
    """Tests for updating notifications."""

    @pytest.mark.asyncio
    async def test_mark_as_read(self, db_session, sample_user_id):
        """Test marking notification as read."""
        repo = NotificationRepository(db_session)
        notification = Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.WELCOME.value,
            title="Test",
            message="Test",
            data={},
            is_read=False,
        )
        await repo.create(notification)

        result = await repo.mark_as_read(notification)

        assert result.is_read is True
        assert result.read_at is not None

    @pytest.mark.asyncio
    async def test_mark_many_as_read(self, db_session, sample_user_id):
        """Test marking multiple notifications as read."""
        repo = NotificationRepository(db_session)
        notification_ids = []

        for i in range(5):
            notification = Notification(
                id=str(uuid4()),
                user_id=sample_user_id,
                type=NotificationType.WELCOME.value,
                title=f"Test {i}",
                message="Test",
                data={},
                is_read=False,
            )
            await repo.create(notification)
            notification_ids.append(notification.id)

        # Mark first 3 as read
        count = await repo.mark_many_as_read(sample_user_id, notification_ids[:3])

        assert count == 3

        # Verify
        unread_count = await repo.count_unread(sample_user_id)
        assert unread_count == 2

    @pytest.mark.asyncio
    async def test_mark_all_as_read(self, db_session, sample_user_id):
        """Test marking all notifications as read."""
        repo = NotificationRepository(db_session)

        for i in range(5):
            notification = Notification(
                id=str(uuid4()),
                user_id=sample_user_id,
                type=NotificationType.WELCOME.value,
                title=f"Test {i}",
                message="Test",
                data={},
                is_read=False,
            )
            await repo.create(notification)

        count = await repo.mark_all_as_read(sample_user_id)

        assert count == 5

        # Verify all read
        unread_count = await repo.count_unread(sample_user_id)
        assert unread_count == 0


class TestNotificationRepositoryDelete:
    """Tests for deleting notifications."""

    @pytest.mark.asyncio
    async def test_soft_delete(self, db_session, sample_user_id):
        """Test soft deleting a notification."""
        repo = NotificationRepository(db_session)
        notification = Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.WELCOME.value,
            title="Test",
            message="Test",
            data={},
        )
        await repo.create(notification)

        result = await repo.soft_delete(notification)

        assert result.is_deleted is True
        assert result.deleted_at is not None

        # Should not appear in list
        pagination = PaginationParams(page=1, per_page=10)
        notifications, total = await repo.list_by_user(sample_user_id, pagination)
        assert total == 0

    @pytest.mark.asyncio
    async def test_soft_delete_many(self, db_session, sample_user_id):
        """Test soft deleting multiple notifications."""
        repo = NotificationRepository(db_session)
        notification_ids = []

        for i in range(5):
            notification = Notification(
                id=str(uuid4()),
                user_id=sample_user_id,
                type=NotificationType.WELCOME.value,
                title=f"Test {i}",
                message="Test",
                data={},
            )
            await repo.create(notification)
            notification_ids.append(notification.id)

        count = await repo.soft_delete_many(sample_user_id, notification_ids[:3])

        assert count == 3

        # Verify remaining
        pagination = PaginationParams(page=1, per_page=10)
        notifications, total = await repo.list_by_user(sample_user_id, pagination)
        assert total == 2

    @pytest.mark.asyncio
    async def test_delete_expired(self, db_session, sample_user_id):
        """Test deleting expired notifications."""
        repo = NotificationRepository(db_session)

        # Create expired notification
        expired = Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.NUDGE_INVITE_TEAM.value,
            title="Expired",
            message="Test",
            data={},
            expires_at=datetime.utcnow() - timedelta(days=1),
        )
        await repo.create(expired)

        # Create valid notification
        valid = Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.WELCOME.value,
            title="Valid",
            message="Test",
            data={},
            expires_at=datetime.utcnow() + timedelta(days=1),
        )
        await repo.create(valid)

        count = await repo.delete_expired()

        assert count == 1


class TestNotificationRepositoryDeduplication:
    """Tests for notification deduplication."""

    @pytest.mark.asyncio
    async def test_exists_recent_no_match(self, db_session, sample_user_id):
        """Test exists_recent when no recent notification exists."""
        repo = NotificationRepository(db_session)

        result = await repo.exists_recent(
            user_id=sample_user_id,
            notification_type=NotificationType.NUDGE_INVITE_TEAM.value,
            within_minutes=60,
        )

        assert result is False

    @pytest.mark.asyncio
    async def test_exists_recent_with_match(self, db_session, sample_user_id):
        """Test exists_recent when recent notification exists."""
        repo = NotificationRepository(db_session)

        notification = Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.NUDGE_INVITE_TEAM.value,
            title="Test",
            message="Test",
            data={},
        )
        await repo.create(notification)

        result = await repo.exists_recent(
            user_id=sample_user_id,
            notification_type=NotificationType.NUDGE_INVITE_TEAM.value,
            within_minutes=60,
        )

        assert result is True

    @pytest.mark.asyncio
    async def test_exists_recent_with_group_key(self, db_session, sample_user_id):
        """Test exists_recent with group key filter."""
        repo = NotificationRepository(db_session)

        notification = Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.NUDGE_INVITE_TEAM.value,
            title="Test",
            message="Test",
            data={},
            group_key="nudge:invite:org-123",
        )
        await repo.create(notification)

        # Should find with matching group key
        result = await repo.exists_recent(
            user_id=sample_user_id,
            notification_type=NotificationType.NUDGE_INVITE_TEAM.value,
            group_key="nudge:invite:org-123",
            within_minutes=60,
        )
        assert result is True

        # Should not find with different group key
        result = await repo.exists_recent(
            user_id=sample_user_id,
            notification_type=NotificationType.NUDGE_INVITE_TEAM.value,
            group_key="nudge:invite:org-456",
            within_minutes=60,
        )
        assert result is False

    @pytest.mark.asyncio
    async def test_get_by_group_key(self, db_session, sample_user_id):
        """Test getting notification by group key."""
        repo = NotificationRepository(db_session)

        notification = Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.INVITATION_RECEIVED.value,
            title="Invitation",
            message="Test",
            data={},
            group_key="invitation:org-123",
        )
        await repo.create(notification)

        result = await repo.get_by_group_key(
            user_id=sample_user_id,
            group_key="invitation:org-123",
        )

        assert result is not None
        assert result.group_key == "invitation:org-123"
