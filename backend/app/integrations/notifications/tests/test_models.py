"""
Unit tests for notification models.
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4

from app.integrations.notifications.models import (
    Notification,
    NotificationType,
    NotificationPriority,
)


class TestNotificationModel:
    """Tests for the Notification model."""

    def test_create_notification(self, sample_user_id):
        """Test creating a notification."""
        notification = Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.WELCOME.value,
            title="Welcome!",
            message="Welcome to Leepi.ai",
            data={"org_name": "Test Org"},
        )

        assert notification.id is not None
        assert notification.user_id == sample_user_id
        assert notification.type == NotificationType.WELCOME.value
        assert notification.title == "Welcome!"
        assert notification.message == "Welcome to Leepi.ai"
        assert notification.data == {"org_name": "Test Org"}
        assert notification.is_read is False
        assert notification.read_at is None
        assert notification.priority == NotificationPriority.NORMAL.value

    def test_type_enum_property(self):
        """Test type_enum property returns correct enum."""
        notification = Notification(
            id=str(uuid4()),
            user_id=str(uuid4()),
            type=NotificationType.INVITATION_RECEIVED.value,
            title="Test",
            message="Test",
        )

        assert notification.type_enum == NotificationType.INVITATION_RECEIVED

    def test_type_enum_property_unknown_type(self):
        """Test type_enum returns SYSTEM for unknown types."""
        notification = Notification(
            id=str(uuid4()),
            user_id=str(uuid4()),
            type="unknown_type",
            title="Test",
            message="Test",
        )

        assert notification.type_enum == NotificationType.SYSTEM

    def test_priority_enum_property(self):
        """Test priority_enum property returns correct enum."""
        notification = Notification(
            id=str(uuid4()),
            user_id=str(uuid4()),
            type=NotificationType.WELCOME.value,
            title="Test",
            message="Test",
            priority=NotificationPriority.HIGH.value,
        )

        assert notification.priority_enum == NotificationPriority.HIGH

    def test_priority_enum_property_unknown(self):
        """Test priority_enum returns NORMAL for unknown priorities."""
        notification = Notification(
            id=str(uuid4()),
            user_id=str(uuid4()),
            type=NotificationType.WELCOME.value,
            title="Test",
            message="Test",
            priority="unknown",
        )

        assert notification.priority_enum == NotificationPriority.NORMAL

    def test_is_expired_not_expired(self):
        """Test is_expired returns False when not expired."""
        notification = Notification(
            id=str(uuid4()),
            user_id=str(uuid4()),
            type=NotificationType.WELCOME.value,
            title="Test",
            message="Test",
            expires_at=datetime.utcnow() + timedelta(days=1),
        )

        assert notification.is_expired is False

    def test_is_expired_expired(self):
        """Test is_expired returns True when expired."""
        notification = Notification(
            id=str(uuid4()),
            user_id=str(uuid4()),
            type=NotificationType.WELCOME.value,
            title="Test",
            message="Test",
            expires_at=datetime.utcnow() - timedelta(days=1),
        )

        assert notification.is_expired is True

    def test_is_expired_no_expiry(self):
        """Test is_expired returns False when no expiry set."""
        notification = Notification(
            id=str(uuid4()),
            user_id=str(uuid4()),
            type=NotificationType.WELCOME.value,
            title="Test",
            message="Test",
            expires_at=None,
        )

        assert notification.is_expired is False

    def test_mark_as_read(self):
        """Test marking notification as read."""
        notification = Notification(
            id=str(uuid4()),
            user_id=str(uuid4()),
            type=NotificationType.WELCOME.value,
            title="Test",
            message="Test",
            is_read=False,
        )

        notification.mark_as_read()

        assert notification.is_read is True
        assert notification.read_at is not None
        assert isinstance(notification.read_at, datetime)

    def test_mark_as_read_already_read(self):
        """Test marking already read notification doesn't update read_at."""
        original_read_at = datetime.utcnow() - timedelta(hours=1)
        notification = Notification(
            id=str(uuid4()),
            user_id=str(uuid4()),
            type=NotificationType.WELCOME.value,
            title="Test",
            message="Test",
            is_read=True,
            read_at=original_read_at,
        )

        notification.mark_as_read()

        assert notification.is_read is True
        assert notification.read_at == original_read_at

    def test_mark_as_unread(self):
        """Test marking notification as unread."""
        notification = Notification(
            id=str(uuid4()),
            user_id=str(uuid4()),
            type=NotificationType.WELCOME.value,
            title="Test",
            message="Test",
            is_read=True,
            read_at=datetime.utcnow(),
        )

        notification.mark_as_unread()

        assert notification.is_read is False
        assert notification.read_at is None

    def test_soft_delete(self):
        """Test soft deleting notification."""
        notification = Notification(
            id=str(uuid4()),
            user_id=str(uuid4()),
            type=NotificationType.WELCOME.value,
            title="Test",
            message="Test",
        )

        notification.soft_delete()

        assert notification.is_deleted is True
        assert notification.deleted_at is not None

    def test_to_dict(self):
        """Test converting notification to dictionary."""
        notification = Notification(
            id="test-id",
            user_id="test-user",
            type=NotificationType.WELCOME.value,
            title="Test Title",
            message="Test Message",
            data={"key": "value"},
            priority=NotificationPriority.HIGH.value,
            action_url="/test",
            group_key="test-group",
        )
        notification.created_at = datetime(2024, 1, 1, 12, 0, 0)

        result = notification.to_dict()

        assert result["id"] == "test-id"
        assert result["user_id"] == "test-user"
        assert result["type"] == NotificationType.WELCOME.value
        assert result["title"] == "Test Title"
        assert result["message"] == "Test Message"
        assert result["data"] == {"key": "value"}
        assert result["is_read"] is False
        assert result["priority"] == NotificationPriority.HIGH.value
        assert result["action_url"] == "/test"
        assert result["group_key"] == "test-group"
        assert result["created_at"] == "2024-01-01T12:00:00"

    def test_repr(self, sample_user_id):
        """Test string representation."""
        notification = Notification(
            id="test-id",
            user_id=sample_user_id,
            type=NotificationType.WELCOME.value,
            title="Test",
            message="Test",
        )

        repr_str = repr(notification)

        assert "test-id" in repr_str
        assert sample_user_id in repr_str
        assert NotificationType.WELCOME.value in repr_str


class TestNotificationType:
    """Tests for NotificationType enum."""

    def test_all_types_have_values(self):
        """Test all notification types have string values."""
        for notification_type in NotificationType:
            assert isinstance(notification_type.value, str)
            assert len(notification_type.value) > 0

    def test_invitation_types(self):
        """Test invitation-related notification types exist."""
        assert NotificationType.INVITATION_SENT
        assert NotificationType.INVITATION_RECEIVED
        assert NotificationType.INVITATION_ACCEPTED
        assert NotificationType.INVITATION_EXPIRED

    def test_member_types(self):
        """Test member-related notification types exist."""
        assert NotificationType.MEMBER_ADDED
        assert NotificationType.MEMBER_REMOVED
        assert NotificationType.MEMBER_ROLE_CHANGED

    def test_nudge_types(self):
        """Test nudge notification types exist."""
        assert NotificationType.NUDGE_INVITE_TEAM
        assert NotificationType.NUDGE_COMPLETE_PROFILE
        assert NotificationType.NUDGE_PENDING_INVITES
        assert NotificationType.NUDGE_UPGRADE_PLAN


class TestNotificationPriority:
    """Tests for NotificationPriority enum."""

    def test_priority_values(self):
        """Test priority enum values."""
        assert NotificationPriority.LOW.value == "low"
        assert NotificationPriority.NORMAL.value == "normal"
        assert NotificationPriority.HIGH.value == "high"
        assert NotificationPriority.URGENT.value == "urgent"

    def test_all_priorities_have_values(self):
        """Test all priorities have string values."""
        for priority in NotificationPriority:
            assert isinstance(priority.value, str)
