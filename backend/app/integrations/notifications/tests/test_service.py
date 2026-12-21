"""
Unit tests for notification service.
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4
from unittest.mock import AsyncMock

from app.integrations.notifications.models import (
    Notification,
    NotificationType,
    NotificationPriority,
)
from app.integrations.notifications.service import NotificationService
from app.platform.exceptions import NotFoundError
from app.platform.utils.pagination import PaginationParams


class TestNotificationServiceCreate:
    """Tests for notification creation."""

    @pytest.mark.asyncio
    async def test_create_notification(self, notification_service, mock_notification_repo, sample_user_id):
        """Test creating a notification."""
        mock_notification_repo.create.return_value = Notification(
            id="test-id",
            user_id=sample_user_id,
            type=NotificationType.WELCOME.value,
            title="Welcome!",
            message="Welcome to Leepi.ai",
            data={},
            priority=NotificationPriority.NORMAL.value,
        )

        result = await notification_service.create_notification(
            user_id=sample_user_id,
            notification_type=NotificationType.WELCOME,
            title="Welcome!",
            message="Welcome to Leepi.ai",
        )

        assert result is not None
        assert result.title == "Welcome!"
        mock_notification_repo.create.assert_called_once()

    @pytest.mark.asyncio
    async def test_create_notification_with_all_options(
        self, notification_service, mock_notification_repo, sample_user_id
    ):
        """Test creating a notification with all options."""
        expires = datetime.utcnow() + timedelta(days=7)
        mock_notification_repo.create.return_value = Notification(
            id="test-id",
            user_id=sample_user_id,
            type=NotificationType.INVITATION_RECEIVED.value,
            title="Invitation",
            message="You're invited",
            data={"org_name": "Test Org"},
            priority=NotificationPriority.HIGH.value,
            action_url="/invite",
            group_key="invite:123",
            expires_at=expires,
        )

        result = await notification_service.create_notification(
            user_id=sample_user_id,
            notification_type=NotificationType.INVITATION_RECEIVED,
            title="Invitation",
            message="You're invited",
            data={"org_name": "Test Org"},
            priority=NotificationPriority.HIGH,
            action_url="/invite",
            group_key="invite:123",
            expires_at=expires,
        )

        assert result.priority == NotificationPriority.HIGH.value
        assert result.action_url == "/invite"
        assert result.group_key == "invite:123"

    @pytest.mark.asyncio
    async def test_create_notification_deduplication(
        self, notification_service, mock_notification_repo, sample_user_id
    ):
        """Test notification deduplication."""
        mock_notification_repo.exists_recent.return_value = True

        result = await notification_service.create_notification(
            user_id=sample_user_id,
            notification_type=NotificationType.NUDGE_INVITE_TEAM,
            title="Invite Team",
            message="Add team members",
            dedupe_minutes=60,
        )

        assert result is None
        mock_notification_repo.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_create_notifications_for_users(
        self, notification_service, mock_notification_repo
    ):
        """Test creating notifications for multiple users."""
        user_ids = [str(uuid4()) for _ in range(3)]

        mock_notification_repo.create_bulk.return_value = [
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

        result = await notification_service.create_notifications_for_users(
            user_ids=user_ids,
            notification_type=NotificationType.TEAM_CREATED,
            title="New Team",
            message="Team created",
        )

        assert len(result) == 3
        mock_notification_repo.create_bulk.assert_called_once()

    @pytest.mark.asyncio
    async def test_create_notifications_excludes_actor(
        self, notification_service, mock_notification_repo
    ):
        """Test that actor is excluded from bulk notifications."""
        actor_id = str(uuid4())
        other_users = [str(uuid4()) for _ in range(2)]
        user_ids = [actor_id] + other_users

        mock_notification_repo.create_bulk.return_value = [
            Notification(
                id=str(uuid4()),
                user_id=uid,
                type=NotificationType.TEAM_CREATED.value,
                title="New Team",
                message="Team created",
                data={},
            )
            for uid in other_users
        ]

        result = await notification_service.create_notifications_for_users(
            user_ids=user_ids,
            notification_type=NotificationType.TEAM_CREATED,
            title="New Team",
            message="Team created",
            exclude_user_id=actor_id,
        )

        # Should only create for 2 users, excluding the actor
        call_args = mock_notification_repo.create_bulk.call_args[0][0]
        assert len(call_args) == 2
        assert all(n.user_id != actor_id for n in call_args)


class TestNotificationServiceRead:
    """Tests for reading notifications."""

    @pytest.mark.asyncio
    async def test_get_notification(
        self, notification_service, mock_notification_repo, sample_notification
    ):
        """Test getting a notification by ID."""
        mock_notification_repo.get_by_id_and_user.return_value = sample_notification

        result = await notification_service.get_notification(
            notification_id=sample_notification.id,
            user_id=sample_notification.user_id,
        )

        assert result.id == sample_notification.id
        mock_notification_repo.get_by_id_and_user.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_notification_not_found(
        self, notification_service, mock_notification_repo, sample_user_id
    ):
        """Test getting a non-existent notification."""
        mock_notification_repo.get_by_id_and_user.return_value = None

        with pytest.raises(NotFoundError):
            await notification_service.get_notification(
                notification_id="non-existent",
                user_id=sample_user_id,
            )

    @pytest.mark.asyncio
    async def test_list_notifications(
        self, notification_service, mock_notification_repo, sample_notifications, sample_user_id
    ):
        """Test listing notifications."""
        mock_notification_repo.list_by_user.return_value = (sample_notifications, 3)
        pagination = PaginationParams(page=1, per_page=20)

        notifications, total = await notification_service.list_notifications(
            user_id=sample_user_id,
            pagination=pagination,
        )

        assert len(notifications) == 3
        assert total == 3

    @pytest.mark.asyncio
    async def test_list_notifications_filtered_by_read_status(
        self, notification_service, mock_notification_repo, sample_user_id
    ):
        """Test listing unread notifications only."""
        mock_notification_repo.list_by_user.return_value = ([], 0)
        pagination = PaginationParams(page=1, per_page=20)

        await notification_service.list_notifications(
            user_id=sample_user_id,
            pagination=pagination,
            is_read=False,
        )

        mock_notification_repo.list_by_user.assert_called_with(
            user_id=sample_user_id,
            pagination=pagination,
            is_read=False,
            notification_type=None,
        )

    @pytest.mark.asyncio
    async def test_get_unread_count(
        self, notification_service, mock_notification_repo, sample_user_id
    ):
        """Test getting unread count."""
        mock_notification_repo.count_unread.return_value = 5
        mock_notification_repo.count_unread_by_type.return_value = {
            "welcome": 1,
            "invitation_received": 4,
        }

        result = await notification_service.get_unread_count(sample_user_id)

        assert result.unread_count == 5
        assert result.by_type == {"welcome": 1, "invitation_received": 4}


class TestNotificationServiceUpdate:
    """Tests for updating notifications."""

    @pytest.mark.asyncio
    async def test_mark_as_read(
        self, notification_service, mock_notification_repo, sample_unread_notification
    ):
        """Test marking a notification as read."""
        mock_notification_repo.get_by_id_and_user.return_value = sample_unread_notification
        sample_unread_notification.is_read = True
        sample_unread_notification.read_at = datetime.utcnow()
        mock_notification_repo.mark_as_read.return_value = sample_unread_notification

        result = await notification_service.mark_as_read(
            notification_id=sample_unread_notification.id,
            user_id=sample_unread_notification.user_id,
        )

        assert result.is_read is True
        mock_notification_repo.mark_as_read.assert_called_once()

    @pytest.mark.asyncio
    async def test_mark_as_read_already_read(
        self, notification_service, mock_notification_repo, sample_read_notification
    ):
        """Test marking already read notification."""
        mock_notification_repo.get_by_id_and_user.return_value = sample_read_notification

        result = await notification_service.mark_as_read(
            notification_id=sample_read_notification.id,
            user_id=sample_read_notification.user_id,
        )

        # Should not call mark_as_read since already read
        mock_notification_repo.mark_as_read.assert_not_called()
        assert result.is_read is True

    @pytest.mark.asyncio
    async def test_mark_as_read_not_found(
        self, notification_service, mock_notification_repo, sample_user_id
    ):
        """Test marking non-existent notification."""
        mock_notification_repo.get_by_id_and_user.return_value = None

        with pytest.raises(NotFoundError):
            await notification_service.mark_as_read(
                notification_id="non-existent",
                user_id=sample_user_id,
            )

    @pytest.mark.asyncio
    async def test_mark_many_as_read(
        self, notification_service, mock_notification_repo, sample_user_id
    ):
        """Test marking multiple notifications as read."""
        notification_ids = [str(uuid4()) for _ in range(3)]
        mock_notification_repo.mark_many_as_read.return_value = 3

        result = await notification_service.mark_many_as_read(
            user_id=sample_user_id,
            notification_ids=notification_ids,
        )

        assert result == 3
        mock_notification_repo.mark_many_as_read.assert_called_once()

    @pytest.mark.asyncio
    async def test_mark_all_as_read(
        self, notification_service, mock_notification_repo, sample_user_id
    ):
        """Test marking all notifications as read."""
        mock_notification_repo.mark_all_as_read.return_value = 10

        result = await notification_service.mark_all_as_read(sample_user_id)

        assert result == 10
        mock_notification_repo.mark_all_as_read.assert_called_once_with(sample_user_id)


class TestNotificationServiceDelete:
    """Tests for deleting notifications."""

    @pytest.mark.asyncio
    async def test_delete_notification(
        self, notification_service, mock_notification_repo, sample_notification
    ):
        """Test deleting a notification."""
        mock_notification_repo.get_by_id_and_user.return_value = sample_notification

        await notification_service.delete_notification(
            notification_id=sample_notification.id,
            user_id=sample_notification.user_id,
        )

        mock_notification_repo.soft_delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_notification_not_found(
        self, notification_service, mock_notification_repo, sample_user_id
    ):
        """Test deleting non-existent notification."""
        mock_notification_repo.get_by_id_and_user.return_value = None

        with pytest.raises(NotFoundError):
            await notification_service.delete_notification(
                notification_id="non-existent",
                user_id=sample_user_id,
            )

    @pytest.mark.asyncio
    async def test_cleanup_expired(self, notification_service, mock_notification_repo):
        """Test cleaning up expired notifications."""
        mock_notification_repo.delete_expired.return_value = 5

        result = await notification_service.cleanup_expired()

        assert result == 5
        mock_notification_repo.delete_expired.assert_called_once()


class TestNotificationServiceConvenienceMethods:
    """Tests for convenience notification methods."""

    @pytest.mark.asyncio
    async def test_notify_invitation_sent(
        self, notification_service, mock_notification_repo
    ):
        """Test sending invitation sent notification."""
        inviter_id = str(uuid4())
        mock_notification_repo.exists_recent.return_value = False
        mock_notification_repo.create.return_value = Notification(
            id=str(uuid4()),
            user_id=inviter_id,
            type=NotificationType.INVITATION_SENT.value,
            title="Invitation Sent",
            message="Test",
            data={},
        )

        result = await notification_service.notify_invitation_sent(
            inviter_id=inviter_id,
            org_id=str(uuid4()),
            org_name="Test Org",
            invitee_email="test@example.com",
            role="member",
        )

        assert result is not None
        mock_notification_repo.create.assert_called_once()

    @pytest.mark.asyncio
    async def test_notify_welcome(
        self, notification_service, mock_notification_repo, sample_user_id
    ):
        """Test sending welcome notification."""
        mock_notification_repo.create.return_value = Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.MEMBER_ADDED.value,
            title="Welcome!",
            message="Test",
            data={},
        )

        result = await notification_service.notify_welcome(
            user_id=sample_user_id,
            org_id=str(uuid4()),
            org_name="Test Org",
        )

        assert result is not None
        assert "welcome" in result.title.lower() or result.type == NotificationType.MEMBER_ADDED.value

    @pytest.mark.asyncio
    async def test_notify_role_changed(
        self, notification_service, mock_notification_repo, sample_user_id
    ):
        """Test sending role changed notification."""
        mock_notification_repo.create.return_value = Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.MEMBER_ROLE_CHANGED.value,
            title="Role Updated",
            message="Test",
            data={},
        )

        result = await notification_service.notify_role_changed(
            user_id=sample_user_id,
            org_id=str(uuid4()),
            org_name="Test Org",
            old_role="member",
            new_role="admin",
        )

        assert result is not None

    @pytest.mark.asyncio
    async def test_notify_ownership_transferred(
        self, notification_service, mock_notification_repo
    ):
        """Test sending ownership transfer notifications."""
        old_owner_id = str(uuid4())
        new_owner_id = str(uuid4())

        mock_notification_repo.create.side_effect = [
            Notification(
                id=str(uuid4()),
                user_id=old_owner_id,
                type=NotificationType.OWNERSHIP_TRANSFERRED.value,
                title="Ownership Transferred",
                message="Test",
                data={},
            ),
            Notification(
                id=str(uuid4()),
                user_id=new_owner_id,
                type=NotificationType.OWNERSHIP_RECEIVED.value,
                title="You're Now the Owner",
                message="Test",
                data={},
            ),
        ]

        old_notification, new_notification = await notification_service.notify_ownership_transferred(
            old_owner_id=old_owner_id,
            new_owner_id=new_owner_id,
            org_id=str(uuid4()),
            org_name="Test Org",
        )

        assert old_notification is not None
        assert new_notification is not None
        assert mock_notification_repo.create.call_count == 2


class TestNotificationServiceNudges:
    """Tests for nudge notifications."""

    @pytest.mark.asyncio
    async def test_send_nudge_invite_team(
        self, notification_service, mock_notification_repo, sample_user_id
    ):
        """Test sending invite team nudge."""
        mock_notification_repo.exists_recent.return_value = False
        mock_notification_repo.create.return_value = Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.NUDGE_INVITE_TEAM.value,
            title="Invite Your Team",
            message="Test",
            data={},
        )

        result = await notification_service.send_nudge_invite_team(
            user_id=sample_user_id,
            org_id=str(uuid4()),
            org_name="Test Org",
        )

        assert result is not None
        assert result.type == NotificationType.NUDGE_INVITE_TEAM.value

    @pytest.mark.asyncio
    async def test_send_nudge_complete_profile(
        self, notification_service, mock_notification_repo, sample_user_id
    ):
        """Test sending complete profile nudge."""
        mock_notification_repo.exists_recent.return_value = False
        mock_notification_repo.create.return_value = Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.NUDGE_COMPLETE_PROFILE.value,
            title="Complete Your Profile",
            message="Test",
            data={},
        )

        result = await notification_service.send_nudge_complete_profile(
            user_id=sample_user_id,
        )

        assert result is not None

    @pytest.mark.asyncio
    async def test_send_nudge_upgrade_plan(
        self, notification_service, mock_notification_repo, sample_user_id
    ):
        """Test sending upgrade plan nudge."""
        mock_notification_repo.exists_recent.return_value = False
        mock_notification_repo.create.return_value = Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.NUDGE_UPGRADE_PLAN.value,
            title="Approaching Member Limit",
            message="Test",
            data={},
        )

        result = await notification_service.send_nudge_upgrade_plan(
            user_id=sample_user_id,
            org_id=str(uuid4()),
            org_name="Test Org",
            current_count=8,
            limit=10,
        )

        assert result is not None
