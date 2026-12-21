"""
Tests for tenant event handlers.
"""

import pytest
from datetime import datetime
from uuid import uuid4
from unittest.mock import AsyncMock, MagicMock

from app.integrations.notifications.events.tenant_handlers import (
    TenantEventHandler,
    register_tenant_handlers,
)
from app.integrations.notifications.service import NotificationService
from app.integrations.notifications.email.service import EmailService
from app.integrations.notifications.models import Notification, NotificationType
from app.identity.tenants.events import (
    InvitationSent,
    InvitationAccepted,
    MemberAdded,
    MemberRemoved,
    MemberRoleChanged,
    OwnershipTransferred,
    TeamCreated,
    OrganizationDeleted,
)


@pytest.fixture
def mock_notification_service():
    """Create mock notification service."""
    service = AsyncMock(spec=NotificationService)
    service.notify_invitation_sent = AsyncMock(return_value=None)
    service.notify_member_joined = AsyncMock(return_value=[])
    service.notify_welcome = AsyncMock(return_value=None)
    service.notify_member_removed = AsyncMock(return_value=None)
    service.notify_role_changed = AsyncMock(return_value=None)
    service.notify_ownership_transferred = AsyncMock(return_value=(None, None))
    service.notify_team_created = AsyncMock(return_value=[])
    service.notify_organization_deleted = AsyncMock(return_value=[])
    return service


@pytest.fixture
def mock_email_service():
    """Create mock email service."""
    service = AsyncMock(spec=EmailService)
    service.send_invitation = AsyncMock(return_value=True)
    service.send_welcome = AsyncMock(return_value=True)
    service.send_member_removed = AsyncMock(return_value=True)
    service.send_role_changed = AsyncMock(return_value=True)
    service.send_ownership_transfer = AsyncMock(return_value=True)
    return service


@pytest.fixture
def event_handler(mock_notification_service, mock_email_service):
    """Create event handler with mocked dependencies."""
    async def get_user_email(user_id):
        return f"{user_id[:8]}@example.com"

    async def get_user_name(user_id):
        return f"User {user_id[:4]}"

    async def get_org_members(org_id):
        return [str(uuid4()) for _ in range(3)]

    async def get_org_admins(org_id):
        return [str(uuid4()) for _ in range(2)]

    return TenantEventHandler(
        notification_service=mock_notification_service,
        email_service=mock_email_service,
        get_user_email=get_user_email,
        get_user_name=get_user_name,
        get_org_members=get_org_members,
        get_org_admins=get_org_admins,
    )


class TestInvitationEventHandlers:
    """Tests for invitation event handlers."""

    @pytest.mark.asyncio
    async def test_handle_invitation_sent(
        self, event_handler, mock_notification_service, mock_email_service
    ):
        """Test handling InvitationSent event."""
        inviter_id = str(uuid4())
        event = InvitationSent(
            org_id=str(uuid4()),
            user_id=inviter_id,
            invitation_id=str(uuid4()),
            email="invitee@example.com",
            role="member",
            invited_by=inviter_id,
            expires_at="2024-12-31",
            metadata={"org_name": "Test Org", "token": "test-token"},
        )

        await event_handler.handle_invitation_sent(event)

        # Should send email
        mock_email_service.send_invitation.assert_called_once()
        call_kwargs = mock_email_service.send_invitation.call_args[1]
        assert call_kwargs["to_email"] == "invitee@example.com"
        assert call_kwargs["org_name"] == "Test Org"
        assert call_kwargs["role"] == "member"

        # Should create notification for inviter
        mock_notification_service.notify_invitation_sent.assert_called_once()

    @pytest.mark.asyncio
    async def test_handle_invitation_accepted(
        self, event_handler, mock_notification_service
    ):
        """Test handling InvitationAccepted event."""
        user_id = str(uuid4())
        event = InvitationAccepted(
            org_id=str(uuid4()),
            user_id=user_id,
            invitation_id=str(uuid4()),
            email="member@example.com",
            accepted_by_user_id=user_id,
            role="member",
            metadata={"org_name": "Test Org"},
        )

        await event_handler.handle_invitation_accepted(event)

        # Should notify admins
        mock_notification_service.notify_member_joined.assert_called_once()


class TestMemberEventHandlers:
    """Tests for member event handlers."""

    @pytest.mark.asyncio
    async def test_handle_member_added(
        self, event_handler, mock_notification_service, mock_email_service
    ):
        """Test handling MemberAdded event."""
        member_id = str(uuid4())
        event = MemberAdded(
            org_id=str(uuid4()),
            user_id=member_id,
            member_user_id=member_id,
            role="member",
            invited_by=str(uuid4()),
            via_invitation=True,
            metadata={"org_name": "Test Org"},
        )

        await event_handler.handle_member_added(event)

        # Should send welcome notification
        mock_notification_service.notify_welcome.assert_called_once()

        # Should send welcome email
        mock_email_service.send_welcome.assert_called_once()

    @pytest.mark.asyncio
    async def test_handle_member_removed(
        self, event_handler, mock_notification_service, mock_email_service
    ):
        """Test handling MemberRemoved event."""
        member_id = str(uuid4())
        event = MemberRemoved(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            member_user_id=member_id,
            removed_by=str(uuid4()),
            metadata={"org_name": "Test Org"},
        )

        await event_handler.handle_member_removed(event)

        # Should send notification
        mock_notification_service.notify_member_removed.assert_called_once()

        # Should send email
        mock_email_service.send_member_removed.assert_called_once()

    @pytest.mark.asyncio
    async def test_handle_member_role_changed(
        self, event_handler, mock_notification_service, mock_email_service
    ):
        """Test handling MemberRoleChanged event."""
        member_id = str(uuid4())
        event = MemberRoleChanged(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            member_user_id=member_id,
            old_role="member",
            new_role="admin",
            changed_by=str(uuid4()),
            metadata={"org_name": "Test Org"},
        )

        await event_handler.handle_member_role_changed(event)

        # Should send notification
        mock_notification_service.notify_role_changed.assert_called_once()
        call_kwargs = mock_notification_service.notify_role_changed.call_args[1]
        assert call_kwargs["old_role"] == "member"
        assert call_kwargs["new_role"] == "admin"

        # Should send email
        mock_email_service.send_role_changed.assert_called_once()


class TestOwnershipEventHandlers:
    """Tests for ownership event handlers."""

    @pytest.mark.asyncio
    async def test_handle_ownership_transferred(
        self, event_handler, mock_notification_service, mock_email_service
    ):
        """Test handling OwnershipTransferred event."""
        old_owner_id = str(uuid4())
        new_owner_id = str(uuid4())
        event = OwnershipTransferred(
            org_id=str(uuid4()),
            user_id=old_owner_id,
            old_owner_id=old_owner_id,
            new_owner_id=new_owner_id,
            transferred_by=old_owner_id,
            metadata={"org_name": "Test Org"},
        )

        await event_handler.handle_ownership_transferred(event)

        # Should send notifications to both
        mock_notification_service.notify_ownership_transferred.assert_called_once()

        # Should send emails to both
        assert mock_email_service.send_ownership_transfer.call_count == 2


class TestTeamEventHandlers:
    """Tests for team event handlers."""

    @pytest.mark.asyncio
    async def test_handle_team_created(
        self, event_handler, mock_notification_service
    ):
        """Test handling TeamCreated event."""
        creator_id = str(uuid4())
        event = TeamCreated(
            org_id=str(uuid4()),
            user_id=creator_id,
            team_id=str(uuid4()),
            name="Engineering",
            is_default=False,
            metadata={"org_name": "Test Org"},
        )

        await event_handler.handle_team_created(event)

        # Should notify org members
        mock_notification_service.notify_team_created.assert_called_once()

    @pytest.mark.asyncio
    async def test_handle_team_created_default_team(
        self, event_handler, mock_notification_service
    ):
        """Test that default team creation doesn't trigger notification."""
        event = TeamCreated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            team_id=str(uuid4()),
            name="General",
            is_default=True,
            metadata={"org_name": "Test Org"},
        )

        await event_handler.handle_team_created(event)

        # Should NOT notify for default team
        mock_notification_service.notify_team_created.assert_not_called()


class TestOrganizationEventHandlers:
    """Tests for organization event handlers."""

    @pytest.mark.asyncio
    async def test_handle_organization_deleted(
        self, event_handler, mock_notification_service
    ):
        """Test handling OrganizationDeleted event."""
        owner_id = str(uuid4())
        event = OrganizationDeleted(
            org_id=str(uuid4()),
            user_id=owner_id,
            name="Test Org",
            slug="test-org",
            deleted_by=owner_id,
            metadata={},
        )

        await event_handler.handle_organization_deleted(event)

        # Should notify all members
        mock_notification_service.notify_organization_deleted.assert_called_once()


class TestHandlerRegistration:
    """Tests for handler registration."""

    def test_register_tenant_handlers(
        self, mock_notification_service, mock_email_service
    ):
        """Test registering all tenant handlers."""
        handler = register_tenant_handlers(
            notification_service=mock_notification_service,
            email_service=mock_email_service,
        )

        assert handler is not None
        assert isinstance(handler, TenantEventHandler)


class TestDefaultCallbacks:
    """Tests for default callback implementations."""

    @pytest.mark.asyncio
    async def test_default_get_user_email(self, mock_notification_service, mock_email_service):
        """Test default get_user_email returns None."""
        handler = TenantEventHandler(
            notification_service=mock_notification_service,
            email_service=mock_email_service,
        )

        result = await handler._default_get_user_email(str(uuid4()))
        assert result is None

    @pytest.mark.asyncio
    async def test_default_get_user_name(self, mock_notification_service, mock_email_service):
        """Test default get_user_name returns None."""
        handler = TenantEventHandler(
            notification_service=mock_notification_service,
            email_service=mock_email_service,
        )

        result = await handler._default_get_user_name(str(uuid4()))
        assert result is None

    @pytest.mark.asyncio
    async def test_default_get_org_members(self, mock_notification_service, mock_email_service):
        """Test default get_org_members returns empty list."""
        handler = TenantEventHandler(
            notification_service=mock_notification_service,
            email_service=mock_email_service,
        )

        result = await handler._default_get_org_members(str(uuid4()))
        assert result == []

    @pytest.mark.asyncio
    async def test_default_get_org_admins(self, mock_notification_service, mock_email_service):
        """Test default get_org_admins returns empty list."""
        handler = TenantEventHandler(
            notification_service=mock_notification_service,
            email_service=mock_email_service,
        )

        result = await handler._default_get_org_admins(str(uuid4()))
        assert result == []
