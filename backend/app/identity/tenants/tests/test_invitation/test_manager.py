"""
Tests for invitation manager module.
"""

import pytest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock

from app.identity.tenants.invitation.manager import InvitationManager
from app.identity.tenants.models import Invitation, MembershipRole


class TestInvitationManager:
    """Tests for InvitationManager class."""

    @pytest.fixture
    def mock_repository(self):
        """Create mock repository."""
        repo = Mock()
        repo.create = AsyncMock()
        repo.get_by_id = AsyncMock()
        repo.get_by_token = AsyncMock()
        repo.get_by_email_and_org = AsyncMock(return_value=None)
        repo.update = AsyncMock()
        repo.delete = AsyncMock()
        repo.mark_accepted = AsyncMock()
        repo.token_exists = AsyncMock(return_value=False)
        repo.list_pending_by_org = AsyncMock()
        repo.list_by_email = AsyncMock(return_value=[])
        repo.count_pending = AsyncMock(return_value=5)
        repo.delete_expired = AsyncMock(return_value=3)
        return repo

    @pytest.fixture
    def manager(self, mock_repository):
        """Create manager with mock repository."""
        return InvitationManager(repository=mock_repository)

    @pytest.mark.asyncio
    async def test_create_invitation(self, manager, mock_repository):
        """Test creating an invitation."""
        mock_invitation = Mock(spec=Invitation)
        mock_repository.create.return_value = mock_invitation

        result = await manager.create_invitation(
            org_id="org-123",
            email="test@example.com",
            role=MembershipRole.MEMBER,
            invited_by_id="user-123",
        )

        assert result == mock_invitation
        mock_repository.create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_create_invitation_normalizes_email(self, manager, mock_repository):
        """Test that email is normalized."""
        mock_invitation = Mock(spec=Invitation)
        mock_repository.create.return_value = mock_invitation

        await manager.create_invitation(
            org_id="org-123",
            email="  TEST@EXAMPLE.COM  ",
            role=MembershipRole.MEMBER,
            invited_by_id="user-123",
        )

        created = mock_repository.create.call_args[0][0]
        assert created.email == "test@example.com"

    @pytest.mark.asyncio
    async def test_create_invitation_invalid_email(self, manager):
        """Test that invalid email raises error."""
        with pytest.raises(ValueError) as exc_info:
            await manager.create_invitation(
                org_id="org-123",
                email="not-an-email",
                role=MembershipRole.MEMBER,
                invited_by_id="user-123",
            )

        assert "Invalid email" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_create_invitation_rejects_duplicate(self, manager, mock_repository):
        """Test that duplicate invitation is rejected."""
        existing = Mock(spec=Invitation)
        existing.is_expired = False
        existing.is_accepted = False
        mock_repository.get_by_email_and_org.return_value = existing

        with pytest.raises(ValueError) as exc_info:
            await manager.create_invitation(
                org_id="org-123",
                email="test@example.com",
                role=MembershipRole.MEMBER,
                invited_by_id="user-123",
            )

        assert "already been sent" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_create_invitation_limits_expiry(self, manager, mock_repository):
        """Test that expiry is limited to max days."""
        mock_invitation = Mock(spec=Invitation)
        mock_repository.create.return_value = mock_invitation

        await manager.create_invitation(
            org_id="org-123",
            email="test@example.com",
            role=MembershipRole.MEMBER,
            invited_by_id="user-123",
            expires_in_days=100,  # Over max
        )

        created = mock_repository.create.call_args[0][0]
        max_expiry = datetime.now(timezone.utc) + timedelta(days=31)
        assert created.expires_at < max_expiry

    @pytest.mark.asyncio
    async def test_get_by_id(self, manager, mock_repository):
        """Test getting invitation by ID."""
        mock_invitation = Mock(spec=Invitation)
        mock_repository.get_by_id.return_value = mock_invitation

        result = await manager.get_by_id("inv-123")

        assert result == mock_invitation

    @pytest.mark.asyncio
    async def test_get_by_token(self, manager, mock_repository):
        """Test getting invitation by token."""
        mock_invitation = Mock(spec=Invitation)
        mock_repository.get_by_token.return_value = mock_invitation

        result = await manager.get_by_token("token-123")

        assert result == mock_invitation

    @pytest.mark.asyncio
    async def test_accept_invitation(self, manager, mock_repository):
        """Test accepting an invitation."""
        mock_invitation = Mock(spec=Invitation)
        mock_invitation.is_expired = False
        mock_invitation.is_accepted = False
        mock_repository.get_by_id.return_value = mock_invitation
        mock_repository.mark_accepted.return_value = mock_invitation

        result = await manager.accept("inv-123")

        assert result == mock_invitation
        mock_repository.mark_accepted.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_accept_expired_invitation(self, manager, mock_repository):
        """Test that accepting expired invitation raises error."""
        mock_invitation = Mock(spec=Invitation)
        mock_invitation.is_expired = True
        mock_invitation.is_accepted = False
        mock_repository.get_by_id.return_value = mock_invitation

        with pytest.raises(ValueError) as exc_info:
            await manager.accept("inv-123")

        assert "expired" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_accept_already_accepted(self, manager, mock_repository):
        """Test that accepting already accepted invitation raises error."""
        mock_invitation = Mock(spec=Invitation)
        mock_invitation.is_expired = False
        mock_invitation.is_accepted = True
        mock_repository.get_by_id.return_value = mock_invitation

        with pytest.raises(ValueError) as exc_info:
            await manager.accept("inv-123")

        assert "already been accepted" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_cancel_invitation(self, manager, mock_repository):
        """Test cancelling an invitation."""
        mock_invitation = Mock(spec=Invitation)
        mock_invitation.is_accepted = False
        mock_repository.get_by_id.return_value = mock_invitation

        result = await manager.cancel("inv-123")

        assert result is True
        mock_repository.delete.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_cancel_not_found(self, manager, mock_repository):
        """Test cancelling non-existent invitation."""
        mock_repository.get_by_id.return_value = None

        result = await manager.cancel("inv-123")

        assert result is False

    @pytest.mark.asyncio
    async def test_cancel_already_accepted(self, manager, mock_repository):
        """Test that cancelling accepted invitation raises error."""
        mock_invitation = Mock(spec=Invitation)
        mock_invitation.is_accepted = True
        mock_repository.get_by_id.return_value = mock_invitation

        with pytest.raises(ValueError) as exc_info:
            await manager.cancel("inv-123")

        assert "already accepted" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_list_pending(self, manager, mock_repository):
        """Test listing pending invitations."""
        from app.platform.utils.pagination import PaginationParams

        mock_invitations = [Mock(spec=Invitation), Mock(spec=Invitation)]
        mock_repository.list_pending_by_org.return_value = (mock_invitations, 2)

        pagination = PaginationParams(page=1, per_page=20)
        invitations, total = await manager.list_pending("org-123", pagination)

        assert invitations == mock_invitations
        assert total == 2

    @pytest.mark.asyncio
    async def test_resend_invitation(self, manager, mock_repository):
        """Test resending an invitation."""
        mock_invitation = Mock(spec=Invitation)
        mock_invitation.is_accepted = False
        mock_repository.get_by_id.return_value = mock_invitation
        mock_repository.update.return_value = mock_invitation

        result = await manager.resend("inv-123")

        assert result == mock_invitation
        mock_repository.update.assert_awaited_once()
        # Token should be updated
        assert mock_invitation.token is not None

    @pytest.mark.asyncio
    async def test_resend_already_accepted(self, manager, mock_repository):
        """Test that resending accepted invitation raises error."""
        mock_invitation = Mock(spec=Invitation)
        mock_invitation.is_accepted = True
        mock_repository.get_by_id.return_value = mock_invitation

        with pytest.raises(ValueError) as exc_info:
            await manager.resend("inv-123")

        assert "already accepted" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_cleanup_expired(self, manager, mock_repository):
        """Test cleaning up expired invitations."""
        result = await manager.cleanup_expired("org-123")

        assert result == 3
        mock_repository.delete_expired.assert_awaited_once_with("org-123")

    @pytest.mark.asyncio
    async def test_count_pending(self, manager, mock_repository):
        """Test counting pending invitations."""
        result = await manager.count_pending("org-123")

        assert result == 5

    @pytest.mark.asyncio
    async def test_validate_token_valid(self, manager, mock_repository):
        """Test validating a valid token."""
        mock_invitation = Mock(spec=Invitation)
        mock_invitation.is_expired = False
        mock_invitation.is_accepted = False
        mock_repository.get_by_token.return_value = mock_invitation

        is_valid, error, invitation = await manager.validate_token("token-123")

        assert is_valid is True
        assert error is None
        assert invitation == mock_invitation

    @pytest.mark.asyncio
    async def test_validate_token_not_found(self, manager, mock_repository):
        """Test validating non-existent token."""
        mock_repository.get_by_token.return_value = None

        is_valid, error, invitation = await manager.validate_token("token-123")

        assert is_valid is False
        assert "Invalid" in error
        assert invitation is None

    @pytest.mark.asyncio
    async def test_validate_token_expired(self, manager, mock_repository):
        """Test validating expired token."""
        mock_invitation = Mock(spec=Invitation)
        mock_invitation.is_expired = True
        mock_invitation.is_accepted = False
        mock_repository.get_by_token.return_value = mock_invitation

        is_valid, error, invitation = await manager.validate_token("token-123")

        assert is_valid is False
        assert "expired" in error.lower()
        assert invitation == mock_invitation

    @pytest.mark.asyncio
    async def test_validate_token_accepted(self, manager):
        """Test validating already accepted token."""
        mock_invitation = Mock(spec=Invitation)
        mock_invitation.is_expired = False
        mock_invitation.is_accepted = True
        manager.repository.get_by_token.return_value = mock_invitation

        is_valid, error, invitation = await manager.validate_token("token-123")

        assert is_valid is False
        assert "accepted" in error.lower()


class TestEmailValidation:
    """Tests for email validation in InvitationManager."""

    @pytest.fixture
    def manager(self):
        """Create manager with mock repository."""
        mock_repo = Mock()
        return InvitationManager(repository=mock_repo)

    def test_valid_email(self, manager):
        """Test valid email format."""
        assert manager._is_valid_email("test@example.com") is True
        assert manager._is_valid_email("user.name@domain.org") is True

    def test_invalid_email_no_at(self, manager):
        """Test invalid email without @."""
        assert manager._is_valid_email("testexample.com") is False

    def test_invalid_email_no_domain(self, manager):
        """Test invalid email without domain."""
        assert manager._is_valid_email("test@") is False

    def test_invalid_email_no_local(self, manager):
        """Test invalid email without local part."""
        assert manager._is_valid_email("@example.com") is False

    def test_invalid_email_no_tld(self, manager):
        """Test invalid email without TLD."""
        assert manager._is_valid_email("test@example") is False

    def test_invalid_email_empty(self, manager):
        """Test empty email."""
        assert manager._is_valid_email("") is False
        assert manager._is_valid_email(None) is False
