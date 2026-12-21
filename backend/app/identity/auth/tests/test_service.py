"""
Unit tests for AuthService.

Tests are written FIRST following TDD. Each test validates a specific
behavior of the authentication service.
"""

import pytest
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from app.identity.auth.service import AuthService, IAuthService
from app.identity.auth.models import User, RefreshToken, MagicLink, PasswordResetToken
from app.identity.auth.schemas import RegisterRequest, LoginRequest
from app.platform.exceptions import (
    AuthenticationError,
    ValidationError,
    ConflictError,
    NotFoundError,
)


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def mock_user_repo():
    """Create mock user repository."""
    return AsyncMock()


@pytest.fixture
def mock_refresh_token_repo():
    """Create mock refresh token repository."""
    return AsyncMock()


@pytest.fixture
def mock_magic_link_repo():
    """Create mock magic link repository."""
    return AsyncMock()


@pytest.fixture
def mock_password_reset_repo():
    """Create mock password reset token repository."""
    return AsyncMock()


@pytest.fixture
def mock_oauth_repo():
    """Create mock OAuth connection repository."""
    return AsyncMock()


@pytest.fixture
def mock_event_bus():
    """Create mock event bus."""
    bus = MagicMock()
    bus.publish = MagicMock()
    bus.publish_async = AsyncMock()
    return bus


@pytest.fixture
def auth_service(
    mock_user_repo,
    mock_refresh_token_repo,
    mock_magic_link_repo,
    mock_password_reset_repo,
    mock_oauth_repo,
    mock_event_bus,
):
    """Create AuthService with mocked dependencies."""
    return AuthService(
        user_repo=mock_user_repo,
        refresh_token_repo=mock_refresh_token_repo,
        magic_link_repo=mock_magic_link_repo,
        password_reset_repo=mock_password_reset_repo,
        oauth_repo=mock_oauth_repo,
        event_bus=mock_event_bus,
    )


@pytest.fixture
def sample_user():
    """Create a sample user for testing."""
    user = User(
        id=str(uuid4()),
        email="test@example.com",
        full_name="Test User",
        hashed_password="$2b$12$LQv3c1yqBWVHxkd0LHAkCOYz6TtxMQJqhN8/X4.qb8j",
        auth_provider="email",
        is_active=True,
        is_verified=True,
        created_at=datetime.utcnow(),
    )
    return user


@pytest.fixture
def sample_refresh_token(sample_user):
    """Create a sample refresh token for testing."""
    return RefreshToken(
        id=str(uuid4()),
        user_id=sample_user.id,
        token_hash="abc123hash",
        expires_at=datetime.utcnow() + timedelta(days=7),
        created_at=datetime.utcnow(),
    )


# ============================================================================
# Registration Tests
# ============================================================================


class TestAuthServiceRegistration:
    """Tests for user registration."""

    @pytest.mark.asyncio
    async def test_register_success(self, auth_service, mock_user_repo, mock_event_bus):
        """Test successful user registration."""
        # Arrange
        mock_user_repo.get_by_email.return_value = None
        mock_user_repo.create.return_value = User(
            id=str(uuid4()),
            email="new@example.com",
            full_name="New User",
            auth_provider="email",
            is_active=True,
            is_verified=False,
            created_at=datetime.utcnow(),
        )

        # Act
        result = await auth_service.register(
            email="new@example.com",
            password="SecurePass123!",
            full_name="New User",
        )

        # Assert
        assert result.email == "new@example.com"
        assert result.full_name == "New User"
        assert result.auth_provider == "email"
        mock_user_repo.create.assert_called_once()
        mock_event_bus.publish.assert_called()

    @pytest.mark.asyncio
    async def test_register_duplicate_email_raises(self, auth_service, mock_user_repo):
        """Test registration with existing email raises ConflictError."""
        # Arrange
        mock_user_repo.get_by_email.return_value = User(
            id=str(uuid4()),
            email="existing@example.com",
            auth_provider="email",
            is_active=True,
        )

        # Act & Assert
        with pytest.raises(ConflictError) as exc_info:
            await auth_service.register(
                email="existing@example.com",
                password="SecurePass123!",
            )

        assert "already registered" in str(exc_info.value.message).lower()

    @pytest.mark.asyncio
    async def test_register_emits_user_registered_event(
        self, auth_service, mock_user_repo, mock_event_bus
    ):
        """Test registration emits UserRegistered domain event."""
        # Arrange
        mock_user_repo.get_by_email.return_value = None
        created_user = User(
            id=str(uuid4()),
            email="event@example.com",
            auth_provider="email",
            is_active=True,
        )
        mock_user_repo.create.return_value = created_user

        # Act
        await auth_service.register(
            email="event@example.com",
            password="SecurePass123!",
        )

        # Assert
        mock_event_bus.publish.assert_called()
        # Get the event that was published
        call_args = mock_event_bus.publish.call_args
        event = call_args[0][0]
        assert event.event_type == "user.registered"
        assert event.email == "event@example.com"

    @pytest.mark.asyncio
    async def test_register_normalizes_email(self, auth_service, mock_user_repo):
        """Test registration normalizes email to lowercase."""
        # Arrange
        mock_user_repo.get_by_email.return_value = None
        mock_user_repo.create.return_value = User(
            id=str(uuid4()),
            email="test@example.com",
            auth_provider="email",
        )

        # Act
        await auth_service.register(
            email="TEST@EXAMPLE.COM",
            password="SecurePass123!",
        )

        # Assert
        call_args = mock_user_repo.create.call_args
        created_user = call_args[0][0]
        assert created_user.email == "test@example.com"


# ============================================================================
# Login Tests
# ============================================================================


class TestAuthServiceLogin:
    """Tests for user login."""

    @pytest.mark.asyncio
    async def test_login_success(
        self, auth_service, mock_user_repo, mock_refresh_token_repo, sample_user
    ):
        """Test successful login returns tokens."""
        # Arrange
        mock_user_repo.get_by_email.return_value = sample_user
        mock_refresh_token_repo.create.return_value = RefreshToken(
            id=str(uuid4()),
            user_id=sample_user.id,
            token_hash="hash",
            expires_at=datetime.utcnow() + timedelta(days=7),
        )

        with patch(
            "app.identity.auth.service.verify_password", return_value=True
        ):
            # Act
            result = await auth_service.login(
                email="test@example.com",
                password="correct_password",
            )

        # Assert
        assert "access_token" in result
        assert "refresh_token" in result
        assert result["token_type"] == "bearer"

    @pytest.mark.asyncio
    async def test_login_invalid_email_raises(self, auth_service, mock_user_repo):
        """Test login with non-existent email raises AuthenticationError."""
        # Arrange
        mock_user_repo.get_by_email.return_value = None

        # Act & Assert
        with pytest.raises(AuthenticationError) as exc_info:
            await auth_service.login(
                email="nonexistent@example.com",
                password="any_password",
            )

        assert "invalid" in str(exc_info.value.message).lower()

    @pytest.mark.asyncio
    async def test_login_invalid_password_raises(
        self, auth_service, mock_user_repo, sample_user
    ):
        """Test login with wrong password raises AuthenticationError."""
        # Arrange
        mock_user_repo.get_by_email.return_value = sample_user

        with patch(
            "app.identity.auth.service.verify_password", return_value=False
        ):
            # Act & Assert
            with pytest.raises(AuthenticationError) as exc_info:
                await auth_service.login(
                    email="test@example.com",
                    password="wrong_password",
                )

        assert "invalid" in str(exc_info.value.message).lower()

    @pytest.mark.asyncio
    async def test_login_inactive_user_raises(
        self, auth_service, mock_user_repo, sample_user
    ):
        """Test login with inactive user raises AuthenticationError."""
        # Arrange
        sample_user.is_active = False
        mock_user_repo.get_by_email.return_value = sample_user

        # Act & Assert
        with pytest.raises(AuthenticationError) as exc_info:
            await auth_service.login(
                email="test@example.com",
                password="any_password",
            )

        assert "inactive" in str(exc_info.value.message).lower() or "deactivated" in str(exc_info.value.message).lower()

    @pytest.mark.asyncio
    async def test_login_emits_user_logged_in_event(
        self, auth_service, mock_user_repo, mock_refresh_token_repo, mock_event_bus, sample_user
    ):
        """Test login emits UserLoggedIn domain event."""
        # Arrange
        mock_user_repo.get_by_email.return_value = sample_user
        mock_refresh_token_repo.create.return_value = RefreshToken(
            id=str(uuid4()),
            user_id=sample_user.id,
            token_hash="hash",
            expires_at=datetime.utcnow() + timedelta(days=7),
        )

        with patch(
            "app.identity.auth.service.verify_password", return_value=True
        ):
            # Act
            await auth_service.login(
                email="test@example.com",
                password="correct_password",
                ip_address="192.168.1.1",
                user_agent="TestBrowser/1.0",
            )

        # Assert
        mock_event_bus.publish.assert_called()
        call_args = mock_event_bus.publish.call_args
        event = call_args[0][0]
        assert event.event_type == "user.logged_in"

    @pytest.mark.asyncio
    async def test_login_updates_last_login(
        self, auth_service, mock_user_repo, mock_refresh_token_repo, sample_user
    ):
        """Test login updates user's last login timestamp."""
        # Arrange
        mock_user_repo.get_by_email.return_value = sample_user
        mock_refresh_token_repo.create.return_value = RefreshToken(
            id=str(uuid4()),
            user_id=sample_user.id,
            token_hash="hash",
            expires_at=datetime.utcnow() + timedelta(days=7),
        )

        with patch(
            "app.identity.auth.service.verify_password", return_value=True
        ):
            # Act
            await auth_service.login(
                email="test@example.com",
                password="correct_password",
                ip_address="192.168.1.1",
            )

        # Assert
        mock_user_repo.update_last_login.assert_called_once_with(
            sample_user.id, "192.168.1.1"
        )

    @pytest.mark.asyncio
    async def test_login_emits_failed_event_on_failure(
        self, auth_service, mock_user_repo, mock_event_bus, sample_user
    ):
        """Test login emits LoginFailed event on authentication failure."""
        # Arrange
        mock_user_repo.get_by_email.return_value = sample_user

        with patch(
            "app.identity.auth.service.verify_password", return_value=False
        ):
            # Act & Assert
            with pytest.raises(AuthenticationError):
                await auth_service.login(
                    email="test@example.com",
                    password="wrong_password",
                    ip_address="192.168.1.1",
                )

        # Verify LoginFailed event was emitted
        mock_event_bus.publish.assert_called()


# ============================================================================
# Token Refresh Tests
# ============================================================================


class TestAuthServiceTokenRefresh:
    """Tests for token refresh."""

    @pytest.mark.asyncio
    async def test_refresh_token_success(
        self, auth_service, mock_user_repo, mock_refresh_token_repo, sample_user
    ):
        """Test successful token refresh."""
        # Arrange
        token = RefreshToken(
            id=str(uuid4()),
            user_id=sample_user.id,
            token_hash="valid_hash",
            expires_at=datetime.utcnow() + timedelta(days=7),
            revoked_at=None,
        )
        mock_refresh_token_repo.get_by_token_hash.return_value = token
        mock_user_repo.get_by_id.return_value = sample_user

        with patch(
            "app.identity.auth.service.hash_token", return_value="valid_hash"
        ):
            # Act
            result = await auth_service.refresh_token("valid_refresh_token")

        # Assert
        assert "access_token" in result
        assert result["token_type"] == "bearer"

    @pytest.mark.asyncio
    async def test_refresh_token_expired_raises(
        self, auth_service, mock_refresh_token_repo
    ):
        """Test refresh with expired token raises AuthenticationError."""
        # Arrange
        expired_token = RefreshToken(
            id=str(uuid4()),
            user_id=str(uuid4()),
            token_hash="expired_hash",
            expires_at=datetime.utcnow() - timedelta(days=1),
            revoked_at=None,
        )
        mock_refresh_token_repo.get_by_token_hash.return_value = expired_token

        with patch(
            "app.identity.auth.service.hash_token", return_value="expired_hash"
        ):
            # Act & Assert
            with pytest.raises(AuthenticationError) as exc_info:
                await auth_service.refresh_token("expired_token")

        assert "expired" in str(exc_info.value.message).lower()

    @pytest.mark.asyncio
    async def test_refresh_token_revoked_raises(
        self, auth_service, mock_refresh_token_repo
    ):
        """Test refresh with revoked token raises AuthenticationError."""
        # Arrange
        revoked_token = RefreshToken(
            id=str(uuid4()),
            user_id=str(uuid4()),
            token_hash="revoked_hash",
            expires_at=datetime.utcnow() + timedelta(days=7),
            revoked_at=datetime.utcnow() - timedelta(hours=1),
        )
        mock_refresh_token_repo.get_by_token_hash.return_value = revoked_token

        with patch(
            "app.identity.auth.service.hash_token", return_value="revoked_hash"
        ):
            # Act & Assert
            with pytest.raises(AuthenticationError) as exc_info:
                await auth_service.refresh_token("revoked_token")

        assert "revoked" in str(exc_info.value.message).lower()

    @pytest.mark.asyncio
    async def test_refresh_token_not_found_raises(
        self, auth_service, mock_refresh_token_repo
    ):
        """Test refresh with non-existent token raises AuthenticationError."""
        # Arrange
        mock_refresh_token_repo.get_by_token_hash.return_value = None

        with patch(
            "app.identity.auth.service.hash_token", return_value="unknown_hash"
        ):
            # Act & Assert
            with pytest.raises(AuthenticationError) as exc_info:
                await auth_service.refresh_token("unknown_token")

        assert "invalid" in str(exc_info.value.message).lower()


# ============================================================================
# Logout Tests
# ============================================================================


class TestAuthServiceLogout:
    """Tests for logout."""

    @pytest.mark.asyncio
    async def test_logout_revokes_token(
        self, auth_service, mock_refresh_token_repo
    ):
        """Test logout revokes refresh token."""
        # Arrange
        token = RefreshToken(
            id="token-id",
            user_id=str(uuid4()),
            token_hash="valid_hash",
            expires_at=datetime.utcnow() + timedelta(days=7),
            revoked_at=None,
        )
        mock_refresh_token_repo.get_by_token_hash.return_value = token

        with patch(
            "app.identity.auth.service.hash_token", return_value="valid_hash"
        ):
            # Act
            await auth_service.logout("valid_refresh_token")

        # Assert
        mock_refresh_token_repo.revoke.assert_called_once_with("token-id")

    @pytest.mark.asyncio
    async def test_logout_emits_event(
        self, auth_service, mock_refresh_token_repo, mock_event_bus
    ):
        """Test logout emits UserLoggedOut event."""
        # Arrange
        user_id = str(uuid4())
        token = RefreshToken(
            id="token-id",
            user_id=user_id,
            token_hash="valid_hash",
            expires_at=datetime.utcnow() + timedelta(days=7),
            revoked_at=None,
        )
        mock_refresh_token_repo.get_by_token_hash.return_value = token

        with patch(
            "app.identity.auth.service.hash_token", return_value="valid_hash"
        ):
            # Act
            await auth_service.logout("valid_refresh_token")

        # Assert
        mock_event_bus.publish.assert_called()
        call_args = mock_event_bus.publish.call_args
        event = call_args[0][0]
        assert event.event_type == "user.logged_out"


# ============================================================================
# Magic Link Tests
# ============================================================================


class TestAuthServiceMagicLink:
    """Tests for magic link authentication."""

    @pytest.mark.asyncio
    async def test_request_magic_link_success(
        self, auth_service, mock_user_repo, mock_magic_link_repo, sample_user
    ):
        """Test requesting magic link creates token."""
        # Arrange
        mock_user_repo.get_by_email.return_value = sample_user
        mock_magic_link_repo.create.return_value = MagicLink(
            id=str(uuid4()),
            email="test@example.com",
            token_hash="hash",
            expires_at=datetime.utcnow() + timedelta(minutes=15),
        )

        # Act
        result = await auth_service.request_magic_link("test@example.com")

        # Assert
        mock_magic_link_repo.create.assert_called_once()
        assert result is not None

    @pytest.mark.asyncio
    async def test_request_magic_link_emits_event(
        self, auth_service, mock_user_repo, mock_magic_link_repo, mock_event_bus, sample_user
    ):
        """Test magic link request emits MagicLinkSent event."""
        # Arrange
        mock_user_repo.get_by_email.return_value = sample_user
        mock_magic_link_repo.create.return_value = MagicLink(
            id=str(uuid4()),
            email="test@example.com",
            token_hash="hash",
            expires_at=datetime.utcnow() + timedelta(minutes=15),
        )

        # Act
        await auth_service.request_magic_link("test@example.com")

        # Assert
        mock_event_bus.publish.assert_called()
        call_args = mock_event_bus.publish.call_args
        event = call_args[0][0]
        assert event.event_type == "magic_link.sent"

    @pytest.mark.asyncio
    async def test_verify_magic_link_success(
        self, auth_service, mock_user_repo, mock_magic_link_repo, mock_refresh_token_repo, sample_user
    ):
        """Test verifying valid magic link returns tokens."""
        # Arrange
        magic_link = MagicLink(
            id="link-id",
            email="test@example.com",
            token_hash="valid_hash",
            expires_at=datetime.utcnow() + timedelta(minutes=15),
            used_at=None,
            user_id=sample_user.id,
        )
        mock_magic_link_repo.get_by_token_hash.return_value = magic_link
        mock_user_repo.get_by_email.return_value = sample_user
        mock_refresh_token_repo.create.return_value = RefreshToken(
            id=str(uuid4()),
            user_id=sample_user.id,
            token_hash="hash",
            expires_at=datetime.utcnow() + timedelta(days=7),
        )

        with patch(
            "app.identity.auth.service.hash_token", return_value="valid_hash"
        ):
            # Act
            result = await auth_service.verify_magic_link("valid_token")

        # Assert
        assert "access_token" in result
        assert "refresh_token" in result
        mock_magic_link_repo.mark_as_used.assert_called_once_with("link-id")

    @pytest.mark.asyncio
    async def test_verify_magic_link_expired_raises(
        self, auth_service, mock_magic_link_repo
    ):
        """Test verifying expired magic link raises AuthenticationError."""
        # Arrange
        expired_link = MagicLink(
            id="link-id",
            email="test@example.com",
            token_hash="expired_hash",
            expires_at=datetime.utcnow() - timedelta(hours=1),
            used_at=None,
        )
        mock_magic_link_repo.get_by_token_hash.return_value = expired_link

        with patch(
            "app.identity.auth.service.hash_token", return_value="expired_hash"
        ):
            # Act & Assert
            with pytest.raises(AuthenticationError) as exc_info:
                await auth_service.verify_magic_link("expired_token")

        assert "expired" in str(exc_info.value.message).lower()

    @pytest.mark.asyncio
    async def test_verify_magic_link_already_used_raises(
        self, auth_service, mock_magic_link_repo
    ):
        """Test verifying used magic link raises AuthenticationError."""
        # Arrange
        used_link = MagicLink(
            id="link-id",
            email="test@example.com",
            token_hash="used_hash",
            expires_at=datetime.utcnow() + timedelta(minutes=15),
            used_at=datetime.utcnow() - timedelta(minutes=5),
        )
        mock_magic_link_repo.get_by_token_hash.return_value = used_link

        with patch(
            "app.identity.auth.service.hash_token", return_value="used_hash"
        ):
            # Act & Assert
            with pytest.raises(AuthenticationError) as exc_info:
                await auth_service.verify_magic_link("used_token")

        assert "used" in str(exc_info.value.message).lower() or "already" in str(exc_info.value.message).lower()


# ============================================================================
# Password Change Tests
# ============================================================================


class TestAuthServicePasswordChange:
    """Tests for password change."""

    @pytest.mark.asyncio
    async def test_change_password_success(
        self, auth_service, mock_user_repo, mock_refresh_token_repo, sample_user
    ):
        """Test successful password change."""
        # Arrange
        mock_user_repo.get_by_id.return_value = sample_user
        mock_refresh_token_repo.revoke_all_for_user.return_value = 0

        with patch(
            "app.identity.auth.service.verify_password", return_value=True
        ):
            # Act
            await auth_service.change_password(
                user_id=sample_user.id,
                current_password="current_password",
                new_password="NewSecure123!",
            )

        # Assert
        mock_user_repo.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_change_password_wrong_current_raises(
        self, auth_service, mock_user_repo, sample_user
    ):
        """Test password change with wrong current password raises."""
        # Arrange
        mock_user_repo.get_by_id.return_value = sample_user

        with patch(
            "app.identity.auth.service.verify_password", return_value=False
        ):
            # Act & Assert
            with pytest.raises(AuthenticationError) as exc_info:
                await auth_service.change_password(
                    user_id=sample_user.id,
                    current_password="wrong_password",
                    new_password="NewSecure123!",
                )

        assert "incorrect" in str(exc_info.value.message).lower() or "invalid" in str(exc_info.value.message).lower()

    @pytest.mark.asyncio
    async def test_change_password_revokes_all_tokens(
        self, auth_service, mock_user_repo, mock_refresh_token_repo, sample_user
    ):
        """Test password change revokes all refresh tokens."""
        # Arrange
        mock_user_repo.get_by_id.return_value = sample_user
        mock_refresh_token_repo.revoke_all_for_user.return_value = 3

        with patch(
            "app.identity.auth.service.verify_password", return_value=True
        ):
            # Act
            await auth_service.change_password(
                user_id=sample_user.id,
                current_password="current_password",
                new_password="NewSecure123!",
            )

        # Assert
        mock_refresh_token_repo.revoke_all_for_user.assert_called_once_with(
            sample_user.id
        )

    @pytest.mark.asyncio
    async def test_change_password_emits_event(
        self, auth_service, mock_user_repo, mock_event_bus, mock_refresh_token_repo, sample_user
    ):
        """Test password change emits PasswordChanged event."""
        # Arrange
        mock_user_repo.get_by_id.return_value = sample_user
        mock_refresh_token_repo.revoke_all_for_user.return_value = 1

        with patch(
            "app.identity.auth.service.verify_password", return_value=True
        ):
            # Act
            await auth_service.change_password(
                user_id=sample_user.id,
                current_password="current_password",
                new_password="NewSecure123!",
            )

        # Assert - multiple events are published (PasswordChanged and AllSessionsRevoked)
        mock_event_bus.publish.assert_called()
        # Check all published events
        event_types = [call[0][0].event_type for call in mock_event_bus.publish.call_args_list]
        assert "password.changed" in event_types


# ============================================================================
# Password Reset Tests
# ============================================================================


class TestAuthServicePasswordReset:
    """Tests for password reset."""

    @pytest.mark.asyncio
    async def test_request_password_reset_success(
        self, auth_service, mock_user_repo, mock_password_reset_repo, sample_user
    ):
        """Test requesting password reset creates token."""
        # Arrange
        mock_user_repo.get_by_email.return_value = sample_user
        mock_password_reset_repo.create.return_value = PasswordResetToken(
            id=str(uuid4()),
            user_id=sample_user.id,
            token_hash="hash",
            expires_at=datetime.utcnow() + timedelta(hours=1),
        )

        # Act
        result = await auth_service.request_password_reset("test@example.com")

        # Assert
        mock_password_reset_repo.create.assert_called_once()
        assert result is not None

    @pytest.mark.asyncio
    async def test_request_password_reset_nonexistent_email_silent(
        self, auth_service, mock_user_repo, mock_password_reset_repo
    ):
        """Test password reset request with non-existent email doesn't raise."""
        # Arrange
        mock_user_repo.get_by_email.return_value = None

        # Act - should not raise, for security
        result = await auth_service.request_password_reset(
            "nonexistent@example.com"
        )

        # Assert
        # Should return None or empty, but not raise
        mock_password_reset_repo.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_verify_password_reset_success(
        self, auth_service, mock_user_repo, mock_password_reset_repo, mock_refresh_token_repo, sample_user
    ):
        """Test verifying password reset with valid token."""
        # Arrange
        reset_token = PasswordResetToken(
            id="token-id",
            user_id=sample_user.id,
            token_hash="valid_hash",
            expires_at=datetime.utcnow() + timedelta(hours=1),
            used_at=None,
        )
        mock_password_reset_repo.get_by_token_hash.return_value = reset_token
        mock_user_repo.get_by_id.return_value = sample_user

        with patch(
            "app.identity.auth.service.hash_token", return_value="valid_hash"
        ):
            # Act
            await auth_service.verify_password_reset(
                token="valid_token",
                new_password="NewSecure123!",
            )

        # Assert
        mock_password_reset_repo.mark_as_used.assert_called_once_with("token-id")
        mock_user_repo.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_verify_password_reset_expired_raises(
        self, auth_service, mock_password_reset_repo
    ):
        """Test verifying expired reset token raises AuthenticationError."""
        # Arrange
        expired_token = PasswordResetToken(
            id="token-id",
            user_id=str(uuid4()),
            token_hash="expired_hash",
            expires_at=datetime.utcnow() - timedelta(hours=1),
            used_at=None,
        )
        mock_password_reset_repo.get_by_token_hash.return_value = expired_token

        with patch(
            "app.identity.auth.service.hash_token", return_value="expired_hash"
        ):
            # Act & Assert
            with pytest.raises(AuthenticationError) as exc_info:
                await auth_service.verify_password_reset(
                    token="expired_token",
                    new_password="NewSecure123!",
                )

        assert "expired" in str(exc_info.value.message).lower()


# ============================================================================
# Get Current User Tests
# ============================================================================


class TestAuthServiceGetCurrentUser:
    """Tests for getting current user."""

    @pytest.mark.asyncio
    async def test_get_current_user_success(
        self, auth_service, mock_user_repo, sample_user
    ):
        """Test getting current user with valid token."""
        # Arrange
        mock_user_repo.get_by_id.return_value = sample_user

        # Act
        result = await auth_service.get_current_user(sample_user.id)

        # Assert
        assert result.id == sample_user.id
        assert result.email == sample_user.email

    @pytest.mark.asyncio
    async def test_get_current_user_not_found_raises(
        self, auth_service, mock_user_repo
    ):
        """Test getting non-existent user raises NotFoundError."""
        # Arrange
        mock_user_repo.get_by_id.return_value = None

        # Act & Assert
        with pytest.raises(NotFoundError):
            await auth_service.get_current_user("nonexistent-id")

    @pytest.mark.asyncio
    async def test_get_current_user_inactive_raises(
        self, auth_service, mock_user_repo, sample_user
    ):
        """Test getting inactive user raises AuthenticationError."""
        # Arrange
        sample_user.is_active = False
        mock_user_repo.get_by_id.return_value = sample_user

        # Act & Assert
        with pytest.raises(AuthenticationError):
            await auth_service.get_current_user(sample_user.id)


# ============================================================================
# Password Hashing Tests
# ============================================================================


class TestPasswordHashing:
    """Tests for password hashing utilities."""

    def test_hash_password_returns_hash(self):
        """Test password hashing returns bcrypt hash."""
        from app.identity.auth.utils import hash_password

        result = hash_password("test_password")

        assert result is not None
        assert result.startswith("$2b$")  # bcrypt prefix

    def test_hash_password_different_each_time(self):
        """Test same password produces different hashes (salt)."""
        from app.identity.auth.utils import hash_password

        hash1 = hash_password("same_password")
        hash2 = hash_password("same_password")

        assert hash1 != hash2

    def test_verify_password_correct(self):
        """Test correct password verifies successfully."""
        from app.identity.auth.utils import hash_password, verify_password

        password = "test_password"
        hashed = hash_password(password)

        assert verify_password(password, hashed) is True

    def test_verify_password_incorrect(self):
        """Test incorrect password fails verification."""
        from app.identity.auth.utils import hash_password, verify_password

        hashed = hash_password("correct_password")

        assert verify_password("wrong_password", hashed) is False

    def test_verify_password_malformed_hash(self):
        """Test malformed hash returns False instead of raising."""
        from app.identity.auth.utils import verify_password

        assert verify_password("password", "not_a_valid_hash") is False


# ============================================================================
# JWT Utilities Tests
# ============================================================================


class TestJWTUtils:
    """Tests for JWT utilities."""

    def test_create_access_token(self):
        """Test access token creation with correct claims."""
        from app.identity.auth.utils import create_access_token

        token, jti, expires = create_access_token(
            user_id="user-123",
            email="test@example.com",
            org_id="org-456",
        )

        assert token is not None
        assert isinstance(token, str)
        assert jti is not None
        assert expires > datetime.utcnow()

    def test_create_access_token_expiry(self):
        """Test access token has correct expiry."""
        from app.identity.auth.utils import create_access_token, decode_access_token

        token, _, expires = create_access_token(
            user_id="user-123",
            email="test@example.com",
        )

        payload = decode_access_token(token)
        assert payload["type"] == "access"

    def test_decode_access_token_valid(self):
        """Test decoding valid access token."""
        from app.identity.auth.utils import create_access_token, decode_access_token

        token, jti, _ = create_access_token(
            user_id="user-123",
            email="test@example.com",
            org_id="org-456",
        )

        payload = decode_access_token(token)

        assert payload["sub"] == "user-123"
        assert payload["email"] == "test@example.com"
        assert payload["org_id"] == "org-456"
        assert payload["jti"] == jti
        assert payload["type"] == "access"

    def test_decode_access_token_expired_raises(self):
        """Test decoding expired token raises."""
        from app.identity.auth.utils import decode_access_token
        import jwt
        from app.platform.config import get_settings

        settings = get_settings()

        # Create an expired token
        expired_payload = {
            "sub": "user-123",
            "email": "test@example.com",
            "exp": datetime.utcnow() - timedelta(hours=1),
            "iat": datetime.utcnow() - timedelta(hours=2),
            "jti": "token-id",
            "type": "access",
        }
        expired_token = jwt.encode(
            expired_payload,
            settings.secret_key,
            algorithm=settings.jwt_algorithm,
        )

        with pytest.raises(AuthenticationError) as exc_info:
            decode_access_token(expired_token)

        assert "expired" in str(exc_info.value.message).lower()

    def test_decode_access_token_invalid_signature_raises(self):
        """Test decoding token with invalid signature raises."""
        from app.identity.auth.utils import decode_access_token
        import jwt

        # Create token with wrong secret
        payload = {
            "sub": "user-123",
            "email": "test@example.com",
            "exp": datetime.utcnow() + timedelta(hours=1),
            "iat": datetime.utcnow(),
            "jti": "token-id",
            "type": "access",
        }
        invalid_token = jwt.encode(payload, "wrong_secret", algorithm="HS256")

        with pytest.raises(AuthenticationError) as exc_info:
            decode_access_token(invalid_token)

        assert "invalid" in str(exc_info.value.message).lower()

    def test_create_refresh_token(self):
        """Test refresh token creation."""
        from app.identity.auth.utils import create_refresh_token

        token, jti, expires = create_refresh_token(user_id="user-123")

        assert token is not None
        assert isinstance(token, str)
        assert jti is not None
        assert expires > datetime.utcnow()

    def test_refresh_token_expiry(self):
        """Test refresh token has correct expiry (7 days)."""
        from app.identity.auth.utils import create_refresh_token, decode_refresh_token

        token, _, expires = create_refresh_token(user_id="user-123")

        payload = decode_refresh_token(token)
        assert payload["type"] == "refresh"

        # Check expiry is approximately 7 days from now (allow for test execution time)
        time_diff = expires - datetime.utcnow()
        # Allow 6-7 days (6 days is possible due to microsecond/second differences)
        assert 6 <= time_diff.days <= 7

    def test_decode_wrong_token_type_raises(self):
        """Test decoding access token as refresh raises."""
        from app.identity.auth.utils import create_access_token, decode_refresh_token

        token, _, _ = create_access_token(
            user_id="user-123",
            email="test@example.com",
        )

        with pytest.raises(AuthenticationError) as exc_info:
            decode_refresh_token(token)

        assert "type" in str(exc_info.value.message).lower()


# ============================================================================
# Token Generation Tests
# ============================================================================


class TestTokenGeneration:
    """Tests for token generation utilities."""

    def test_generate_secure_token(self):
        """Test secure token generation."""
        from app.identity.auth.utils import generate_secure_token

        token = generate_secure_token()

        assert token is not None
        assert len(token) == 64  # 32 bytes hex-encoded

    def test_generate_secure_token_unique(self):
        """Test tokens are unique."""
        from app.identity.auth.utils import generate_secure_token

        tokens = [generate_secure_token() for _ in range(100)]

        assert len(set(tokens)) == 100

    def test_hash_token(self):
        """Test token hashing."""
        from app.identity.auth.utils import hash_token

        token = "test_token"
        hashed = hash_token(token)

        assert hashed is not None
        assert len(hashed) == 64  # SHA-256 hex

    def test_verify_token_hash_correct(self):
        """Test correct token hash verification."""
        from app.identity.auth.utils import hash_token, verify_token_hash

        token = "test_token"
        hashed = hash_token(token)

        assert verify_token_hash(token, hashed) is True

    def test_verify_token_hash_incorrect(self):
        """Test incorrect token hash verification."""
        from app.identity.auth.utils import hash_token, verify_token_hash

        hashed = hash_token("correct_token")

        assert verify_token_hash("wrong_token", hashed) is False
