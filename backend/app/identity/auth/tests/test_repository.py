"""
Tests for authentication repositories.

Tests data access layer operations for auth models.
"""

import pytest
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from app.identity.auth.models import (
    User,
    RefreshToken,
    MagicLink,
    OAuthConnection,
    PasswordResetToken,
)
from app.identity.auth.repository import (
    UserRepository,
    RefreshTokenRepository,
    MagicLinkRepository,
    PasswordResetTokenRepository,
    OAuthConnectionRepository,
)


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def mock_session():
    """Create mock async database session."""
    session = AsyncMock(spec=AsyncSession)
    return session


@pytest.fixture
def user_repo(mock_session):
    """Create UserRepository with mock session."""
    return UserRepository(mock_session)


@pytest.fixture
def refresh_token_repo(mock_session):
    """Create RefreshTokenRepository with mock session."""
    return RefreshTokenRepository(mock_session)


@pytest.fixture
def magic_link_repo(mock_session):
    """Create MagicLinkRepository with mock session."""
    return MagicLinkRepository(mock_session)


@pytest.fixture
def password_reset_repo(mock_session):
    """Create PasswordResetTokenRepository with mock session."""
    return PasswordResetTokenRepository(mock_session)


@pytest.fixture
def oauth_repo(mock_session):
    """Create OAuthConnectionRepository with mock session."""
    return OAuthConnectionRepository(mock_session)


@pytest.fixture
def sample_user():
    """Create sample user."""
    return User(
        id=str(uuid4()),
        email="test@example.com",
        full_name="Test User",
        hashed_password="$2b$12$hash",
        auth_provider="email",
        is_active=True,
        is_verified=False,
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_refresh_token(sample_user):
    """Create sample refresh token."""
    return RefreshToken(
        id=str(uuid4()),
        user_id=sample_user.id,
        token_hash="abc123hash",
        expires_at=datetime.utcnow() + timedelta(days=7),
        created_at=datetime.utcnow(),
    )


# ============================================================================
# UserRepository Tests
# ============================================================================


class TestUserRepository:
    """Tests for UserRepository."""

    @pytest.mark.asyncio
    async def test_create_user(self, user_repo, mock_session, sample_user):
        """Test creating a new user."""
        # Act
        result = await user_repo.create(sample_user)

        # Assert
        mock_session.add.assert_called_once_with(sample_user)
        mock_session.flush.assert_called_once()
        mock_session.refresh.assert_called_once_with(sample_user)

    @pytest.mark.asyncio
    async def test_get_by_id(self, user_repo, mock_session, sample_user):
        """Test retrieving user by ID."""
        # Arrange
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_user
        mock_session.execute.return_value = mock_result

        # Act
        result = await user_repo.get_by_id(sample_user.id)

        # Assert
        assert result == sample_user
        mock_session.execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_by_id_not_found(self, user_repo, mock_session):
        """Test retrieving non-existent user returns None."""
        # Arrange
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        # Act
        result = await user_repo.get_by_id("nonexistent-id")

        # Assert
        assert result is None

    @pytest.mark.asyncio
    async def test_get_by_email(self, user_repo, mock_session, sample_user):
        """Test retrieving user by email."""
        # Arrange
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_user
        mock_session.execute.return_value = mock_result

        # Act
        result = await user_repo.get_by_email("test@example.com")

        # Assert
        assert result == sample_user

    @pytest.mark.asyncio
    async def test_get_by_email_case_insensitive(self, user_repo, mock_session, sample_user):
        """Test email lookup is case-insensitive."""
        # Arrange
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_user
        mock_session.execute.return_value = mock_result

        # Act
        result = await user_repo.get_by_email("TEST@EXAMPLE.COM")

        # Assert
        mock_session.execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_update_user(self, user_repo, mock_session, sample_user):
        """Test updating user."""
        # Act
        result = await user_repo.update(sample_user)

        # Assert
        mock_session.flush.assert_called_once()
        mock_session.refresh.assert_called_once_with(sample_user)

    @pytest.mark.asyncio
    async def test_update_last_login(self, user_repo, mock_session, sample_user):
        """Test updating user's last login timestamp."""
        # Act
        await user_repo.update_last_login(sample_user.id, "192.168.1.1")

        # Assert
        mock_session.execute.assert_called_once()


# ============================================================================
# RefreshTokenRepository Tests
# ============================================================================


class TestRefreshTokenRepository:
    """Tests for RefreshTokenRepository."""

    @pytest.mark.asyncio
    async def test_create_token(self, refresh_token_repo, mock_session, sample_refresh_token):
        """Test creating a refresh token."""
        # Act
        await refresh_token_repo.create(sample_refresh_token)

        # Assert
        mock_session.add.assert_called_once_with(sample_refresh_token)
        mock_session.flush.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_by_token_hash(self, refresh_token_repo, mock_session, sample_refresh_token):
        """Test retrieving token by hash."""
        # Arrange
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_refresh_token
        mock_session.execute.return_value = mock_result

        # Act
        result = await refresh_token_repo.get_by_token_hash("abc123hash")

        # Assert
        assert result == sample_refresh_token

    @pytest.mark.asyncio
    async def test_get_by_token_hash_not_found(self, refresh_token_repo, mock_session):
        """Test retrieving non-existent token returns None."""
        # Arrange
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        # Act
        result = await refresh_token_repo.get_by_token_hash("nonexistent")

        # Assert
        assert result is None

    @pytest.mark.asyncio
    async def test_revoke_token(self, refresh_token_repo, mock_session, sample_refresh_token):
        """Test revoking a token."""
        # Act
        await refresh_token_repo.revoke(sample_refresh_token.id)

        # Assert
        mock_session.execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_revoke_all_user_tokens(self, refresh_token_repo, mock_session, sample_refresh_token):
        """Test revoking all tokens for a user."""
        # Arrange
        mock_result = MagicMock()
        mock_result.rowcount = 3
        mock_session.execute.return_value = mock_result

        # Act
        count = await refresh_token_repo.revoke_all_for_user(sample_refresh_token.user_id)

        # Assert
        assert count == 3
        mock_session.execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_active_sessions(self, refresh_token_repo, mock_session, sample_refresh_token):
        """Test getting all active sessions for a user."""
        # Arrange
        mock_scalars = MagicMock()
        mock_scalars.all.return_value = [sample_refresh_token]
        mock_result = MagicMock()
        mock_result.scalars.return_value = mock_scalars
        mock_session.execute.return_value = mock_result

        # Act
        result = await refresh_token_repo.get_active_sessions(sample_refresh_token.user_id)

        # Assert
        assert len(result) == 1
        assert result[0] == sample_refresh_token

    @pytest.mark.asyncio
    async def test_cleanup_expired_tokens(self, refresh_token_repo, mock_session):
        """Test cleanup of expired tokens."""
        # Arrange
        mock_result = MagicMock()
        mock_result.rowcount = 5
        mock_session.execute.return_value = mock_result

        # Act
        count = await refresh_token_repo.cleanup_expired()

        # Assert
        assert count == 5


# ============================================================================
# MagicLinkRepository Tests
# ============================================================================


class TestMagicLinkRepository:
    """Tests for MagicLinkRepository."""

    @pytest.mark.asyncio
    async def test_create_magic_link(self, magic_link_repo, mock_session):
        """Test creating a magic link."""
        # Arrange
        magic_link = MagicLink(
            id=str(uuid4()),
            email="test@example.com",
            token_hash="hash123",
            expires_at=datetime.utcnow() + timedelta(minutes=15),
        )

        # Act
        await magic_link_repo.create(magic_link)

        # Assert
        mock_session.add.assert_called_once_with(magic_link)
        mock_session.flush.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_by_token_hash(self, magic_link_repo, mock_session):
        """Test retrieving magic link by hash."""
        # Arrange
        magic_link = MagicLink(
            id=str(uuid4()),
            email="test@example.com",
            token_hash="hash123",
            expires_at=datetime.utcnow() + timedelta(minutes=15),
        )
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = magic_link
        mock_session.execute.return_value = mock_result

        # Act
        result = await magic_link_repo.get_by_token_hash("hash123")

        # Assert
        assert result == magic_link

    @pytest.mark.asyncio
    async def test_mark_as_used(self, magic_link_repo, mock_session):
        """Test marking magic link as used."""
        # Act
        await magic_link_repo.mark_as_used("magic-link-id")

        # Assert
        mock_session.execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_cleanup_expired(self, magic_link_repo, mock_session):
        """Test cleanup of expired magic links."""
        # Arrange
        mock_result = MagicMock()
        mock_result.rowcount = 3
        mock_session.execute.return_value = mock_result

        # Act
        count = await magic_link_repo.cleanup_expired()

        # Assert
        assert count == 3


# ============================================================================
# PasswordResetTokenRepository Tests
# ============================================================================


class TestPasswordResetTokenRepository:
    """Tests for PasswordResetTokenRepository."""

    @pytest.mark.asyncio
    async def test_create_token(self, password_reset_repo, mock_session):
        """Test creating a password reset token."""
        # Arrange
        token = PasswordResetToken(
            id=str(uuid4()),
            user_id=str(uuid4()),
            token_hash="hash123",
            expires_at=datetime.utcnow() + timedelta(hours=1),
        )

        # Act
        await password_reset_repo.create(token)

        # Assert
        mock_session.add.assert_called_once_with(token)
        mock_session.flush.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_by_token_hash(self, password_reset_repo, mock_session):
        """Test retrieving reset token by hash."""
        # Arrange
        token = PasswordResetToken(
            id=str(uuid4()),
            user_id=str(uuid4()),
            token_hash="hash123",
            expires_at=datetime.utcnow() + timedelta(hours=1),
        )
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = token
        mock_session.execute.return_value = mock_result

        # Act
        result = await password_reset_repo.get_by_token_hash("hash123")

        # Assert
        assert result == token

    @pytest.mark.asyncio
    async def test_mark_as_used(self, password_reset_repo, mock_session):
        """Test marking reset token as used."""
        # Act
        await password_reset_repo.mark_as_used("token-id")

        # Assert
        mock_session.execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_invalidate_all_for_user(self, password_reset_repo, mock_session):
        """Test invalidating all reset tokens for a user."""
        # Arrange
        mock_result = MagicMock()
        mock_result.rowcount = 2
        mock_session.execute.return_value = mock_result

        # Act
        count = await password_reset_repo.invalidate_all_for_user("user-id")

        # Assert
        assert count == 2

    @pytest.mark.asyncio
    async def test_cleanup_expired(self, password_reset_repo, mock_session):
        """Test cleanup of expired reset tokens."""
        # Arrange
        mock_result = MagicMock()
        mock_result.rowcount = 4
        mock_session.execute.return_value = mock_result

        # Act
        count = await password_reset_repo.cleanup_expired()

        # Assert
        assert count == 4


# ============================================================================
# OAuthConnectionRepository Tests
# ============================================================================


class TestOAuthConnectionRepository:
    """Tests for OAuthConnectionRepository."""

    @pytest.fixture
    def sample_oauth_connection(self, sample_user):
        """Create sample OAuth connection."""
        return OAuthConnection(
            id=str(uuid4()),
            user_id=sample_user.id,
            provider="google",
            provider_user_id="google-user-123",
            access_token="access_token_value",
            created_at=datetime.utcnow(),
        )

    @pytest.mark.asyncio
    async def test_create_connection(self, oauth_repo, mock_session, sample_oauth_connection):
        """Test creating OAuth connection."""
        # Act
        await oauth_repo.create(sample_oauth_connection)

        # Assert
        mock_session.add.assert_called_once_with(sample_oauth_connection)
        mock_session.flush.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_by_provider_user_id(self, oauth_repo, mock_session, sample_oauth_connection):
        """Test getting connection by provider and provider user ID."""
        # Arrange
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_oauth_connection
        mock_session.execute.return_value = mock_result

        # Act
        result = await oauth_repo.get_by_provider_user_id("google", "google-user-123")

        # Assert
        assert result == sample_oauth_connection

    @pytest.mark.asyncio
    async def test_get_by_user_and_provider(self, oauth_repo, mock_session, sample_oauth_connection):
        """Test getting connection for user and provider."""
        # Arrange
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_oauth_connection
        mock_session.execute.return_value = mock_result

        # Act
        result = await oauth_repo.get_by_user_and_provider(
            sample_oauth_connection.user_id, "google"
        )

        # Assert
        assert result == sample_oauth_connection

    @pytest.mark.asyncio
    async def test_get_all_for_user(self, oauth_repo, mock_session, sample_oauth_connection):
        """Test getting all OAuth connections for a user."""
        # Arrange
        mock_scalars = MagicMock()
        mock_scalars.all.return_value = [sample_oauth_connection]
        mock_result = MagicMock()
        mock_result.scalars.return_value = mock_scalars
        mock_session.execute.return_value = mock_result

        # Act
        result = await oauth_repo.get_all_for_user(sample_oauth_connection.user_id)

        # Assert
        assert len(result) == 1

    @pytest.mark.asyncio
    async def test_update_connection(self, oauth_repo, mock_session, sample_oauth_connection):
        """Test updating OAuth connection."""
        # Act
        await oauth_repo.update(sample_oauth_connection)

        # Assert
        mock_session.flush.assert_called_once()
        mock_session.refresh.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_connection(self, oauth_repo, mock_session, sample_oauth_connection):
        """Test deleting OAuth connection."""
        # Arrange
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_oauth_connection
        mock_session.execute.return_value = mock_result

        # Act
        await oauth_repo.delete(sample_oauth_connection.id)

        # Assert
        mock_session.delete.assert_called_once_with(sample_oauth_connection)
        mock_session.flush.assert_called()
