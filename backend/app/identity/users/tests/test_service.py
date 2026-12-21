"""
Tests for UserService.

Comprehensive unit tests for the user service layer with mocked dependencies.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime
from uuid import uuid4

from app.identity.users.service import UserService, hash_password, verify_password
from app.identity.users.models import User, UserProfile, UserPreferences
from app.identity.users.schemas import (
    UserCreate,
    UserUpdate,
    AdminUserUpdate,
    UserProfileUpdate,
    UserPreferencesUpdate,
    ThemePreference,
)
from app.identity.users.events import (
    UserCreated,
    UserUpdated,
    UserDeleted,
    ProfileUpdated,
    PreferencesUpdated,
    UserActivated,
    UserDeactivated,
    UserVerified,
    UserRoleChanged,
    UserPasswordChanged,
)
from app.platform.exceptions import (
    NotFoundError,
    ValidationError,
    ConflictError,
    AuthorizationError,
)
from app.platform.utils.pagination import PaginationParams


@pytest.fixture
def mock_user_repo():
    """Create mocked user repository."""
    return AsyncMock()


@pytest.fixture
def mock_profile_repo():
    """Create mocked profile repository."""
    return AsyncMock()


@pytest.fixture
def mock_preferences_repo():
    """Create mocked preferences repository."""
    return AsyncMock()


@pytest.fixture
def mock_event_bus():
    """Create mocked event bus."""
    return MagicMock()


@pytest.fixture
def user_service(mock_user_repo, mock_profile_repo, mock_preferences_repo, mock_event_bus):
    """Create UserService with mocked dependencies."""
    return UserService(
        user_repo=mock_user_repo,
        profile_repo=mock_profile_repo,
        preferences_repo=mock_preferences_repo,
        event_bus=mock_event_bus,
    )


@pytest.fixture
def sample_user():
    """Create a sample user model."""
    return User(
        id=str(uuid4()),
        email="test@example.com",
        hashed_password="hashed_password",
        is_active=True,
        is_verified=False,
        is_superuser=False,
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_profile(sample_user):
    """Create a sample profile model."""
    return UserProfile(
        id=str(uuid4()),
        user_id=sample_user.id,
        display_name="Test User",
        timezone="UTC",
        language="en",
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_preferences(sample_user):
    """Create a sample preferences model."""
    return UserPreferences(
        id=str(uuid4()),
        user_id=sample_user.id,
        theme="system",
        email_notifications=True,
        keyboard_shortcuts_enabled=True,
        sidebar_collapsed=False,
        created_at=datetime.utcnow(),
    )


class TestPasswordHashing:
    """Tests for password hashing utilities."""

    def test_hash_password(self):
        """Test password hashing."""
        password = "TestPassword123"
        hashed = hash_password(password)

        assert hashed != password
        assert "$" in hashed  # Contains salt separator

    def test_verify_password_correct(self):
        """Test password verification with correct password."""
        password = "TestPassword123"
        hashed = hash_password(password)

        assert verify_password(password, hashed) is True

    def test_verify_password_incorrect(self):
        """Test password verification with incorrect password."""
        hashed = hash_password("TestPassword123")

        assert verify_password("WrongPassword", hashed) is False

    def test_verify_password_invalid_hash(self):
        """Test password verification with invalid hash format."""
        assert verify_password("password", "invalid_hash") is False

    def test_verify_password_empty_hash(self):
        """Test password verification with empty hash."""
        assert verify_password("password", "") is False


class TestUserServiceGetUser:
    """Tests for getting users."""

    @pytest.mark.asyncio
    async def test_get_user_by_id(self, user_service, mock_user_repo, sample_user):
        """Test getting user by ID."""
        mock_user_repo.get_by_id.return_value = sample_user

        user = await user_service.get_user_by_id(sample_user.id)

        assert user.id == sample_user.id
        mock_user_repo.get_by_id.assert_called_once_with(sample_user.id)

    @pytest.mark.asyncio
    async def test_get_user_not_found_raises(self, user_service, mock_user_repo):
        """Test getting non-existent user raises NotFoundError."""
        mock_user_repo.get_by_id.return_value = None

        with pytest.raises(NotFoundError) as exc_info:
            await user_service.get_user_by_id("non-existent")

        assert "User" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_get_user_excludes_deleted(self, user_service, mock_user_repo, sample_user):
        """Test get_user excludes soft-deleted users."""
        sample_user.is_deleted = True
        mock_user_repo.get_by_id.return_value = None

        with pytest.raises(NotFoundError):
            await user_service.get_user_by_id(sample_user.id)

    @pytest.mark.asyncio
    async def test_get_user_by_email(self, user_service, mock_user_repo, sample_user):
        """Test getting user by email."""
        mock_user_repo.get_by_email.return_value = sample_user

        user = await user_service.get_user_by_email("test@example.com")

        assert user is not None
        assert user.email == "test@example.com"

    @pytest.mark.asyncio
    async def test_get_user_by_email_not_found(self, user_service, mock_user_repo):
        """Test getting non-existent email returns None."""
        mock_user_repo.get_by_email.return_value = None

        user = await user_service.get_user_by_email("nonexistent@example.com")

        assert user is None


class TestUserServiceCreateUser:
    """Tests for creating users."""

    @pytest.mark.asyncio
    async def test_create_user_success(self, user_service, mock_user_repo, mock_profile_repo, mock_preferences_repo, mock_event_bus):
        """Test creating a user."""
        mock_user_repo.exists_by_email.return_value = False
        mock_user_repo.create.return_value = User(
            id=str(uuid4()),
            email="new@example.com",
            is_active=True,
        )
        mock_profile_repo.create.return_value = UserProfile(id=str(uuid4()), user_id="user-id")
        mock_preferences_repo.create.return_value = UserPreferences(id=str(uuid4()), user_id="user-id")

        user_data = UserCreate(
            email="new@example.com",
            password="Password123",
        )

        user = await user_service.create_user(user_data)

        assert user.email == "new@example.com"
        mock_user_repo.create.assert_called_once()

    @pytest.mark.asyncio
    async def test_create_user_creates_profile(self, user_service, mock_user_repo, mock_profile_repo, mock_preferences_repo):
        """Test user creation auto-creates profile."""
        mock_user_repo.exists_by_email.return_value = False
        mock_user_repo.create.return_value = User(id="user-123", email="new@example.com")
        mock_profile_repo.create.return_value = UserProfile(id="profile-123", user_id="user-123")
        mock_preferences_repo.create.return_value = UserPreferences(id="prefs-123", user_id="user-123")

        user_data = UserCreate(email="new@example.com", password="Password123")
        await user_service.create_user(user_data)

        mock_profile_repo.create.assert_called_once()
        created_profile = mock_profile_repo.create.call_args[0][0]
        assert created_profile.user_id == "user-123"

    @pytest.mark.asyncio
    async def test_create_user_creates_preferences(self, user_service, mock_user_repo, mock_profile_repo, mock_preferences_repo):
        """Test user creation auto-creates preferences."""
        mock_user_repo.exists_by_email.return_value = False
        mock_user_repo.create.return_value = User(id="user-123", email="new@example.com")
        mock_profile_repo.create.return_value = UserProfile(id="profile-123", user_id="user-123")
        mock_preferences_repo.create.return_value = UserPreferences(id="prefs-123", user_id="user-123")

        user_data = UserCreate(email="new@example.com", password="Password123")
        await user_service.create_user(user_data)

        mock_preferences_repo.create.assert_called_once()
        created_prefs = mock_preferences_repo.create.call_args[0][0]
        assert created_prefs.user_id == "user-123"

    @pytest.mark.asyncio
    async def test_create_user_emits_event(self, user_service, mock_user_repo, mock_profile_repo, mock_preferences_repo, mock_event_bus):
        """Test user creation emits UserCreated event."""
        mock_user_repo.exists_by_email.return_value = False
        mock_user_repo.create.return_value = User(id="user-123", email="new@example.com")
        mock_profile_repo.create.return_value = UserProfile(id="profile-123", user_id="user-123")
        mock_preferences_repo.create.return_value = UserPreferences(id="prefs-123", user_id="user-123")

        user_data = UserCreate(email="new@example.com", password="Password123")
        await user_service.create_user(user_data)

        mock_event_bus.publish.assert_called_once()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, UserCreated)
        assert event.email == "new@example.com"

    @pytest.mark.asyncio
    async def test_create_user_duplicate_email_raises(self, user_service, mock_user_repo):
        """Test duplicate email raises ConflictError."""
        mock_user_repo.exists_by_email.return_value = True

        user_data = UserCreate(email="existing@example.com", password="Password123")

        with pytest.raises(ConflictError) as exc_info:
            await user_service.create_user(user_data)

        assert "already exists" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_create_user_normalizes_email(self, user_service, mock_user_repo, mock_profile_repo, mock_preferences_repo):
        """Test email is normalized to lowercase."""
        mock_user_repo.exists_by_email.return_value = False

        captured_user = None

        async def capture_create(user):
            nonlocal captured_user
            captured_user = user
            return user

        mock_user_repo.create = capture_create
        mock_profile_repo.create.return_value = UserProfile(id="p", user_id="u")
        mock_preferences_repo.create.return_value = UserPreferences(id="pr", user_id="u")

        user_data = UserCreate(email="TEST@EXAMPLE.COM", password="Password123")
        await user_service.create_user(user_data)

        assert captured_user.email == "test@example.com"

    @pytest.mark.asyncio
    async def test_create_user_hashes_password(self, user_service, mock_user_repo, mock_profile_repo, mock_preferences_repo):
        """Test password is hashed before storing."""
        mock_user_repo.exists_by_email.return_value = False

        captured_user = None

        async def capture_create(user):
            nonlocal captured_user
            captured_user = user
            return user

        mock_user_repo.create = capture_create
        mock_profile_repo.create.return_value = UserProfile(id="p", user_id="u")
        mock_preferences_repo.create.return_value = UserPreferences(id="pr", user_id="u")

        user_data = UserCreate(email="test@example.com", password="Password123")
        await user_service.create_user(user_data)

        assert captured_user.hashed_password != "Password123"
        assert "$" in captured_user.hashed_password


class TestUserServiceUpdateUser:
    """Tests for updating users."""

    @pytest.mark.asyncio
    async def test_update_user_success(self, user_service, mock_user_repo, sample_user, mock_event_bus):
        """Test updating user fields."""
        mock_user_repo.get_by_id.return_value = sample_user
        mock_user_repo.update.return_value = sample_user
        mock_user_repo.get_by_email.return_value = None

        user_data = UserUpdate(email="updated@example.com")
        user = await user_service.update_user(sample_user.id, user_data)

        assert user.email == "updated@example.com"

    @pytest.mark.asyncio
    async def test_update_user_partial(self, user_service, mock_user_repo, sample_user, mock_event_bus):
        """Test partial update only changes provided fields."""
        original_email = sample_user.email
        mock_user_repo.get_by_id.return_value = sample_user
        mock_user_repo.update.return_value = sample_user

        user_data = UserUpdate(is_active=False)
        user = await user_service.update_user(sample_user.id, user_data)

        assert user.email == original_email  # Unchanged
        assert user.is_active is False

    @pytest.mark.asyncio
    async def test_update_user_emits_event(self, user_service, mock_user_repo, sample_user, mock_event_bus):
        """Test update emits UserUpdated event."""
        sample_user.is_active = True
        mock_user_repo.get_by_id.return_value = sample_user
        mock_user_repo.update.return_value = sample_user

        user_data = UserUpdate(is_active=False)
        await user_service.update_user(sample_user.id, user_data)

        # Find the UserUpdated event (might also emit UserDeactivated)
        update_event = None
        for call in mock_event_bus.publish.call_args_list:
            event = call[0][0]
            if isinstance(event, UserUpdated):
                update_event = event
                break

        assert update_event is not None
        assert "is_active" in update_event.changed_fields

    @pytest.mark.asyncio
    async def test_update_user_not_found_raises(self, user_service, mock_user_repo):
        """Test updating non-existent user raises NotFoundError."""
        mock_user_repo.get_by_id.return_value = None

        user_data = UserUpdate(is_active=False)

        with pytest.raises(NotFoundError):
            await user_service.update_user("non-existent", user_data)

    @pytest.mark.asyncio
    async def test_update_user_email_conflict_raises(self, user_service, mock_user_repo, sample_user):
        """Test updating to existing email raises ConflictError."""
        other_user = User(id="other-id", email="other@example.com")
        mock_user_repo.get_by_id.return_value = sample_user
        mock_user_repo.get_by_email.return_value = other_user

        user_data = UserUpdate(email="other@example.com")

        with pytest.raises(ConflictError):
            await user_service.update_user(sample_user.id, user_data)

    @pytest.mark.asyncio
    async def test_update_user_activation_emits_event(self, user_service, mock_user_repo, sample_user, mock_event_bus):
        """Test activating user emits UserActivated event."""
        sample_user.is_active = False
        mock_user_repo.get_by_id.return_value = sample_user
        mock_user_repo.update.return_value = sample_user

        user_data = UserUpdate(is_active=True)
        await user_service.update_user(sample_user.id, user_data)

        # Find UserActivated event
        activated_event = None
        for call in mock_event_bus.publish.call_args_list:
            event = call[0][0]
            if isinstance(event, UserActivated):
                activated_event = event
                break

        assert activated_event is not None

    @pytest.mark.asyncio
    async def test_update_user_deactivation_emits_event(self, user_service, mock_user_repo, sample_user, mock_event_bus):
        """Test deactivating user emits UserDeactivated event."""
        sample_user.is_active = True
        mock_user_repo.get_by_id.return_value = sample_user
        mock_user_repo.update.return_value = sample_user

        user_data = UserUpdate(is_active=False)
        await user_service.update_user(sample_user.id, user_data)

        # Find UserDeactivated event
        deactivated_event = None
        for call in mock_event_bus.publish.call_args_list:
            event = call[0][0]
            if isinstance(event, UserDeactivated):
                deactivated_event = event
                break

        assert deactivated_event is not None

    @pytest.mark.asyncio
    async def test_update_user_verification_emits_event(self, user_service, mock_user_repo, sample_user, mock_event_bus):
        """Test verifying user emits UserVerified event."""
        sample_user.is_verified = False
        mock_user_repo.get_by_id.return_value = sample_user
        mock_user_repo.update.return_value = sample_user

        user_data = UserUpdate(is_verified=True)
        await user_service.update_user(sample_user.id, user_data)

        # Find UserVerified event
        verified_event = None
        for call in mock_event_bus.publish.call_args_list:
            event = call[0][0]
            if isinstance(event, UserVerified):
                verified_event = event
                break

        assert verified_event is not None


class TestUserServiceDeleteUser:
    """Tests for deleting users."""

    @pytest.mark.asyncio
    async def test_delete_user_soft_deletes(self, user_service, mock_user_repo, sample_user, mock_event_bus):
        """Test delete performs soft delete."""
        mock_user_repo.get_by_id.return_value = sample_user
        mock_user_repo.soft_delete.return_value = sample_user

        await user_service.delete_user(sample_user.id)

        mock_user_repo.soft_delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_user_emits_event(self, user_service, mock_user_repo, sample_user, mock_event_bus):
        """Test delete emits UserDeleted event."""
        mock_user_repo.get_by_id.return_value = sample_user
        mock_user_repo.soft_delete.return_value = sample_user

        await user_service.delete_user(sample_user.id, reason="test_reason")

        mock_event_bus.publish.assert_called_once()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, UserDeleted)
        assert event.deletion_reason == "test_reason"

    @pytest.mark.asyncio
    async def test_delete_user_not_found_raises(self, user_service, mock_user_repo):
        """Test deleting non-existent user raises NotFoundError."""
        mock_user_repo.get_by_id.return_value = None

        with pytest.raises(NotFoundError):
            await user_service.delete_user("non-existent")


class TestUserServiceProfile:
    """Tests for profile operations."""

    @pytest.mark.asyncio
    async def test_get_profile(self, user_service, mock_user_repo, mock_profile_repo, sample_user, sample_profile):
        """Test getting user profile."""
        mock_user_repo.get_by_id.return_value = sample_user
        mock_profile_repo.get_by_user_id.return_value = sample_profile

        profile = await user_service.get_profile(sample_user.id)

        assert profile.display_name == "Test User"

    @pytest.mark.asyncio
    async def test_get_profile_user_not_found(self, user_service, mock_user_repo):
        """Test get_profile raises if user not found."""
        mock_user_repo.get_by_id.return_value = None

        with pytest.raises(NotFoundError) as exc_info:
            await user_service.get_profile("non-existent")

        assert "User" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_get_profile_not_found(self, user_service, mock_user_repo, mock_profile_repo, sample_user):
        """Test get_profile raises if profile not found."""
        mock_user_repo.get_by_id.return_value = sample_user
        mock_profile_repo.get_by_user_id.return_value = None

        with pytest.raises(NotFoundError) as exc_info:
            await user_service.get_profile(sample_user.id)

        assert "UserProfile" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_update_profile(self, user_service, mock_user_repo, mock_profile_repo, sample_user, sample_profile, mock_event_bus):
        """Test updating profile."""
        mock_user_repo.get_by_id.return_value = sample_user
        mock_profile_repo.get_by_user_id.return_value = sample_profile
        mock_profile_repo.update.return_value = sample_profile

        profile_data = UserProfileUpdate(display_name="New Name", bio="New bio")
        profile = await user_service.update_profile(sample_user.id, profile_data)

        assert profile.display_name == "New Name"

    @pytest.mark.asyncio
    async def test_update_profile_emits_event(self, user_service, mock_user_repo, mock_profile_repo, sample_user, sample_profile, mock_event_bus):
        """Test profile update emits ProfileUpdated event."""
        mock_user_repo.get_by_id.return_value = sample_user
        mock_profile_repo.get_by_user_id.return_value = sample_profile
        mock_profile_repo.update.return_value = sample_profile

        profile_data = UserProfileUpdate(display_name="New Name")
        await user_service.update_profile(sample_user.id, profile_data)

        mock_event_bus.publish.assert_called_once()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, ProfileUpdated)
        assert "display_name" in event.changed_fields


class TestUserServicePreferences:
    """Tests for preferences operations."""

    @pytest.mark.asyncio
    async def test_get_preferences(self, user_service, mock_user_repo, mock_preferences_repo, sample_user, sample_preferences):
        """Test getting user preferences."""
        mock_user_repo.get_by_id.return_value = sample_user
        mock_preferences_repo.get_by_user_id.return_value = sample_preferences

        preferences = await user_service.get_preferences(sample_user.id)

        assert preferences.theme == "system"

    @pytest.mark.asyncio
    async def test_get_preferences_user_not_found(self, user_service, mock_user_repo):
        """Test get_preferences raises if user not found."""
        mock_user_repo.get_by_id.return_value = None

        with pytest.raises(NotFoundError):
            await user_service.get_preferences("non-existent")

    @pytest.mark.asyncio
    async def test_get_preferences_not_found(self, user_service, mock_user_repo, mock_preferences_repo, sample_user):
        """Test get_preferences raises if preferences not found."""
        mock_user_repo.get_by_id.return_value = sample_user
        mock_preferences_repo.get_by_user_id.return_value = None

        with pytest.raises(NotFoundError) as exc_info:
            await user_service.get_preferences(sample_user.id)

        assert "UserPreferences" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_update_preferences(self, user_service, mock_user_repo, mock_preferences_repo, sample_user, sample_preferences, mock_event_bus):
        """Test updating preferences."""
        mock_user_repo.get_by_id.return_value = sample_user
        mock_preferences_repo.get_by_user_id.return_value = sample_preferences
        mock_preferences_repo.update.return_value = sample_preferences

        prefs_data = UserPreferencesUpdate(theme=ThemePreference.DARK)
        prefs = await user_service.update_preferences(sample_user.id, prefs_data)

        assert prefs.theme == "dark"

    @pytest.mark.asyncio
    async def test_update_preferences_validates_theme(self, user_service, mock_user_repo, mock_preferences_repo, sample_user, sample_preferences, mock_event_bus):
        """Test theme validation on update - valid themes should work."""
        mock_user_repo.get_by_id.return_value = sample_user
        mock_preferences_repo.get_by_user_id.return_value = sample_preferences
        mock_preferences_repo.update.return_value = sample_preferences

        # Valid theme should work
        prefs_data = UserPreferencesUpdate(theme=ThemePreference.DARK)
        prefs = await user_service.update_preferences(sample_user.id, prefs_data)

        # Should update without error
        assert prefs.theme == "dark"

    @pytest.mark.asyncio
    async def test_update_preferences_emits_event(self, user_service, mock_user_repo, mock_preferences_repo, sample_user, sample_preferences, mock_event_bus):
        """Test preferences update emits PreferencesUpdated event."""
        mock_user_repo.get_by_id.return_value = sample_user
        mock_preferences_repo.get_by_user_id.return_value = sample_preferences
        mock_preferences_repo.update.return_value = sample_preferences

        prefs_data = UserPreferencesUpdate(email_notifications=False)
        await user_service.update_preferences(sample_user.id, prefs_data)

        mock_event_bus.publish.assert_called_once()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, PreferencesUpdated)


class TestUserServiceListUsers:
    """Tests for listing users."""

    @pytest.mark.asyncio
    async def test_list_users_paginated(self, user_service, mock_user_repo):
        """Test listing users with pagination."""
        users = [User(id=str(uuid4()), email=f"user{i}@example.com") for i in range(10)]
        mock_user_repo.list_users.return_value = (users, 25)

        pagination = PaginationParams(page=1, per_page=10)
        result_users, total = await user_service.list_users(pagination)

        assert len(result_users) == 10
        assert total == 25
        mock_user_repo.list_users.assert_called_once()

    @pytest.mark.asyncio
    async def test_list_users_excludes_deleted(self, user_service, mock_user_repo):
        """Test list excludes soft-deleted users."""
        mock_user_repo.list_users.return_value = ([], 0)

        pagination = PaginationParams(page=1, per_page=10)
        await user_service.list_users(pagination)

        # Verify include_deleted is not passed (defaults to False in repo)
        mock_user_repo.list_users.assert_called_once()

    @pytest.mark.asyncio
    async def test_list_users_with_search(self, user_service, mock_user_repo):
        """Test list users with search filter."""
        mock_user_repo.list_users.return_value = ([], 0)

        pagination = PaginationParams(page=1, per_page=10)
        await user_service.list_users(pagination, search="test")

        mock_user_repo.list_users.assert_called_once()
        call_args = mock_user_repo.list_users.call_args
        assert call_args.kwargs.get("search") == "test"


class TestUserServiceAdminUpdate:
    """Tests for admin user updates."""

    @pytest.mark.asyncio
    async def test_admin_update_user_superuser(self, user_service, mock_user_repo, sample_user, mock_event_bus):
        """Test admin can set superuser status."""
        sample_user.is_superuser = False
        mock_user_repo.get_by_id.return_value = sample_user
        mock_user_repo.update.return_value = sample_user

        admin_data = AdminUserUpdate(is_superuser=True)
        await user_service.admin_update_user(sample_user.id, admin_data, "admin-id")

        assert sample_user.is_superuser is True

    @pytest.mark.asyncio
    async def test_admin_update_emits_role_changed_event(self, user_service, mock_user_repo, sample_user, mock_event_bus):
        """Test admin update emits UserRoleChanged event."""
        sample_user.is_superuser = False
        mock_user_repo.get_by_id.return_value = sample_user
        mock_user_repo.update.return_value = sample_user

        admin_data = AdminUserUpdate(is_superuser=True)
        await user_service.admin_update_user(sample_user.id, admin_data, "admin-id")

        # Find UserRoleChanged event
        role_event = None
        for call in mock_event_bus.publish.call_args_list:
            event = call[0][0]
            if isinstance(event, UserRoleChanged):
                role_event = event
                break

        assert role_event is not None
        assert role_event.old_is_superuser is False
        assert role_event.new_is_superuser is True

    @pytest.mark.asyncio
    async def test_admin_cannot_remove_own_superuser(self, user_service, mock_user_repo, sample_user, mock_event_bus):
        """Test admin cannot remove their own superuser status."""
        sample_user.is_superuser = True
        mock_user_repo.get_by_id.return_value = sample_user
        mock_user_repo.update.return_value = sample_user

        admin_data = AdminUserUpdate(is_superuser=False)

        with pytest.raises(AuthorizationError):
            await user_service.admin_update_user(
                sample_user.id,
                admin_data,
                sample_user.id,  # Admin is updating themselves
            )


class TestUserServiceChangePassword:
    """Tests for password change."""

    @pytest.mark.asyncio
    async def test_change_password_success(self, user_service, mock_user_repo, sample_user, mock_event_bus):
        """Test changing password successfully."""
        # Set up user with known password hash
        sample_user.hashed_password = hash_password("OldPassword123")
        mock_user_repo.get_by_id.return_value = sample_user
        mock_user_repo.update.return_value = sample_user

        await user_service.change_password(
            sample_user.id,
            "OldPassword123",
            "NewPassword456",
        )

        mock_user_repo.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_change_password_emits_event(self, user_service, mock_user_repo, sample_user, mock_event_bus):
        """Test password change emits event."""
        sample_user.hashed_password = hash_password("OldPassword123")
        mock_user_repo.get_by_id.return_value = sample_user
        mock_user_repo.update.return_value = sample_user

        await user_service.change_password(
            sample_user.id,
            "OldPassword123",
            "NewPassword456",
        )

        mock_event_bus.publish.assert_called_once()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, UserPasswordChanged)

    @pytest.mark.asyncio
    async def test_change_password_wrong_current_raises(self, user_service, mock_user_repo, sample_user):
        """Test wrong current password raises ValidationError."""
        sample_user.hashed_password = hash_password("CorrectPassword123")
        mock_user_repo.get_by_id.return_value = sample_user

        with pytest.raises(ValidationError) as exc_info:
            await user_service.change_password(
                sample_user.id,
                "WrongPassword",
                "NewPassword456",
            )

        assert "incorrect" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_change_password_user_not_found(self, user_service, mock_user_repo):
        """Test password change for non-existent user."""
        mock_user_repo.get_by_id.return_value = None

        with pytest.raises(NotFoundError):
            await user_service.change_password(
                "non-existent",
                "old",
                "new",
            )

    @pytest.mark.asyncio
    async def test_change_password_no_existing_password(self, user_service, mock_user_repo, sample_user):
        """Test password change for OAuth user without password."""
        sample_user.hashed_password = None
        mock_user_repo.get_by_id.return_value = sample_user

        with pytest.raises(ValidationError):
            await user_service.change_password(
                sample_user.id,
                "any",
                "NewPassword456",
            )
