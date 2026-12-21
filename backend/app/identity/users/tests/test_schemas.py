"""
Tests for user Pydantic schemas.

Tests validation logic for all request/response schemas.
"""

import pytest
from datetime import datetime
from pydantic import ValidationError

from app.identity.users.schemas import (
    UserCreate,
    UserUpdate,
    AdminUserUpdate,
    UserResponse,
    UserListResponse,
    CurrentUserResponse,
    UserProfileUpdate,
    UserProfileResponse,
    UserPreferencesUpdate,
    UserPreferencesResponse,
    ThemePreference,
    PasswordChange,
)


class TestUserCreateSchema:
    """Tests for UserCreate schema."""

    def test_user_create_valid(self):
        """Test valid UserCreate schema."""
        data = UserCreate(
            email="test@example.com",
            password="Password123",
            display_name="Test User",
        )

        assert data.email == "test@example.com"
        assert data.password == "Password123"
        assert data.display_name == "Test User"

    def test_user_create_email_validation(self):
        """Test UserCreate rejects invalid email."""
        with pytest.raises(ValidationError) as exc_info:
            UserCreate(
                email="invalid-email",
                password="Password123",
            )

        assert "email" in str(exc_info.value)

    def test_user_create_email_normalization(self):
        """Test email is accepted with various formats."""
        data = UserCreate(
            email="TEST@EXAMPLE.COM",
            password="Password123",
        )

        # EmailStr normalizes domain to lowercase
        # Local part case is preserved, domain is lowercased
        assert data.email == "TEST@example.com"

    def test_user_create_password_too_short(self):
        """Test UserCreate rejects password shorter than 8 characters."""
        with pytest.raises(ValidationError) as exc_info:
            UserCreate(
                email="test@example.com",
                password="Pass1",  # Too short
            )

        errors = exc_info.value.errors()
        assert any("8 characters" in str(e) for e in errors)

    def test_user_create_password_no_uppercase(self):
        """Test UserCreate rejects password without uppercase."""
        with pytest.raises(ValidationError) as exc_info:
            UserCreate(
                email="test@example.com",
                password="password123",
            )

        errors = exc_info.value.errors()
        assert any("uppercase" in str(e).lower() for e in errors)

    def test_user_create_password_no_lowercase(self):
        """Test UserCreate rejects password without lowercase."""
        with pytest.raises(ValidationError) as exc_info:
            UserCreate(
                email="test@example.com",
                password="PASSWORD123",
            )

        errors = exc_info.value.errors()
        assert any("lowercase" in str(e).lower() for e in errors)

    def test_user_create_password_no_digit(self):
        """Test UserCreate rejects password without digit."""
        with pytest.raises(ValidationError) as exc_info:
            UserCreate(
                email="test@example.com",
                password="Passwordabc",
            )

        errors = exc_info.value.errors()
        assert any("digit" in str(e).lower() for e in errors)

    def test_user_create_password_nullable_for_oauth(self):
        """Test UserCreate allows null password for OAuth users."""
        data = UserCreate(
            email="test@example.com",
            password=None,
            auth_provider="google",
        )

        assert data.password is None
        assert data.auth_provider == "google"

    def test_user_create_default_auth_provider(self):
        """Test UserCreate defaults to email auth provider."""
        data = UserCreate(
            email="test@example.com",
            password="Password123",
        )

        assert data.auth_provider == "email"

    def test_user_create_display_name_max_length(self):
        """Test UserCreate display_name max length."""
        long_name = "a" * 101  # 101 characters

        with pytest.raises(ValidationError) as exc_info:
            UserCreate(
                email="test@example.com",
                password="Password123",
                display_name=long_name,
            )

        errors = exc_info.value.errors()
        assert any("display_name" in str(e) for e in errors)


class TestUserUpdateSchema:
    """Tests for UserUpdate schema."""

    def test_user_update_valid(self):
        """Test valid UserUpdate schema."""
        data = UserUpdate(
            email="new@example.com",
            is_active=False,
        )

        assert data.email == "new@example.com"
        assert data.is_active is False

    def test_user_update_partial(self):
        """Test UserUpdate allows partial data."""
        data = UserUpdate(is_active=False)

        assert data.is_active is False
        assert data.email is None
        assert data.is_verified is None

    def test_user_update_empty(self):
        """Test UserUpdate allows empty update."""
        data = UserUpdate()

        assert data.email is None
        assert data.is_active is None
        assert data.is_verified is None

    def test_user_update_forbids_extra_fields(self):
        """Test UserUpdate rejects extra fields."""
        with pytest.raises(ValidationError):
            UserUpdate(
                email="test@example.com",
                unknown_field="value",  # Extra field
            )


class TestAdminUserUpdateSchema:
    """Tests for AdminUserUpdate schema."""

    def test_admin_user_update_with_superuser(self):
        """Test AdminUserUpdate can set is_superuser."""
        data = AdminUserUpdate(is_superuser=True)

        assert data.is_superuser is True

    def test_admin_user_update_inherits_user_update(self):
        """Test AdminUserUpdate inherits from UserUpdate."""
        data = AdminUserUpdate(
            email="admin@example.com",
            is_active=True,
            is_superuser=True,
        )

        assert data.email == "admin@example.com"
        assert data.is_active is True
        assert data.is_superuser is True


class TestUserResponseSchema:
    """Tests for UserResponse schema."""

    def test_user_response_from_attributes(self):
        """Test UserResponse can be created from ORM model."""

        class MockUser:
            id = "user-123"
            email = "test@example.com"
            is_active = True
            is_verified = False
            is_superuser = False
            created_at = datetime.utcnow()
            updated_at = None

        data = UserResponse.model_validate(MockUser())

        assert data.id == "user-123"
        assert data.email == "test@example.com"

    def test_user_response_excludes_password(self):
        """Test UserResponse does not include password."""
        data = UserResponse(
            id="user-123",
            email="test@example.com",
            is_active=True,
            is_verified=False,
            is_superuser=False,
            created_at=datetime.utcnow(),
        )

        # Convert to dict and check no password field
        data_dict = data.model_dump()
        assert "password" not in data_dict
        assert "hashed_password" not in data_dict


class TestUserListResponseSchema:
    """Tests for UserListResponse schema."""

    def test_user_list_response(self):
        """Test UserListResponse schema."""
        data = UserListResponse(
            id="user-123",
            email="test@example.com",
            is_active=True,
            is_verified=False,
            created_at=datetime.utcnow(),
        )

        assert data.id == "user-123"
        assert data.email == "test@example.com"


class TestUserProfileUpdateSchema:
    """Tests for UserProfileUpdate schema."""

    def test_profile_update_valid(self):
        """Test valid profile update."""
        data = UserProfileUpdate(
            display_name="New Name",
            bio="My bio",
            timezone="America/New_York",
        )

        assert data.display_name == "New Name"
        assert data.bio == "My bio"
        assert data.timezone == "America/New_York"

    def test_profile_update_display_name_max_length(self):
        """Test display_name max length validation."""
        long_name = "a" * 101

        with pytest.raises(ValidationError):
            UserProfileUpdate(display_name=long_name)

    def test_profile_update_display_name_at_max_length(self):
        """Test display_name at exact max length."""
        name_100 = "a" * 100
        data = UserProfileUpdate(display_name=name_100)

        assert len(data.display_name) == 100

    def test_profile_update_bio_max_length(self):
        """Test bio max length validation."""
        long_bio = "a" * 501

        with pytest.raises(ValidationError):
            UserProfileUpdate(bio=long_bio)

    def test_profile_update_bio_at_max_length(self):
        """Test bio at exact max length."""
        bio_500 = "a" * 500
        data = UserProfileUpdate(bio=bio_500)

        assert len(data.bio) == 500

    def test_profile_update_partial(self):
        """Test partial profile update."""
        data = UserProfileUpdate(display_name="New Name")

        assert data.display_name == "New Name"
        assert data.bio is None
        assert data.timezone is None

    def test_profile_update_forbids_extra_fields(self):
        """Test profile update rejects extra fields."""
        with pytest.raises(ValidationError):
            UserProfileUpdate(
                display_name="Name",
                unknown_field="value",
            )


class TestUserProfileResponseSchema:
    """Tests for UserProfileResponse schema."""

    def test_profile_response(self):
        """Test profile response schema."""
        data = UserProfileResponse(
            id="profile-123",
            user_id="user-456",
            display_name="Test User",
            avatar_url="https://example.com/avatar.jpg",
            bio="My bio",
            timezone="UTC",
            language="en",
            created_at=datetime.utcnow(),
        )

        assert data.id == "profile-123"
        assert data.user_id == "user-456"
        assert data.display_name == "Test User"


class TestUserPreferencesUpdateSchema:
    """Tests for UserPreferencesUpdate schema."""

    def test_preferences_update_valid(self):
        """Test valid preferences update."""
        data = UserPreferencesUpdate(
            theme=ThemePreference.DARK,
            email_notifications=False,
        )

        assert data.theme == ThemePreference.DARK
        assert data.email_notifications is False

    def test_preferences_update_theme_enum(self):
        """Test theme enum validation."""
        # Valid themes
        for theme in [ThemePreference.LIGHT, ThemePreference.DARK, ThemePreference.SYSTEM]:
            data = UserPreferencesUpdate(theme=theme)
            assert data.theme == theme

    def test_preferences_update_invalid_theme_string(self):
        """Test invalid theme value is rejected."""
        with pytest.raises(ValidationError):
            UserPreferencesUpdate(theme="invalid_theme")

    def test_preferences_update_theme_from_string(self):
        """Test theme can be set from valid string."""
        data = UserPreferencesUpdate(theme="dark")

        assert data.theme == ThemePreference.DARK

    def test_preferences_update_partial(self):
        """Test partial preferences update."""
        data = UserPreferencesUpdate(sidebar_collapsed=True)

        assert data.sidebar_collapsed is True
        assert data.theme is None
        assert data.email_notifications is None

    def test_preferences_update_forbids_extra_fields(self):
        """Test preferences update rejects extra fields."""
        with pytest.raises(ValidationError):
            UserPreferencesUpdate(
                theme=ThemePreference.DARK,
                unknown_field="value",
            )


class TestUserPreferencesResponseSchema:
    """Tests for UserPreferencesResponse schema."""

    def test_preferences_response(self):
        """Test preferences response schema."""
        data = UserPreferencesResponse(
            id="prefs-123",
            user_id="user-456",
            theme=ThemePreference.SYSTEM,
            email_notifications=True,
            keyboard_shortcuts_enabled=True,
            default_llm_provider=None,
            sidebar_collapsed=False,
            created_at=datetime.utcnow(),
        )

        assert data.id == "prefs-123"
        assert data.user_id == "user-456"
        assert data.theme == ThemePreference.SYSTEM


class TestPasswordChangeSchema:
    """Tests for PasswordChange schema."""

    def test_password_change_valid(self):
        """Test valid password change."""
        data = PasswordChange(
            current_password="OldPassword123",
            new_password="NewPassword456",
        )

        assert data.current_password == "OldPassword123"
        assert data.new_password == "NewPassword456"

    def test_password_change_new_password_validation(self):
        """Test new password must meet strength requirements."""
        with pytest.raises(ValidationError):
            PasswordChange(
                current_password="current",
                new_password="weak",  # Too weak
            )

    def test_password_change_current_password_required(self):
        """Test current password is required."""
        with pytest.raises(ValidationError):
            PasswordChange(new_password="NewPassword123")

    def test_password_change_new_password_no_uppercase(self):
        """Test new password requires uppercase."""
        with pytest.raises(ValidationError):
            PasswordChange(
                current_password="current",
                new_password="newpassword123",
            )

    def test_password_change_new_password_no_lowercase(self):
        """Test new password requires lowercase."""
        with pytest.raises(ValidationError):
            PasswordChange(
                current_password="current",
                new_password="NEWPASSWORD123",
            )

    def test_password_change_new_password_no_digit(self):
        """Test new password requires digit."""
        with pytest.raises(ValidationError):
            PasswordChange(
                current_password="current",
                new_password="NewPasswordABC",
            )


class TestThemePreferenceEnum:
    """Tests for ThemePreference enum."""

    def test_theme_preference_values(self):
        """Test ThemePreference enum values."""
        assert ThemePreference.LIGHT.value == "light"
        assert ThemePreference.DARK.value == "dark"
        assert ThemePreference.SYSTEM.value == "system"

    def test_theme_preference_from_string(self):
        """Test creating ThemePreference from string."""
        assert ThemePreference("light") == ThemePreference.LIGHT
        assert ThemePreference("dark") == ThemePreference.DARK
        assert ThemePreference("system") == ThemePreference.SYSTEM

    def test_theme_preference_invalid_string(self):
        """Test invalid theme string raises error."""
        with pytest.raises(ValueError):
            ThemePreference("invalid")


class TestCurrentUserResponseSchema:
    """Tests for CurrentUserResponse schema."""

    def test_current_user_response_with_profile_and_preferences(self):
        """Test CurrentUserResponse includes profile and preferences."""
        profile = UserProfileResponse(
            id="profile-123",
            user_id="user-456",
            display_name="Test User",
            timezone="UTC",
            language="en",
            created_at=datetime.utcnow(),
        )

        preferences = UserPreferencesResponse(
            id="prefs-123",
            user_id="user-456",
            theme=ThemePreference.DARK,
            email_notifications=True,
            keyboard_shortcuts_enabled=True,
            sidebar_collapsed=False,
            created_at=datetime.utcnow(),
        )

        data = CurrentUserResponse(
            id="user-456",
            email="test@example.com",
            is_active=True,
            is_verified=True,
            is_superuser=False,
            created_at=datetime.utcnow(),
            profile=profile,
            preferences=preferences,
        )

        assert data.profile.display_name == "Test User"
        assert data.preferences.theme == ThemePreference.DARK

    def test_current_user_response_without_optional_fields(self):
        """Test CurrentUserResponse without profile/preferences."""
        data = CurrentUserResponse(
            id="user-456",
            email="test@example.com",
            is_active=True,
            is_verified=True,
            is_superuser=False,
            created_at=datetime.utcnow(),
        )

        assert data.profile is None
        assert data.preferences is None
