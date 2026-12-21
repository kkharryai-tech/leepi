"""
Tests for user domain events.

Tests all domain events emitted by the users module.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from app.identity.users.events import (
    UserCreated,
    UserUpdated,
    UserDeleted,
    UserVerified,
    UserActivated,
    UserDeactivated,
    ProfileUpdated,
    PreferencesUpdated,
    UserPasswordChanged,
    UserRoleChanged,
)


class TestUserCreatedEvent:
    """Tests for UserCreated event."""

    def test_user_created_event_basic(self):
        """Test creating a UserCreated event with required fields."""
        event = UserCreated(
            user_id="user-123",
            email="test@example.com",
            org_id="org-456",
        )

        assert event.user_id == "user-123"
        assert event.email == "test@example.com"
        assert event.org_id == "org-456"
        assert event.event_type == "user.created"

    def test_user_created_event_with_display_name(self):
        """Test UserCreated event with optional display_name."""
        event = UserCreated(
            user_id="user-123",
            email="test@example.com",
            display_name="Test User",
        )

        assert event.display_name == "Test User"
        assert event.event_type == "user.created"

    def test_user_created_event_with_auth_provider(self):
        """Test UserCreated event with different auth providers."""
        event = UserCreated(
            user_id="user-123",
            email="test@example.com",
            auth_provider="google",
        )

        assert event.auth_provider == "google"

    def test_user_created_event_default_auth_provider(self):
        """Test UserCreated event defaults to email auth provider."""
        event = UserCreated(
            user_id="user-123",
            email="test@example.com",
        )

        assert event.auth_provider == "email"

    def test_user_created_event_has_event_id(self):
        """Test UserCreated event generates unique event_id."""
        event1 = UserCreated(user_id="user-1", email="test1@example.com")
        event2 = UserCreated(user_id="user-2", email="test2@example.com")

        assert event1.event_id != event2.event_id

    def test_user_created_event_has_timestamp(self):
        """Test UserCreated event has timestamp."""
        event = UserCreated(user_id="user-123", email="test@example.com")

        assert event.timestamp is not None
        assert isinstance(event.timestamp, datetime)

    def test_user_created_event_to_dict(self):
        """Test UserCreated event serialization."""
        event = UserCreated(
            user_id="user-123",
            email="test@example.com",
            org_id="org-456",
            display_name="Test User",
            auth_provider="email",
        )

        data = event.to_dict()

        assert data["event_type"] == "user.created"
        assert data["user_id"] == "user-123"
        assert data["email"] == "test@example.com"
        assert data["org_id"] == "org-456"
        assert data["display_name"] == "Test User"
        assert data["auth_provider"] == "email"
        assert "timestamp" in data
        assert "event_id" in data


class TestUserUpdatedEvent:
    """Tests for UserUpdated event."""

    def test_user_updated_event_basic(self):
        """Test UserUpdated event with changed fields."""
        event = UserUpdated(
            user_id="user-123",
            changed_fields=["email", "is_active"],
            old_values={"email": "old@example.com", "is_active": True},
            new_values={"email": "new@example.com", "is_active": False},
        )

        assert event.user_id == "user-123"
        assert event.changed_fields == ["email", "is_active"]
        assert event.old_values["email"] == "old@example.com"
        assert event.new_values["email"] == "new@example.com"

    def test_user_updated_event_type(self):
        """Test UserUpdated event has correct type."""
        event = UserUpdated(user_id="user-123")

        assert event.event_type == "user.updated"

    def test_user_updated_event_empty_changes(self):
        """Test UserUpdated event with empty changes list."""
        event = UserUpdated(
            user_id="user-123",
            changed_fields=[],
            old_values={},
            new_values={},
        )

        assert event.changed_fields == []

    def test_user_updated_event_to_dict(self):
        """Test UserUpdated event serialization."""
        event = UserUpdated(
            user_id="user-123",
            changed_fields=["email"],
            old_values={"email": "old@example.com"},
            new_values={"email": "new@example.com"},
        )

        data = event.to_dict()

        assert data["event_type"] == "user.updated"
        assert data["changed_fields"] == ["email"]
        assert data["old_values"] == {"email": "old@example.com"}
        assert data["new_values"] == {"email": "new@example.com"}


class TestUserDeletedEvent:
    """Tests for UserDeleted event."""

    def test_user_deleted_event_basic(self):
        """Test UserDeleted event."""
        event = UserDeleted(
            user_id="user-123",
            email="test@example.com",
        )

        assert event.user_id == "user-123"
        assert event.email == "test@example.com"
        assert event.event_type == "user.deleted"

    def test_user_deleted_event_with_reason(self):
        """Test UserDeleted event with deletion reason."""
        event = UserDeleted(
            user_id="user-123",
            email="test@example.com",
            deletion_reason="User requested account deletion",
        )

        assert event.deletion_reason == "User requested account deletion"

    def test_user_deleted_event_without_reason(self):
        """Test UserDeleted event without deletion reason."""
        event = UserDeleted(
            user_id="user-123",
            email="test@example.com",
        )

        assert event.deletion_reason is None

    def test_user_deleted_event_to_dict(self):
        """Test UserDeleted event serialization."""
        event = UserDeleted(
            user_id="user-123",
            email="test@example.com",
            deletion_reason="self_deletion",
        )

        data = event.to_dict()

        assert data["event_type"] == "user.deleted"
        assert data["email"] == "test@example.com"
        assert data["deletion_reason"] == "self_deletion"


class TestUserVerifiedEvent:
    """Tests for UserVerified event."""

    def test_user_verified_event(self):
        """Test UserVerified event."""
        event = UserVerified(
            user_id="user-123",
            email="test@example.com",
        )

        assert event.user_id == "user-123"
        assert event.email == "test@example.com"
        assert event.event_type == "user.verified"


class TestUserActivatedEvent:
    """Tests for UserActivated event."""

    def test_user_activated_event(self):
        """Test UserActivated event."""
        event = UserActivated(user_id="user-123")

        assert event.user_id == "user-123"
        assert event.event_type == "user.activated"


class TestUserDeactivatedEvent:
    """Tests for UserDeactivated event."""

    def test_user_deactivated_event(self):
        """Test UserDeactivated event."""
        event = UserDeactivated(
            user_id="user-123",
            reason="admin_action",
        )

        assert event.user_id == "user-123"
        assert event.reason == "admin_action"
        assert event.event_type == "user.deactivated"

    def test_user_deactivated_event_without_reason(self):
        """Test UserDeactivated event without reason."""
        event = UserDeactivated(user_id="user-123")

        assert event.reason is None


class TestProfileUpdatedEvent:
    """Tests for ProfileUpdated event."""

    def test_profile_updated_event(self):
        """Test ProfileUpdated event."""
        event = ProfileUpdated(
            user_id="user-123",
            changed_fields=["display_name", "bio"],
            old_values={"display_name": "Old Name", "bio": "Old bio"},
            new_values={"display_name": "New Name", "bio": "New bio"},
        )

        assert event.user_id == "user-123"
        assert event.changed_fields == ["display_name", "bio"]
        assert event.event_type == "user.profile.updated"

    def test_profile_updated_event_to_dict(self):
        """Test ProfileUpdated event serialization."""
        event = ProfileUpdated(
            user_id="user-123",
            changed_fields=["display_name"],
        )

        data = event.to_dict()

        assert data["event_type"] == "user.profile.updated"
        assert data["changed_fields"] == ["display_name"]


class TestPreferencesUpdatedEvent:
    """Tests for PreferencesUpdated event."""

    def test_preferences_updated_event(self):
        """Test PreferencesUpdated event."""
        event = PreferencesUpdated(
            user_id="user-123",
            changed_fields=["theme", "email_notifications"],
            old_values={"theme": "light", "email_notifications": True},
            new_values={"theme": "dark", "email_notifications": False},
        )

        assert event.user_id == "user-123"
        assert event.changed_fields == ["theme", "email_notifications"]
        assert event.event_type == "user.preferences.updated"


class TestUserPasswordChangedEvent:
    """Tests for UserPasswordChanged event."""

    def test_user_password_changed_event(self):
        """Test UserPasswordChanged event."""
        event = UserPasswordChanged(user_id="user-123")

        assert event.user_id == "user-123"
        assert event.event_type == "user.password.changed"

    def test_user_password_changed_event_does_not_contain_password(self):
        """Test UserPasswordChanged event does not expose password."""
        event = UserPasswordChanged(user_id="user-123")

        data = event.to_dict()

        # Ensure no password-related fields exist
        assert "password" not in data
        assert "new_password" not in data
        assert "old_password" not in data
        assert "hashed_password" not in data


class TestUserRoleChangedEvent:
    """Tests for UserRoleChanged event."""

    def test_user_role_changed_event_promotion(self):
        """Test UserRoleChanged event for promotion to superuser."""
        event = UserRoleChanged(
            user_id="user-123",
            old_is_superuser=False,
            new_is_superuser=True,
        )

        assert event.user_id == "user-123"
        assert event.old_is_superuser is False
        assert event.new_is_superuser is True
        assert event.event_type == "user.role.changed"

    def test_user_role_changed_event_demotion(self):
        """Test UserRoleChanged event for demotion from superuser."""
        event = UserRoleChanged(
            user_id="user-123",
            old_is_superuser=True,
            new_is_superuser=False,
        )

        assert event.old_is_superuser is True
        assert event.new_is_superuser is False

    def test_user_role_changed_event_to_dict(self):
        """Test UserRoleChanged event serialization."""
        event = UserRoleChanged(
            user_id="user-123",
            old_is_superuser=False,
            new_is_superuser=True,
        )

        data = event.to_dict()

        assert data["event_type"] == "user.role.changed"
        assert data["old_is_superuser"] is False
        assert data["new_is_superuser"] is True


class TestEventMetadata:
    """Tests for common event metadata fields."""

    def test_event_has_correlation_id(self):
        """Test events can have correlation_id for tracing."""
        correlation_id = str(uuid4())
        event = UserCreated(
            user_id="user-123",
            email="test@example.com",
            correlation_id=correlation_id,
        )

        assert event.correlation_id == correlation_id

    def test_event_metadata_field(self):
        """Test events can have arbitrary metadata."""
        event = UserCreated(
            user_id="user-123",
            email="test@example.com",
            metadata={"source": "api", "ip_address": "192.168.1.1"},
        )

        assert event.metadata["source"] == "api"
        assert event.metadata["ip_address"] == "192.168.1.1"

    def test_event_default_metadata_is_empty_dict(self):
        """Test events have empty metadata by default."""
        event = UserCreated(user_id="user-123", email="test@example.com")

        assert event.metadata == {}
