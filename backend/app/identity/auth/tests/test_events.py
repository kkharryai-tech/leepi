"""
Tests for authentication domain events.

Verifies that domain events are correctly structured and serializable.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from app.identity.auth.events import (
    UserRegistered,
    UserLoggedIn,
    UserLoggedOut,
    TokenRefreshed,
    MagicLinkSent,
    MagicLinkVerified,
    PasswordChanged,
    PasswordResetRequested,
    PasswordResetCompleted,
    OAuthConnected,
    OAuthDisconnected,
    LoginFailed,
    AllSessionsRevoked,
)


class TestUserRegisteredEvent:
    """Tests for UserRegistered event."""

    def test_user_registered_event_creation(self):
        """Test UserRegistered event creation with all fields."""
        event = UserRegistered(
            user_id="user-123",
            email="test@example.com",
            auth_provider="email",
        )

        assert event.user_id == "user-123"
        assert event.email == "test@example.com"
        assert event.auth_provider == "email"
        assert event.event_type == "user.registered"

    def test_user_registered_event_default_provider(self):
        """Test UserRegistered event defaults to email provider."""
        event = UserRegistered(
            user_id="user-123",
            email="test@example.com",
        )

        assert event.auth_provider == "email"

    def test_user_registered_event_serialization(self):
        """Test UserRegistered event can be serialized to dict."""
        event = UserRegistered(
            user_id="user-123",
            email="test@example.com",
            auth_provider="google",
        )

        data = event.to_dict()

        assert data["event_type"] == "user.registered"
        assert data["email"] == "test@example.com"
        assert data["auth_provider"] == "google"
        assert "event_id" in data
        assert "timestamp" in data


class TestUserLoggedInEvent:
    """Tests for UserLoggedIn event."""

    def test_user_logged_in_event_creation(self):
        """Test UserLoggedIn event creation."""
        event = UserLoggedIn(
            user_id="user-123",
            ip_address="192.168.1.1",
            user_agent="Mozilla/5.0",
            auth_method="password",
        )

        assert event.user_id == "user-123"
        assert event.ip_address == "192.168.1.1"
        assert event.user_agent == "Mozilla/5.0"
        assert event.auth_method == "password"
        assert event.event_type == "user.logged_in"

    def test_user_logged_in_event_includes_ip_and_user_agent(self):
        """Test UserLoggedIn event includes IP and user agent."""
        event = UserLoggedIn(
            user_id="user-123",
            ip_address="10.0.0.1",
            user_agent="TestBrowser/1.0",
        )

        data = event.to_dict()
        assert data["ip_address"] == "10.0.0.1"
        assert data["user_agent"] == "TestBrowser/1.0"


class TestUserLoggedOutEvent:
    """Tests for UserLoggedOut event."""

    def test_user_logged_out_event_creation(self):
        """Test UserLoggedOut event creation."""
        event = UserLoggedOut(
            user_id="user-123",
            session_duration_seconds=3600,
        )

        assert event.user_id == "user-123"
        assert event.session_duration_seconds == 3600
        assert event.event_type == "user.logged_out"

    def test_user_logged_out_event_optional_duration(self):
        """Test UserLoggedOut event with optional session duration."""
        event = UserLoggedOut(user_id="user-123")

        assert event.session_duration_seconds is None


class TestTokenRefreshedEvent:
    """Tests for TokenRefreshed event."""

    def test_token_refreshed_event_creation(self):
        """Test TokenRefreshed event creation."""
        event = TokenRefreshed(
            user_id="user-123",
            old_token_id="old-token-id",
            new_token_id="new-token-id",
        )

        assert event.user_id == "user-123"
        assert event.old_token_id == "old-token-id"
        assert event.new_token_id == "new-token-id"
        assert event.event_type == "token.refreshed"


class TestMagicLinkEvents:
    """Tests for magic link events."""

    def test_magic_link_sent_event_creation(self):
        """Test MagicLinkSent event creation."""
        expires = datetime.utcnow()
        event = MagicLinkSent(
            user_id="user-123",
            email="test@example.com",
            expires_at=expires,
        )

        assert event.email == "test@example.com"
        assert event.expires_at == expires
        assert event.event_type == "magic_link.sent"

    def test_magic_link_verified_event_creation(self):
        """Test MagicLinkVerified event creation."""
        event = MagicLinkVerified(
            user_id="user-123",
            email="test@example.com",
        )

        assert event.email == "test@example.com"
        assert event.event_type == "magic_link.verified"


class TestPasswordEvents:
    """Tests for password-related events."""

    def test_password_changed_event_creation(self):
        """Test PasswordChanged event creation."""
        event = PasswordChanged(
            user_id="user-123",
            triggered_by="user",
        )

        assert event.user_id == "user-123"
        assert event.triggered_by == "user"
        assert event.event_type == "password.changed"

    def test_password_changed_event_admin_triggered(self):
        """Test PasswordChanged event triggered by admin."""
        event = PasswordChanged(
            user_id="user-123",
            triggered_by="admin",
        )

        assert event.triggered_by == "admin"

    def test_password_reset_requested_event_creation(self):
        """Test PasswordResetRequested event creation."""
        expires = datetime.utcnow()
        event = PasswordResetRequested(
            user_id="user-123",
            email="test@example.com",
            expires_at=expires,
        )

        assert event.email == "test@example.com"
        assert event.expires_at == expires
        assert event.event_type == "password.reset_requested"

    def test_password_reset_completed_event_creation(self):
        """Test PasswordResetCompleted event creation."""
        event = PasswordResetCompleted(user_id="user-123")

        assert event.user_id == "user-123"
        assert event.event_type == "password.reset_completed"


class TestOAuthEvents:
    """Tests for OAuth-related events."""

    def test_oauth_connected_event_creation(self):
        """Test OAuthConnected event creation."""
        event = OAuthConnected(
            user_id="user-123",
            provider="google",
            provider_user_id="google-123",
        )

        assert event.provider == "google"
        assert event.provider_user_id == "google-123"
        assert event.event_type == "oauth.connected"

    def test_oauth_disconnected_event_creation(self):
        """Test OAuthDisconnected event creation."""
        event = OAuthDisconnected(
            user_id="user-123",
            provider="github",
        )

        assert event.provider == "github"
        assert event.event_type == "oauth.disconnected"


class TestLoginFailedEvent:
    """Tests for LoginFailed event."""

    def test_login_failed_event_creation(self):
        """Test LoginFailed event creation."""
        event = LoginFailed(
            email="test@example.com",
            reason="invalid_password",
            ip_address="192.168.1.1",
        )

        assert event.email == "test@example.com"
        assert event.reason == "invalid_password"
        assert event.ip_address == "192.168.1.1"
        assert event.event_type == "login.failed"

    def test_login_failed_event_reasons(self):
        """Test LoginFailed event with different reasons."""
        reasons = ["invalid_password", "user_not_found", "inactive_user"]

        for reason in reasons:
            event = LoginFailed(email="test@example.com", reason=reason)
            assert event.reason == reason


class TestAllSessionsRevokedEvent:
    """Tests for AllSessionsRevoked event."""

    def test_all_sessions_revoked_event_creation(self):
        """Test AllSessionsRevoked event creation."""
        event = AllSessionsRevoked(
            user_id="user-123",
            reason="password_change",
        )

        assert event.user_id == "user-123"
        assert event.reason == "password_change"
        assert event.event_type == "sessions.all_revoked"

    def test_all_sessions_revoked_event_reasons(self):
        """Test AllSessionsRevoked event with different reasons."""
        reasons = ["password_change", "security_incident", "admin_action"]

        for reason in reasons:
            event = AllSessionsRevoked(user_id="user-123", reason=reason)
            assert event.reason == reason


class TestEventSerialization:
    """Tests for event serialization."""

    def test_all_events_have_event_id(self):
        """Test all events have a unique event_id."""
        events = [
            UserRegistered(email="test@example.com"),
            UserLoggedIn(),
            UserLoggedOut(),
            TokenRefreshed(),
            MagicLinkSent(email="test@example.com"),
            PasswordChanged(),
            LoginFailed(email="test@example.com"),
        ]

        event_ids = [e.event_id for e in events]
        assert len(set(event_ids)) == len(events)  # All unique

    def test_all_events_have_timestamp(self):
        """Test all events have a timestamp."""
        events = [
            UserRegistered(email="test@example.com"),
            UserLoggedIn(),
            UserLoggedOut(),
        ]

        for event in events:
            assert event.timestamp is not None
            assert isinstance(event.timestamp, datetime)

    def test_events_support_org_context(self):
        """Test events can include organization context."""
        event = UserLoggedIn(
            user_id="user-123",
            org_id="org-456",
        )

        assert event.org_id == "org-456"
        data = event.to_dict()
        assert data["org_id"] == "org-456"

    def test_events_support_correlation_id(self):
        """Test events can include correlation ID for tracing."""
        correlation_id = str(uuid4())
        event = UserLoggedIn(
            user_id="user-123",
            correlation_id=correlation_id,
        )

        assert event.correlation_id == correlation_id
        data = event.to_dict()
        assert data["correlation_id"] == correlation_id

    def test_events_support_metadata(self):
        """Test events can include arbitrary metadata."""
        event = UserLoggedIn(
            user_id="user-123",
            metadata={"source": "mobile_app", "version": "1.0.0"},
        )

        assert event.metadata["source"] == "mobile_app"
        data = event.to_dict()
        assert data["metadata"]["source"] == "mobile_app"
