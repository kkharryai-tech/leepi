"""
Domain events for the authentication module.

These events are emitted when significant auth-related actions occur
and can be consumed by other modules for cross-domain communication.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any

from app.platform.events import DomainEvent


@dataclass
class UserRegistered(DomainEvent):
    """
    Emitted when a new user successfully registers.

    Subscribers might:
    - Create default organization
    - Send welcome email
    - Initialize user preferences
    - Track signup analytics
    """
    email: str = ""
    auth_provider: str = "email"  # "email", "google", "github", etc.

    @property
    def event_type(self) -> str:
        return "user.registered"


@dataclass
class UserLoggedIn(DomainEvent):
    """
    Emitted when a user successfully logs in.

    Subscribers might:
    - Update last login timestamp
    - Track login analytics
    - Check for suspicious activity
    - Send login notification email
    """
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None
    auth_method: str = "password"  # "password", "magic_link", "oauth"

    @property
    def event_type(self) -> str:
        return "user.logged_in"


@dataclass
class UserLoggedOut(DomainEvent):
    """
    Emitted when a user logs out.

    Subscribers might:
    - Track session duration
    - Clean up user-specific caches
    """
    session_duration_seconds: Optional[int] = None

    @property
    def event_type(self) -> str:
        return "user.logged_out"


@dataclass
class TokenRefreshed(DomainEvent):
    """
    Emitted when a user's access token is refreshed.

    Useful for:
    - Tracking active sessions
    - Detecting token refresh patterns
    """
    old_token_id: Optional[str] = None
    new_token_id: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "token.refreshed"


@dataclass
class MagicLinkSent(DomainEvent):
    """
    Emitted when a magic link is sent to a user.

    Subscribers might:
    - Track magic link usage
    - Monitor for abuse
    """
    email: str = ""
    expires_at: Optional[datetime] = None

    @property
    def event_type(self) -> str:
        return "magic_link.sent"


@dataclass
class MagicLinkVerified(DomainEvent):
    """
    Emitted when a magic link is successfully verified.
    """
    email: str = ""

    @property
    def event_type(self) -> str:
        return "magic_link.verified"


@dataclass
class PasswordChanged(DomainEvent):
    """
    Emitted when a user changes their password.

    Subscribers might:
    - Send password change confirmation email
    - Invalidate all other sessions (handled by auth service)
    - Log security event
    """
    triggered_by: str = "user"  # "user", "admin", "reset"

    @property
    def event_type(self) -> str:
        return "password.changed"


@dataclass
class PasswordResetRequested(DomainEvent):
    """
    Emitted when a password reset is requested.

    Subscribers might:
    - Send reset email
    - Track reset request frequency
    """
    email: str = ""
    expires_at: Optional[datetime] = None

    @property
    def event_type(self) -> str:
        return "password.reset_requested"


@dataclass
class PasswordResetCompleted(DomainEvent):
    """
    Emitted when a password reset is completed successfully.
    """

    @property
    def event_type(self) -> str:
        return "password.reset_completed"


@dataclass
class OAuthConnected(DomainEvent):
    """
    Emitted when a user connects an OAuth provider.

    Subscribers might:
    - Import user profile data
    - Sync contacts/documents
    """
    provider: str = ""  # "google", "github", etc.
    provider_user_id: str = ""

    @property
    def event_type(self) -> str:
        return "oauth.connected"


@dataclass
class OAuthDisconnected(DomainEvent):
    """
    Emitted when a user disconnects an OAuth provider.
    """
    provider: str = ""

    @property
    def event_type(self) -> str:
        return "oauth.disconnected"


@dataclass
class LoginFailed(DomainEvent):
    """
    Emitted when a login attempt fails.

    Subscribers might:
    - Track failed attempts for rate limiting
    - Send security alert after multiple failures
    - Log security event
    """
    email: str = ""
    reason: str = ""  # "invalid_password", "user_not_found", "inactive_user"
    ip_address: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "login.failed"


@dataclass
class AllSessionsRevoked(DomainEvent):
    """
    Emitted when all user sessions are revoked.

    This typically happens during:
    - Password change
    - Security incident response
    - Admin action
    """
    reason: str = ""  # "password_change", "security_incident", "admin_action"

    @property
    def event_type(self) -> str:
        return "sessions.all_revoked"
