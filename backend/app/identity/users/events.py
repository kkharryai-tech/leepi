"""
Domain events for the users module.

These events are emitted when significant changes occur in the user domain.
Other modules can subscribe to these events for cross-domain communication.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

from app.platform.events.base import DomainEvent


@dataclass
class UserCreated(DomainEvent):
    """
    Emitted when a new user is created.

    This event is published after a user is successfully created in the database.
    Subscribers might use this to:
    - Send welcome emails
    - Initialize user quotas
    - Create default workspace/organization membership
    """
    email: str = ""
    display_name: Optional[str] = None
    auth_provider: str = "email"  # "email", "google", "github", etc.

    @property
    def event_type(self) -> str:
        return "user.created"


@dataclass
class UserUpdated(DomainEvent):
    """
    Emitted when a user's information is updated.

    Contains the list of fields that were changed for audit purposes.
    """
    changed_fields: List[str] = field(default_factory=list)
    old_values: Dict[str, Any] = field(default_factory=dict)
    new_values: Dict[str, Any] = field(default_factory=dict)

    @property
    def event_type(self) -> str:
        return "user.updated"


@dataclass
class UserDeleted(DomainEvent):
    """
    Emitted when a user is soft-deleted.

    The user's data is not actually removed, but marked as deleted.
    Subscribers might use this to:
    - Revoke active sessions
    - Cancel subscriptions
    - Archive user data
    """
    email: str = ""
    deletion_reason: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "user.deleted"


@dataclass
class UserVerified(DomainEvent):
    """
    Emitted when a user's email is verified.

    This typically happens after a user clicks a verification link.
    """
    email: str = ""

    @property
    def event_type(self) -> str:
        return "user.verified"


@dataclass
class UserActivated(DomainEvent):
    """
    Emitted when a user account is activated.
    """

    @property
    def event_type(self) -> str:
        return "user.activated"


@dataclass
class UserDeactivated(DomainEvent):
    """
    Emitted when a user account is deactivated (but not deleted).

    A deactivated user cannot log in but their data is preserved.
    """
    reason: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "user.deactivated"


@dataclass
class ProfileUpdated(DomainEvent):
    """
    Emitted when a user's profile is updated.

    Contains the list of fields that were changed.
    """
    changed_fields: List[str] = field(default_factory=list)
    old_values: Dict[str, Any] = field(default_factory=dict)
    new_values: Dict[str, Any] = field(default_factory=dict)

    @property
    def event_type(self) -> str:
        return "user.profile.updated"


@dataclass
class PreferencesUpdated(DomainEvent):
    """
    Emitted when a user's preferences are updated.

    Contains the list of preferences that were changed.
    """
    changed_fields: List[str] = field(default_factory=list)
    old_values: Dict[str, Any] = field(default_factory=dict)
    new_values: Dict[str, Any] = field(default_factory=dict)

    @property
    def event_type(self) -> str:
        return "user.preferences.updated"


@dataclass
class UserPasswordChanged(DomainEvent):
    """
    Emitted when a user changes their password.

    Note: The actual password is never included in this event.
    """

    @property
    def event_type(self) -> str:
        return "user.password.changed"


@dataclass
class UserRoleChanged(DomainEvent):
    """
    Emitted when a user's role (superuser status) changes.
    """
    old_is_superuser: bool = False
    new_is_superuser: bool = False

    @property
    def event_type(self) -> str:
        return "user.role.changed"
