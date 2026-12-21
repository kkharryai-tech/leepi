"""
Domain events for the tenants module.

These events are emitted when significant changes occur in the tenant domain.
Other modules can subscribe to these events for cross-domain communication.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

from app.platform.events.base import DomainEvent


# ============== Organization Events ==============


@dataclass
class OrganizationCreated(DomainEvent):
    """
    Emitted when a new organization is created.

    Subscribers might use this to:
    - Initialize organization quotas
    - Set up default resources
    - Send welcome notifications
    """
    name: str = ""
    slug: str = ""
    is_personal: bool = False
    subscription_tier: str = "free"

    @property
    def event_type(self) -> str:
        return "organization.created"


@dataclass
class OrganizationUpdated(DomainEvent):
    """
    Emitted when an organization's information is updated.

    Contains the list of fields that were changed for audit purposes.
    """
    changed_fields: List[str] = field(default_factory=list)
    old_values: Dict[str, Any] = field(default_factory=dict)
    new_values: Dict[str, Any] = field(default_factory=dict)

    @property
    def event_type(self) -> str:
        return "organization.updated"


@dataclass
class OrganizationDeleted(DomainEvent):
    """
    Emitted when an organization is soft-deleted.

    Subscribers might use this to:
    - Archive organization data
    - Cancel subscriptions
    - Notify members
    """
    name: str = ""
    slug: str = ""
    deleted_by: Optional[str] = None
    deletion_reason: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "organization.deleted"


# ============== Team Events ==============


@dataclass
class TeamCreated(DomainEvent):
    """
    Emitted when a new team is created within an organization.

    Subscribers might use this to:
    - Set up team permissions
    - Create team channels
    """
    team_id: str = ""
    name: str = ""
    is_default: bool = False

    @property
    def event_type(self) -> str:
        return "team.created"


@dataclass
class TeamUpdated(DomainEvent):
    """
    Emitted when a team's information is updated.
    """
    team_id: str = ""
    changed_fields: List[str] = field(default_factory=list)
    old_values: Dict[str, Any] = field(default_factory=dict)
    new_values: Dict[str, Any] = field(default_factory=dict)

    @property
    def event_type(self) -> str:
        return "team.updated"


@dataclass
class TeamDeleted(DomainEvent):
    """
    Emitted when a team is deleted.

    Note: Members are reassigned to the default team before deletion.
    """
    team_id: str = ""
    name: str = ""
    members_reassigned: int = 0

    @property
    def event_type(self) -> str:
        return "team.deleted"


# ============== Member Events ==============


@dataclass
class MemberAdded(DomainEvent):
    """
    Emitted when a new member is added to an organization.

    This can happen either through direct addition or invitation acceptance.
    """
    member_user_id: str = ""
    role: str = "member"
    invited_by: Optional[str] = None
    via_invitation: bool = False

    @property
    def event_type(self) -> str:
        return "member.added"


@dataclass
class MemberRemoved(DomainEvent):
    """
    Emitted when a member is removed from an organization.

    Note: Owners cannot be removed (must transfer ownership first).
    """
    member_user_id: str = ""
    removed_by: Optional[str] = None
    removal_reason: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "member.removed"


@dataclass
class MemberRoleChanged(DomainEvent):
    """
    Emitted when a member's role is changed.

    Special cases:
    - Promotion to owner triggers ownership transfer
    - Demotion of last owner is blocked
    """
    member_user_id: str = ""
    old_role: str = ""
    new_role: str = ""
    changed_by: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "member.role_changed"


@dataclass
class OwnershipTransferred(DomainEvent):
    """
    Emitted when organization ownership is transferred.

    The previous owner is demoted to admin.
    """
    old_owner_id: str = ""
    new_owner_id: str = ""
    transferred_by: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "organization.ownership_transferred"


# ============== Invitation Events ==============


@dataclass
class InvitationSent(DomainEvent):
    """
    Emitted when an invitation is sent.

    Subscribers might use this to:
    - Send invitation email
    - Track invitation analytics
    """
    invitation_id: str = ""
    email: str = ""
    role: str = "member"
    invited_by: Optional[str] = None
    expires_at: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "invitation.sent"


@dataclass
class InvitationAccepted(DomainEvent):
    """
    Emitted when an invitation is accepted.

    A new membership is created as a result.
    """
    invitation_id: str = ""
    email: str = ""
    accepted_by_user_id: str = ""
    role: str = ""

    @property
    def event_type(self) -> str:
        return "invitation.accepted"


@dataclass
class InvitationCancelled(DomainEvent):
    """
    Emitted when an invitation is cancelled.
    """
    invitation_id: str = ""
    email: str = ""
    cancelled_by: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "invitation.cancelled"


@dataclass
class InvitationExpired(DomainEvent):
    """
    Emitted when an invitation expires.

    This can be emitted by a background job checking for expired invitations.
    """
    invitation_id: str = ""
    email: str = ""

    @property
    def event_type(self) -> str:
        return "invitation.expired"
