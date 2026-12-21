"""
Domain events for the permissions module.

Events are emitted when significant state changes occur in the RBAC system.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

from app.platform.events.base import DomainEvent


@dataclass
class RoleCreated(DomainEvent):
    """
    Emitted when a new role is created.

    This event is published after a custom role is successfully created.
    Subscribers might use this to:
    - Log the creation for audit purposes
    - Update permission caches
    - Notify administrators
    """

    role_id: str = ""
    name: str = ""
    permissions: List[str] = field(default_factory=list)
    created_by: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "role.created"


@dataclass
class RoleUpdated(DomainEvent):
    """
    Emitted when a role is updated.

    Contains the list of fields that were changed for audit purposes.
    Subscribers might use this to:
    - Invalidate permission caches
    - Update user session permissions
    - Log for compliance
    """

    role_id: str = ""
    name: str = ""
    updated_fields: List[str] = field(default_factory=list)
    old_values: Dict[str, Any] = field(default_factory=dict)
    new_values: Dict[str, Any] = field(default_factory=dict)
    updated_by: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "role.updated"


@dataclass
class RoleDeleted(DomainEvent):
    """
    Emitted when a role is deleted.

    Subscribers might use this to:
    - Revoke permissions from affected users
    - Clean up role assignments
    - Log the deletion for audit
    """

    role_id: str = ""
    name: str = ""
    affected_users: List[str] = field(default_factory=list)
    deleted_by: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "role.deleted"


@dataclass
class RoleAssigned(DomainEvent):
    """
    Emitted when a role is assigned to a user.

    Subscribers might use this to:
    - Update user's active permissions
    - Send notification to user
    - Log for audit trail
    """

    role_id: str = ""
    role_name: str = ""
    assigned_to_user_id: str = ""
    previous_role_id: Optional[str] = None
    previous_role_name: Optional[str] = None
    assigned_by: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "role.assigned"


@dataclass
class RoleUnassigned(DomainEvent):
    """
    Emitted when a role is unassigned from a user.

    This can happen when:
    - User is removed from organization
    - Role is reassigned
    - Admin explicitly removes the role
    """

    role_id: str = ""
    role_name: str = ""
    unassigned_from_user_id: str = ""
    unassigned_by: Optional[str] = None
    reason: str = ""

    @property
    def event_type(self) -> str:
        return "role.unassigned"


@dataclass
class PermissionDenied(DomainEvent):
    """
    Emitted when a user is denied access to a resource.

    This is useful for:
    - Security monitoring
    - Detecting potential attacks
    - Audit logging
    - Identifying permission gaps

    Note: This event should be rate-limited to prevent log flooding.
    """

    denied_user_id: str = ""
    resource: str = ""
    action: str = ""
    required_permission: str = ""
    user_role: Optional[str] = None
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None
    endpoint: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "permission.denied"


@dataclass
class PermissionChecked(DomainEvent):
    """
    Emitted when a permission check is performed (for audit/monitoring).

    This event is optional and should only be enabled for sensitive
    resources or when auditing is required.
    """

    checked_user_id: str = ""
    resource: str = ""
    action: str = ""
    permission: str = ""
    result: bool = False
    role_name: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "permission.checked"
