"""
Permission system for the tenants module.

Defines all permissions and role-based permission mappings.
Provides functions to check permissions for users based on their roles.
"""

from enum import Enum
from typing import List, Optional, Union

from app.identity.tenants.models import MembershipRole


class Permission(str, Enum):
    """
    All permissions in the system.

    Permissions follow the format: resource:action
    """

    # Organization permissions
    ORG_VIEW = "org:view"
    ORG_UPDATE = "org:update"
    ORG_DELETE = "org:delete"
    ORG_MANAGE_BILLING = "org:manage_billing"

    # Team permissions
    TEAM_CREATE = "team:create"
    TEAM_UPDATE = "team:update"
    TEAM_DELETE = "team:delete"
    TEAM_VIEW = "team:view"

    # Member permissions
    MEMBER_VIEW = "member:view"
    MEMBER_INVITE = "member:invite"
    MEMBER_REMOVE = "member:remove"
    MEMBER_UPDATE_ROLE = "member:update_role"

    # Document permissions
    DOCUMENT_CREATE = "document:create"
    DOCUMENT_READ = "document:read"
    DOCUMENT_UPDATE = "document:update"
    DOCUMENT_DELETE = "document:delete"

    # Chat permissions
    CHAT_CREATE = "chat:create"
    CHAT_READ = "chat:read"
    CHAT_DELETE = "chat:delete"

    # Settings permissions
    SETTINGS_VIEW = "settings:view"
    SETTINGS_UPDATE = "settings:update"


# Role-based permission mappings
# Each role has a list of permissions it grants
ROLE_PERMISSIONS: dict[str, List[str]] = {
    # Owner has all permissions
    MembershipRole.OWNER.value: [p.value for p in Permission],

    # Admin has most permissions except org deletion and billing
    MembershipRole.ADMIN.value: [
        # Organization (limited)
        Permission.ORG_VIEW.value,
        Permission.ORG_UPDATE.value,
        # Team (full)
        Permission.TEAM_CREATE.value,
        Permission.TEAM_UPDATE.value,
        Permission.TEAM_DELETE.value,
        Permission.TEAM_VIEW.value,
        # Member (full)
        Permission.MEMBER_VIEW.value,
        Permission.MEMBER_INVITE.value,
        Permission.MEMBER_REMOVE.value,
        Permission.MEMBER_UPDATE_ROLE.value,
        # Document (full)
        Permission.DOCUMENT_CREATE.value,
        Permission.DOCUMENT_READ.value,
        Permission.DOCUMENT_UPDATE.value,
        Permission.DOCUMENT_DELETE.value,
        # Chat (full)
        Permission.CHAT_CREATE.value,
        Permission.CHAT_READ.value,
        Permission.CHAT_DELETE.value,
        # Settings (full)
        Permission.SETTINGS_VIEW.value,
        Permission.SETTINGS_UPDATE.value,
    ],

    # Member has document and chat permissions, limited team/member
    MembershipRole.MEMBER.value: [
        # Organization (view only)
        Permission.ORG_VIEW.value,
        # Team (view only)
        Permission.TEAM_VIEW.value,
        # Member (view only)
        Permission.MEMBER_VIEW.value,
        # Document (full)
        Permission.DOCUMENT_CREATE.value,
        Permission.DOCUMENT_READ.value,
        Permission.DOCUMENT_UPDATE.value,
        Permission.DOCUMENT_DELETE.value,
        # Chat (full)
        Permission.CHAT_CREATE.value,
        Permission.CHAT_READ.value,
        Permission.CHAT_DELETE.value,
        # Settings (view only)
        Permission.SETTINGS_VIEW.value,
    ],

    # Viewer has read-only permissions
    MembershipRole.VIEWER.value: [
        # Organization (view only)
        Permission.ORG_VIEW.value,
        # Team (view only)
        Permission.TEAM_VIEW.value,
        # Member (view only)
        Permission.MEMBER_VIEW.value,
        # Document (read only)
        Permission.DOCUMENT_READ.value,
        # Chat (read only)
        Permission.CHAT_READ.value,
        # Settings (view only)
        Permission.SETTINGS_VIEW.value,
    ],
}


def check_permission(
    user_role: str,
    permission: Union[Permission, str],
    custom_permissions: Optional[List[str]] = None,
) -> bool:
    """
    Check if a role has a specific permission.

    Args:
        user_role: The user's role (owner, admin, member, viewer)
        permission: The permission to check (Permission enum or string)
        custom_permissions: Optional list of additional custom permissions

    Returns:
        True if the role has the permission, False otherwise
    """
    # Convert Permission enum to string if needed
    perm_value = permission.value if isinstance(permission, Permission) else permission

    # Get role permissions
    role_perms = ROLE_PERMISSIONS.get(user_role, [])

    # Check if permission is in role permissions
    if perm_value in role_perms:
        return True

    # Check custom permissions if provided
    if custom_permissions and perm_value in custom_permissions:
        return True

    return False


def get_role_permissions(role: str) -> List[str]:
    """
    Get all permissions for a specific role.

    Args:
        role: The role to get permissions for

    Returns:
        List of permission strings (copy, not the original)
    """
    perms = ROLE_PERMISSIONS.get(role, [])
    return list(perms)  # Return a copy


def has_any_permission(
    user_role: str,
    permissions: List[Permission],
    custom_permissions: Optional[List[str]] = None,
) -> bool:
    """
    Check if a role has any of the specified permissions.

    Args:
        user_role: The user's role
        permissions: List of permissions to check
        custom_permissions: Optional list of additional custom permissions

    Returns:
        True if the role has at least one of the permissions
    """
    if not permissions:
        return False

    for perm in permissions:
        if check_permission(user_role, perm, custom_permissions):
            return True
    return False


def has_all_permissions(
    user_role: str,
    permissions: List[Permission],
    custom_permissions: Optional[List[str]] = None,
) -> bool:
    """
    Check if a role has all of the specified permissions.

    Args:
        user_role: The user's role
        permissions: List of permissions to check
        custom_permissions: Optional list of additional custom permissions

    Returns:
        True if the role has all of the permissions
    """
    if not permissions:
        return True

    for perm in permissions:
        if not check_permission(user_role, perm, custom_permissions):
            return False
    return True


def get_all_permissions() -> List[str]:
    """
    Get all available permissions in the system.

    Returns:
        List of all permission strings (copy)
    """
    return [p.value for p in Permission]
