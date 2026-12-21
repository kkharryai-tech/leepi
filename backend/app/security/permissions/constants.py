"""
Permission constants and default role definitions.

Defines the permission matrix and default roles for the RBAC system.
"""

from typing import Dict, List

# Permission matrix: resource -> list of available actions
PERMISSIONS: Dict[str, List[str]] = {
    "documents": ["create", "read", "update", "delete", "share"],
    "queries": ["create", "read"],
    "analytics": ["read", "export"],
    "settings": ["read", "update"],
    "members": ["read", "invite", "remove", "update_role"],
    "billing": ["read", "update"],
    "teams": ["create", "read", "update", "delete"],
    "roles": ["read", "create", "update", "delete"],
}

# All available permission strings (resource:action format)
ALL_PERMISSIONS: List[str] = []
for resource, actions in PERMISSIONS.items():
    for action in actions:
        ALL_PERMISSIONS.append(f"{resource}:{action}")

# Default role definitions
# Format: role_name -> list of permission patterns
# Patterns can use wildcards: "*" for all, "resource:*" for all actions on resource
DEFAULT_ROLES: Dict[str, List[str]] = {
    "owner": ["*"],  # All permissions
    "admin": [
        "documents:*",
        "queries:*",
        "analytics:*",
        "settings:*",
        "members:read",
        "members:invite",
        "members:remove",
        "teams:*",
        "roles:read",
    ],
    "member": [
        "documents:create",
        "documents:read",
        "documents:update",
        "queries:*",
        "analytics:read",
        "teams:read",
        "roles:read",
    ],
    "viewer": [
        "documents:read",
        "queries:read",
        "analytics:read",
        "teams:read",
        "roles:read",
    ],
}

# System role names that cannot be modified or deleted
SYSTEM_ROLE_NAMES: List[str] = ["owner", "admin", "member", "viewer"]


def expand_permission_pattern(pattern: str) -> List[str]:
    """
    Expand a permission pattern into concrete permissions.

    Args:
        pattern: Permission pattern like "*", "documents:*", or "documents:read"

    Returns:
        List of concrete permission strings

    Examples:
        "*" -> all permissions
        "documents:*" -> ["documents:create", "documents:read", ...]
        "documents:read" -> ["documents:read"]
    """
    if pattern == "*":
        return ALL_PERMISSIONS.copy()

    if ":" not in pattern:
        # Invalid pattern, return empty
        return []

    resource, action = pattern.split(":", 1)

    if action == "*":
        # Expand to all actions for this resource
        if resource in PERMISSIONS:
            return [f"{resource}:{a}" for a in PERMISSIONS[resource]]
        return []

    # Concrete permission
    if resource in PERMISSIONS and action in PERMISSIONS[resource]:
        return [pattern]

    return []


def get_role_permissions(role_name: str) -> List[str]:
    """
    Get expanded permissions for a default role.

    Args:
        role_name: Name of the role

    Returns:
        List of concrete permission strings
    """
    if role_name not in DEFAULT_ROLES:
        return []

    permissions = set()
    for pattern in DEFAULT_ROLES[role_name]:
        permissions.update(expand_permission_pattern(pattern))

    return sorted(list(permissions))


def is_valid_permission(permission: str) -> bool:
    """
    Check if a permission string is valid.

    Args:
        permission: Permission string like "documents:read"

    Returns:
        True if valid, False otherwise
    """
    if ":" not in permission:
        return False

    resource, action = permission.split(":", 1)

    # Allow wildcards
    if action == "*":
        return resource in PERMISSIONS

    return resource in PERMISSIONS and action in PERMISSIONS[resource]


def is_system_role(role_name: str) -> bool:
    """Check if a role name is a system role."""
    return role_name.lower() in SYSTEM_ROLE_NAMES
