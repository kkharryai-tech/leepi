"""
Role management utilities for membership.

Provides functions for role validation, comparison, and management.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

from app.identity.tenants.models import MembershipRole
from app.identity.tenants.permissions import Permission, ROLE_PERMISSIONS


@dataclass
class RoleInfo:
    """Information about a membership role."""

    role: MembershipRole
    name: str
    description: str
    level: int  # Higher = more permissions
    permissions: List[str]
    can_be_assigned: bool  # Whether this role can be directly assigned

    def to_dict(self) -> Dict:
        """Convert to dictionary representation."""
        return {
            "role": self.role.value,
            "name": self.name,
            "description": self.description,
            "level": self.level,
            "permissions": self.permissions,
            "can_be_assigned": self.can_be_assigned,
        }


# Role definitions with metadata
ROLE_DEFINITIONS: Dict[MembershipRole, RoleInfo] = {
    MembershipRole.OWNER: RoleInfo(
        role=MembershipRole.OWNER,
        name="Owner",
        description="Full access to all organization features including billing and deletion",
        level=100,
        permissions=ROLE_PERMISSIONS[MembershipRole.OWNER.value],
        can_be_assigned=False,  # Must use transfer_ownership
    ),
    MembershipRole.ADMIN: RoleInfo(
        role=MembershipRole.ADMIN,
        name="Admin",
        description="Can manage teams, members, and most organization settings",
        level=75,
        permissions=ROLE_PERMISSIONS[MembershipRole.ADMIN.value],
        can_be_assigned=True,
    ),
    MembershipRole.MEMBER: RoleInfo(
        role=MembershipRole.MEMBER,
        name="Member",
        description="Can create and manage documents and use chat features",
        level=50,
        permissions=ROLE_PERMISSIONS[MembershipRole.MEMBER.value],
        can_be_assigned=True,
    ),
    MembershipRole.VIEWER: RoleInfo(
        role=MembershipRole.VIEWER,
        name="Viewer",
        description="Read-only access to documents and chat history",
        level=25,
        permissions=ROLE_PERMISSIONS[MembershipRole.VIEWER.value],
        can_be_assigned=True,
    ),
}


def get_role_info(role: MembershipRole) -> RoleInfo:
    """
    Get detailed information about a role.

    Args:
        role: The role to get info for

    Returns:
        RoleInfo object with role details
    """
    return ROLE_DEFINITIONS[role]


def get_all_roles() -> List[RoleInfo]:
    """
    Get information about all available roles.

    Returns:
        List of RoleInfo objects sorted by level (highest first)
    """
    return sorted(ROLE_DEFINITIONS.values(), key=lambda r: r.level, reverse=True)


def get_assignable_roles() -> List[RoleInfo]:
    """
    Get roles that can be directly assigned.

    Returns:
        List of RoleInfo objects for assignable roles
    """
    return [r for r in get_all_roles() if r.can_be_assigned]


def compare_roles(role1: MembershipRole, role2: MembershipRole) -> int:
    """
    Compare two roles by their level.

    Args:
        role1: First role
        role2: Second role

    Returns:
        Positive if role1 > role2, negative if role1 < role2, 0 if equal
    """
    level1 = ROLE_DEFINITIONS[role1].level
    level2 = ROLE_DEFINITIONS[role2].level
    return level1 - level2


def is_role_higher(role1: MembershipRole, role2: MembershipRole) -> bool:
    """
    Check if role1 is higher than role2.

    Args:
        role1: First role
        role2: Second role

    Returns:
        True if role1 has higher level than role2
    """
    return compare_roles(role1, role2) > 0


def is_role_at_least(role: MembershipRole, minimum: MembershipRole) -> bool:
    """
    Check if a role meets a minimum level.

    Args:
        role: Role to check
        minimum: Minimum required role

    Returns:
        True if role is at least at the minimum level
    """
    return compare_roles(role, minimum) >= 0


def get_role_level(role: MembershipRole) -> int:
    """
    Get the numeric level of a role.

    Args:
        role: The role

    Returns:
        Numeric level (higher = more permissions)
    """
    return ROLE_DEFINITIONS[role].level


def validate_role_change(
    current_role: MembershipRole,
    new_role: MembershipRole,
    actor_role: MembershipRole,
) -> tuple[bool, Optional[str]]:
    """
    Validate a role change operation.

    Args:
        current_role: The member's current role
        new_role: The proposed new role
        actor_role: The role of the user making the change

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Cannot change to the same role
    if current_role == new_role:
        return False, "New role is the same as current role"

    # Cannot promote to owner (use transfer_ownership)
    if new_role == MembershipRole.OWNER:
        return False, "Cannot promote to owner. Use ownership transfer instead."

    # Cannot demote owner
    if current_role == MembershipRole.OWNER:
        return False, "Cannot change owner role. Transfer ownership first."

    # Actor must be owner or admin
    if actor_role not in (MembershipRole.OWNER, MembershipRole.ADMIN):
        return False, "Only owners and admins can change roles"

    # Admins cannot promote to admin
    if actor_role == MembershipRole.ADMIN and new_role == MembershipRole.ADMIN:
        return False, "Admins cannot promote others to admin"

    # Admins cannot change other admins' roles
    if actor_role == MembershipRole.ADMIN and current_role == MembershipRole.ADMIN:
        return False, "Admins cannot change other admins' roles"

    return True, None


def get_role_hierarchy() -> Dict[str, List[str]]:
    """
    Get the role hierarchy as a dictionary.

    Returns:
        Dictionary showing which roles each role can manage
    """
    return {
        MembershipRole.OWNER.value: [
            MembershipRole.ADMIN.value,
            MembershipRole.MEMBER.value,
            MembershipRole.VIEWER.value,
        ],
        MembershipRole.ADMIN.value: [
            MembershipRole.MEMBER.value,
            MembershipRole.VIEWER.value,
        ],
        MembershipRole.MEMBER.value: [],
        MembershipRole.VIEWER.value: [],
    }


def can_role_manage(manager_role: MembershipRole, target_role: MembershipRole) -> bool:
    """
    Check if one role can manage another.

    Args:
        manager_role: The role of the manager
        target_role: The role of the target

    Returns:
        True if manager_role can manage target_role
    """
    hierarchy = get_role_hierarchy()
    manageable = hierarchy.get(manager_role.value, [])
    return target_role.value in manageable


def get_default_role() -> MembershipRole:
    """
    Get the default role for new members.

    Returns:
        The default membership role
    """
    return MembershipRole.MEMBER


def parse_role(role_string: str) -> Optional[MembershipRole]:
    """
    Parse a role string into a MembershipRole.

    Args:
        role_string: String representation of the role

    Returns:
        MembershipRole or None if invalid
    """
    try:
        return MembershipRole(role_string.lower())
    except ValueError:
        return None


def get_role_display_name(role: MembershipRole) -> str:
    """
    Get the display name for a role.

    Args:
        role: The role

    Returns:
        Human-readable display name
    """
    return ROLE_DEFINITIONS[role].name


def get_role_description(role: MembershipRole) -> str:
    """
    Get the description for a role.

    Args:
        role: The role

    Returns:
        Role description
    """
    return ROLE_DEFINITIONS[role].description
