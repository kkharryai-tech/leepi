"""
Permission checking utilities for membership.

Provides functions for checking user permissions within organizations
based on their role and any custom permissions.
"""

from typing import List, Optional

from app.identity.tenants.models import Membership, MembershipRole
from app.identity.tenants.permissions import (
    Permission,
    check_permission as base_check_permission,
    has_any_permission as base_has_any_permission,
    has_all_permissions as base_has_all_permissions,
    get_role_permissions,
)


def get_effective_permissions(membership: Membership) -> List[str]:
    """
    Get all effective permissions for a membership.

    Combines role-based permissions with any custom permissions.

    Args:
        membership: The membership to get permissions for

    Returns:
        List of all effective permission strings
    """
    # Get role-based permissions
    role_perms = get_role_permissions(membership.role)

    # Add custom permissions (if the model has them)
    custom_perms = getattr(membership, "custom_permissions", None) or []

    # Combine and deduplicate
    all_perms = set(role_perms)
    all_perms.update(custom_perms)

    return list(all_perms)


def check_membership_permission(
    membership: Membership,
    permission: Permission,
) -> bool:
    """
    Check if a membership has a specific permission.

    Args:
        membership: The membership to check
        permission: The permission to check for

    Returns:
        True if the membership has the permission
    """
    custom_perms = getattr(membership, "custom_permissions", None)
    return base_check_permission(
        user_role=membership.role,
        permission=permission,
        custom_permissions=custom_perms,
    )


def has_any_membership_permission(
    membership: Membership,
    permissions: List[Permission],
) -> bool:
    """
    Check if a membership has any of the specified permissions.

    Args:
        membership: The membership to check
        permissions: List of permissions to check

    Returns:
        True if the membership has at least one permission
    """
    custom_perms = getattr(membership, "custom_permissions", None)
    return base_has_any_permission(
        user_role=membership.role,
        permissions=permissions,
        custom_permissions=custom_perms,
    )


def has_all_membership_permissions(
    membership: Membership,
    permissions: List[Permission],
) -> bool:
    """
    Check if a membership has all of the specified permissions.

    Args:
        membership: The membership to check
        permissions: List of permissions to check

    Returns:
        True if the membership has all permissions
    """
    custom_perms = getattr(membership, "custom_permissions", None)
    return base_has_all_permissions(
        user_role=membership.role,
        permissions=permissions,
        custom_permissions=custom_perms,
    )


def can_manage_member(
    actor_membership: Membership,
    target_membership: Membership,
) -> bool:
    """
    Check if one member can manage another member.

    A member can manage another if:
    - Actor is owner and target is not owner
    - Actor is admin and target is member or viewer
    - Members and viewers cannot manage anyone

    Args:
        actor_membership: The membership of the user trying to act
        target_membership: The membership of the target user

    Returns:
        True if actor can manage target
    """
    actor_role = MembershipRole(actor_membership.role)
    target_role = MembershipRole(target_membership.role)

    # Members and viewers cannot manage anyone
    if actor_role in (MembershipRole.MEMBER, MembershipRole.VIEWER):
        return False

    # Owner can manage anyone except other owners
    if actor_role == MembershipRole.OWNER:
        return target_role != MembershipRole.OWNER

    # Admin can manage members and viewers (not owners or other admins)
    if actor_role == MembershipRole.ADMIN:
        return target_role in (MembershipRole.MEMBER, MembershipRole.VIEWER)

    return False


def can_assign_role(
    actor_membership: Membership,
    role_to_assign: MembershipRole,
) -> bool:
    """
    Check if a member can assign a specific role to another user.

    Rules:
    - Owner can assign any role except owner (use transfer_ownership)
    - Admin can assign member or viewer roles
    - Members and viewers cannot assign roles

    Args:
        actor_membership: The membership of the user trying to assign
        role_to_assign: The role they want to assign

    Returns:
        True if actor can assign the role
    """
    actor_role = MembershipRole(actor_membership.role)

    # Only owners and admins can assign roles
    if actor_role not in (MembershipRole.OWNER, MembershipRole.ADMIN):
        return False

    # Cannot assign owner role (must use transfer_ownership)
    if role_to_assign == MembershipRole.OWNER:
        return False

    # Admins can only assign member or viewer
    if actor_role == MembershipRole.ADMIN:
        return role_to_assign in (MembershipRole.MEMBER, MembershipRole.VIEWER)

    # Owner can assign any non-owner role
    return True


def can_invite_member(membership: Membership) -> bool:
    """
    Check if a member can invite new members.

    Args:
        membership: The membership to check

    Returns:
        True if the member can invite others
    """
    return check_membership_permission(membership, Permission.MEMBER_INVITE)


def can_remove_member(
    actor_membership: Membership,
    target_membership: Optional[Membership] = None,
) -> bool:
    """
    Check if a member can remove another member.

    Args:
        actor_membership: The membership of the user trying to remove
        target_membership: The membership of the target (optional for general check)

    Returns:
        True if actor can remove the target
    """
    # First check if actor has the permission
    if not check_membership_permission(actor_membership, Permission.MEMBER_REMOVE):
        return False

    # If no target specified, just check permission
    if target_membership is None:
        return True

    # Cannot remove owner
    if target_membership.role == MembershipRole.OWNER.value:
        return False

    # Check if actor can manage target
    return can_manage_member(actor_membership, target_membership)


def can_update_member_role(
    actor_membership: Membership,
    target_membership: Membership,
    new_role: MembershipRole,
) -> bool:
    """
    Check if a member can update another member's role.

    Args:
        actor_membership: The membership of the user trying to update
        target_membership: The membership of the target
        new_role: The new role to assign

    Returns:
        True if the update is allowed
    """
    # Must have permission to update roles
    if not check_membership_permission(actor_membership, Permission.MEMBER_UPDATE_ROLE):
        return False

    # Must be able to manage the target
    if not can_manage_member(actor_membership, target_membership):
        return False

    # Must be able to assign the new role
    if not can_assign_role(actor_membership, new_role):
        return False

    return True


def is_organization_admin(membership: Membership) -> bool:
    """
    Check if a membership has admin-level access.

    Args:
        membership: The membership to check

    Returns:
        True if owner or admin
    """
    return membership.role in (MembershipRole.OWNER.value, MembershipRole.ADMIN.value)


def is_organization_owner(membership: Membership) -> bool:
    """
    Check if a membership is the organization owner.

    Args:
        membership: The membership to check

    Returns:
        True if owner
    """
    return membership.role == MembershipRole.OWNER.value
