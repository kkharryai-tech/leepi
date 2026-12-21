"""
Membership submodule for tenants.

Provides membership management, permission checking, and role utilities.
"""

from app.identity.tenants.membership.manager import (
    IMembershipManager,
    MembershipManager,
)
from app.identity.tenants.membership.permissions import (
    get_effective_permissions,
    check_membership_permission,
    has_any_membership_permission,
    has_all_membership_permissions,
    can_manage_member,
    can_assign_role,
    can_invite_member,
    can_remove_member,
    can_update_member_role,
    is_organization_admin,
    is_organization_owner,
)
from app.identity.tenants.membership.roles import (
    RoleInfo,
    ROLE_DEFINITIONS,
    get_role_info,
    get_all_roles,
    get_assignable_roles,
    compare_roles,
    is_role_higher,
    is_role_at_least,
    get_role_level,
    validate_role_change,
    get_role_hierarchy,
    can_role_manage,
    get_default_role,
    parse_role,
    get_role_display_name,
    get_role_description,
)

__all__ = [
    # Manager
    "IMembershipManager",
    "MembershipManager",
    # Permissions
    "get_effective_permissions",
    "check_membership_permission",
    "has_any_membership_permission",
    "has_all_membership_permissions",
    "can_manage_member",
    "can_assign_role",
    "can_invite_member",
    "can_remove_member",
    "can_update_member_role",
    "is_organization_admin",
    "is_organization_owner",
    # Roles
    "RoleInfo",
    "ROLE_DEFINITIONS",
    "get_role_info",
    "get_all_roles",
    "get_assignable_roles",
    "compare_roles",
    "is_role_higher",
    "is_role_at_least",
    "get_role_level",
    "validate_role_change",
    "get_role_hierarchy",
    "can_role_manage",
    "get_default_role",
    "parse_role",
    "get_role_display_name",
    "get_role_description",
]
