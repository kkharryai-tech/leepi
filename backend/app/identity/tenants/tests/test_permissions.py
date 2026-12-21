"""
Unit tests for the permissions module.

Tests cover all permissions, role mappings, and permission checking logic.
"""

from app.identity.tenants.permissions import (
    Permission,
    ROLE_PERMISSIONS,
    check_permission,
    get_role_permissions,
    has_any_permission,
    has_all_permissions,
    get_all_permissions,
)
from app.identity.tenants.models import MembershipRole


class TestPermissionEnum:
    """Tests for the Permission enumeration."""

    def test_permission_enum_has_all_required_permissions(self):
        """Test that Permission enum has all required permissions."""
        required_permissions = [
            # Organization permissions
            "org:view",
            "org:update",
            "org:delete",
            "org:manage_billing",
            # Team permissions
            "team:create",
            "team:update",
            "team:delete",
            "team:view",
            # Member permissions
            "member:view",
            "member:invite",
            "member:remove",
            "member:update_role",
            # Document permissions
            "document:create",
            "document:read",
            "document:update",
            "document:delete",
            # Chat permissions
            "chat:create",
            "chat:read",
            "chat:delete",
            # Settings permissions
            "settings:view",
            "settings:update",
        ]
        permission_values = [p.value for p in Permission]
        for perm in required_permissions:
            assert perm in permission_values, f"Missing permission: {perm}"

    def test_permission_enum_values_are_unique(self):
        """Test that all permission values are unique."""
        values = [p.value for p in Permission]
        assert len(values) == len(set(values)), "Duplicate permission values found"

    def test_permission_enum_format(self):
        """Test that all permissions follow the resource:action format."""
        for perm in Permission:
            assert ":" in perm.value, f"Permission {perm.name} doesn't follow resource:action format"
            parts = perm.value.split(":")
            assert len(parts) == 2, f"Permission {perm.name} has invalid format"
            assert len(parts[0]) > 0, f"Permission {perm.name} has empty resource"
            assert len(parts[1]) > 0, f"Permission {perm.name} has empty action"

    def test_organization_permissions_exist(self):
        """Test that organization permissions are defined."""
        assert Permission.ORG_VIEW.value == "org:view"
        assert Permission.ORG_UPDATE.value == "org:update"
        assert Permission.ORG_DELETE.value == "org:delete"
        assert Permission.ORG_MANAGE_BILLING.value == "org:manage_billing"

    def test_team_permissions_exist(self):
        """Test that team permissions are defined."""
        assert Permission.TEAM_CREATE.value == "team:create"
        assert Permission.TEAM_UPDATE.value == "team:update"
        assert Permission.TEAM_DELETE.value == "team:delete"
        assert Permission.TEAM_VIEW.value == "team:view"

    def test_member_permissions_exist(self):
        """Test that member permissions are defined."""
        assert Permission.MEMBER_VIEW.value == "member:view"
        assert Permission.MEMBER_INVITE.value == "member:invite"
        assert Permission.MEMBER_REMOVE.value == "member:remove"
        assert Permission.MEMBER_UPDATE_ROLE.value == "member:update_role"

    def test_document_permissions_exist(self):
        """Test that document permissions are defined."""
        assert Permission.DOCUMENT_CREATE.value == "document:create"
        assert Permission.DOCUMENT_READ.value == "document:read"
        assert Permission.DOCUMENT_UPDATE.value == "document:update"
        assert Permission.DOCUMENT_DELETE.value == "document:delete"

    def test_chat_permissions_exist(self):
        """Test that chat permissions are defined."""
        assert Permission.CHAT_CREATE.value == "chat:create"
        assert Permission.CHAT_READ.value == "chat:read"
        assert Permission.CHAT_DELETE.value == "chat:delete"

    def test_settings_permissions_exist(self):
        """Test that settings permissions are defined."""
        assert Permission.SETTINGS_VIEW.value == "settings:view"
        assert Permission.SETTINGS_UPDATE.value == "settings:update"


class TestRolePermissions:
    """Tests for role permission mappings."""

    def test_role_permissions_has_all_roles(self):
        """Test that ROLE_PERMISSIONS has all defined roles."""
        assert MembershipRole.OWNER.value in ROLE_PERMISSIONS
        assert MembershipRole.ADMIN.value in ROLE_PERMISSIONS
        assert MembershipRole.MEMBER.value in ROLE_PERMISSIONS
        assert MembershipRole.VIEWER.value in ROLE_PERMISSIONS

    def test_owner_has_all_permissions(self):
        """Test that owner role has all permissions."""
        owner_perms = set(ROLE_PERMISSIONS[MembershipRole.OWNER.value])
        all_perms = set(p.value for p in Permission)
        assert owner_perms == all_perms, "Owner should have all permissions"

    def test_admin_permissions_subset_of_owner(self):
        """Test that admin permissions are a subset of owner permissions."""
        owner_perms = set(ROLE_PERMISSIONS[MembershipRole.OWNER.value])
        admin_perms = set(ROLE_PERMISSIONS[MembershipRole.ADMIN.value])
        assert admin_perms <= owner_perms, "Admin permissions should be subset of owner"

    def test_member_permissions_subset_of_admin(self):
        """Test that member permissions are a subset of admin permissions."""
        admin_perms = set(ROLE_PERMISSIONS[MembershipRole.ADMIN.value])
        member_perms = set(ROLE_PERMISSIONS[MembershipRole.MEMBER.value])
        assert member_perms <= admin_perms, "Member permissions should be subset of admin"

    def test_viewer_permissions_subset_of_member(self):
        """Test that viewer permissions are a subset of member permissions."""
        member_perms = set(ROLE_PERMISSIONS[MembershipRole.MEMBER.value])
        viewer_perms = set(ROLE_PERMISSIONS[MembershipRole.VIEWER.value])
        assert viewer_perms <= member_perms, "Viewer permissions should be subset of member"

    def test_admin_cannot_delete_org(self):
        """Test that admin cannot delete organization."""
        admin_perms = ROLE_PERMISSIONS[MembershipRole.ADMIN.value]
        assert Permission.ORG_DELETE.value not in admin_perms

    def test_admin_cannot_manage_billing(self):
        """Test that admin cannot manage billing."""
        admin_perms = ROLE_PERMISSIONS[MembershipRole.ADMIN.value]
        assert Permission.ORG_MANAGE_BILLING.value not in admin_perms

    def test_member_cannot_invite_members(self):
        """Test that regular members cannot invite other members."""
        member_perms = ROLE_PERMISSIONS[MembershipRole.MEMBER.value]
        assert Permission.MEMBER_INVITE.value not in member_perms

    def test_member_cannot_remove_members(self):
        """Test that regular members cannot remove other members."""
        member_perms = ROLE_PERMISSIONS[MembershipRole.MEMBER.value]
        assert Permission.MEMBER_REMOVE.value not in member_perms

    def test_viewer_has_read_only_permissions(self):
        """Test that viewer only has read-related permissions."""
        viewer_perms = ROLE_PERMISSIONS[MembershipRole.VIEWER.value]
        # Should have view/read permissions
        assert Permission.ORG_VIEW.value in viewer_perms
        assert Permission.TEAM_VIEW.value in viewer_perms
        assert Permission.MEMBER_VIEW.value in viewer_perms
        assert Permission.DOCUMENT_READ.value in viewer_perms
        assert Permission.CHAT_READ.value in viewer_perms
        # Should NOT have write/delete permissions
        assert Permission.DOCUMENT_CREATE.value not in viewer_perms
        assert Permission.DOCUMENT_DELETE.value not in viewer_perms
        assert Permission.CHAT_CREATE.value not in viewer_perms

    def test_permission_hierarchy_is_consistent(self):
        """Test that permission hierarchy is maintained across roles."""
        owner_perms = set(ROLE_PERMISSIONS[MembershipRole.OWNER.value])
        admin_perms = set(ROLE_PERMISSIONS[MembershipRole.ADMIN.value])
        member_perms = set(ROLE_PERMISSIONS[MembershipRole.MEMBER.value])
        viewer_perms = set(ROLE_PERMISSIONS[MembershipRole.VIEWER.value])

        # Strict hierarchy: owner > admin > member > viewer
        assert len(owner_perms) > len(admin_perms)
        assert len(admin_perms) > len(member_perms)
        assert len(member_perms) > len(viewer_perms)


class TestCheckPermission:
    """Tests for the check_permission function."""

    def test_check_permission_owner_has_all_permissions(self):
        """Test that owner has all permissions."""
        for perm in Permission:
            assert check_permission(MembershipRole.OWNER.value, perm) is True

    def test_check_permission_admin_has_admin_permissions(self):
        """Test that admin has expected permissions."""
        assert check_permission(MembershipRole.ADMIN.value, Permission.ORG_VIEW) is True
        assert check_permission(MembershipRole.ADMIN.value, Permission.TEAM_CREATE) is True
        assert check_permission(MembershipRole.ADMIN.value, Permission.MEMBER_INVITE) is True

    def test_check_permission_admin_lacks_owner_only_permissions(self):
        """Test that admin lacks owner-only permissions."""
        assert check_permission(MembershipRole.ADMIN.value, Permission.ORG_DELETE) is False
        assert check_permission(MembershipRole.ADMIN.value, Permission.ORG_MANAGE_BILLING) is False

    def test_check_permission_member_has_member_permissions(self):
        """Test that member has expected permissions."""
        assert check_permission(MembershipRole.MEMBER.value, Permission.DOCUMENT_CREATE) is True
        assert check_permission(MembershipRole.MEMBER.value, Permission.CHAT_CREATE) is True
        assert check_permission(MembershipRole.MEMBER.value, Permission.ORG_VIEW) is True

    def test_check_permission_member_lacks_admin_permissions(self):
        """Test that member lacks admin permissions."""
        assert check_permission(MembershipRole.MEMBER.value, Permission.MEMBER_INVITE) is False
        assert check_permission(MembershipRole.MEMBER.value, Permission.MEMBER_REMOVE) is False
        assert check_permission(MembershipRole.MEMBER.value, Permission.TEAM_DELETE) is False

    def test_check_permission_viewer_has_view_permissions(self):
        """Test that viewer has view-only permissions."""
        assert check_permission(MembershipRole.VIEWER.value, Permission.ORG_VIEW) is True
        assert check_permission(MembershipRole.VIEWER.value, Permission.DOCUMENT_READ) is True
        assert check_permission(MembershipRole.VIEWER.value, Permission.CHAT_READ) is True

    def test_check_permission_viewer_lacks_write_permissions(self):
        """Test that viewer lacks write permissions."""
        assert check_permission(MembershipRole.VIEWER.value, Permission.DOCUMENT_CREATE) is False
        assert check_permission(MembershipRole.VIEWER.value, Permission.DOCUMENT_DELETE) is False
        assert check_permission(MembershipRole.VIEWER.value, Permission.CHAT_CREATE) is False

    def test_check_permission_with_permission_string(self):
        """Test check_permission with string permission value."""
        assert check_permission(MembershipRole.OWNER.value, "org:view") is True
        assert check_permission(MembershipRole.VIEWER.value, "org:delete") is False

    def test_check_permission_invalid_role_returns_false(self):
        """Test that invalid role returns False."""
        assert check_permission("invalid_role", Permission.ORG_VIEW) is False
        assert check_permission("", Permission.ORG_VIEW) is False

    def test_check_permission_with_custom_permissions(self):
        """Test check_permission with custom permissions list."""
        custom_perms = [Permission.DOCUMENT_DELETE.value, Permission.TEAM_CREATE.value]
        # Even if viewer, custom permissions should grant access
        assert check_permission(
            MembershipRole.VIEWER.value,
            Permission.DOCUMENT_DELETE,
            custom_permissions=custom_perms
        ) is True
        # Permission not in custom list and not in role
        assert check_permission(
            MembershipRole.VIEWER.value,
            Permission.ORG_DELETE,
            custom_permissions=custom_perms
        ) is False

    def test_check_permission_custom_permissions_override_role(self):
        """Test that custom permissions add to (not replace) role permissions."""
        custom_perms = [Permission.ORG_DELETE.value]
        # Viewer has ORG_VIEW from role, ORG_DELETE from custom
        assert check_permission(
            MembershipRole.VIEWER.value,
            Permission.ORG_VIEW,
            custom_permissions=custom_perms
        ) is True
        assert check_permission(
            MembershipRole.VIEWER.value,
            Permission.ORG_DELETE,
            custom_permissions=custom_perms
        ) is True


class TestGetRolePermissions:
    """Tests for the get_role_permissions function."""

    def test_get_role_permissions_owner(self):
        """Test getting owner permissions."""
        perms = get_role_permissions(MembershipRole.OWNER.value)
        assert len(perms) == len(Permission)
        assert Permission.ORG_DELETE.value in perms

    def test_get_role_permissions_admin(self):
        """Test getting admin permissions."""
        perms = get_role_permissions(MembershipRole.ADMIN.value)
        assert Permission.MEMBER_INVITE.value in perms
        assert Permission.ORG_DELETE.value not in perms

    def test_get_role_permissions_member(self):
        """Test getting member permissions."""
        perms = get_role_permissions(MembershipRole.MEMBER.value)
        assert Permission.DOCUMENT_CREATE.value in perms
        assert Permission.MEMBER_INVITE.value not in perms

    def test_get_role_permissions_viewer(self):
        """Test getting viewer permissions."""
        perms = get_role_permissions(MembershipRole.VIEWER.value)
        assert Permission.ORG_VIEW.value in perms
        assert Permission.DOCUMENT_CREATE.value not in perms

    def test_get_role_permissions_invalid_role(self):
        """Test getting permissions for invalid role returns empty list."""
        perms = get_role_permissions("invalid_role")
        assert perms == []

    def test_get_role_permissions_returns_copy(self):
        """Test that get_role_permissions returns a copy, not the original."""
        perms = get_role_permissions(MembershipRole.OWNER.value)
        original_len = len(perms)
        perms.append("fake:permission")
        # Original should be unchanged
        assert len(get_role_permissions(MembershipRole.OWNER.value)) == original_len


class TestHasAnyPermission:
    """Tests for the has_any_permission function."""

    def test_has_any_permission_single_match(self):
        """Test has_any_permission with single matching permission."""
        assert has_any_permission(
            MembershipRole.ADMIN.value,
            [Permission.ORG_VIEW, Permission.ORG_DELETE]
        ) is True

    def test_has_any_permission_no_match(self):
        """Test has_any_permission with no matching permissions."""
        assert has_any_permission(
            MembershipRole.VIEWER.value,
            [Permission.ORG_DELETE, Permission.MEMBER_INVITE]
        ) is False

    def test_has_any_permission_all_match(self):
        """Test has_any_permission when all permissions match."""
        assert has_any_permission(
            MembershipRole.OWNER.value,
            [Permission.ORG_DELETE, Permission.ORG_MANAGE_BILLING]
        ) is True

    def test_has_any_permission_empty_list(self):
        """Test has_any_permission with empty list returns False."""
        assert has_any_permission(MembershipRole.OWNER.value, []) is False

    def test_has_any_permission_with_custom_permissions(self):
        """Test has_any_permission with custom permissions."""
        custom_perms = [Permission.ORG_DELETE.value]
        assert has_any_permission(
            MembershipRole.VIEWER.value,
            [Permission.ORG_DELETE],
            custom_permissions=custom_perms
        ) is True


class TestHasAllPermissions:
    """Tests for the has_all_permissions function."""

    def test_has_all_permissions_all_present(self):
        """Test has_all_permissions when all are present."""
        assert has_all_permissions(
            MembershipRole.OWNER.value,
            [Permission.ORG_VIEW, Permission.ORG_DELETE, Permission.ORG_MANAGE_BILLING]
        ) is True

    def test_has_all_permissions_some_missing(self):
        """Test has_all_permissions when some are missing."""
        assert has_all_permissions(
            MembershipRole.ADMIN.value,
            [Permission.ORG_VIEW, Permission.ORG_DELETE]
        ) is False

    def test_has_all_permissions_all_missing(self):
        """Test has_all_permissions when all are missing."""
        assert has_all_permissions(
            MembershipRole.VIEWER.value,
            [Permission.ORG_DELETE, Permission.ORG_MANAGE_BILLING]
        ) is False

    def test_has_all_permissions_empty_list(self):
        """Test has_all_permissions with empty list returns True."""
        assert has_all_permissions(MembershipRole.VIEWER.value, []) is True

    def test_has_all_permissions_with_custom_permissions(self):
        """Test has_all_permissions with custom permissions."""
        custom_perms = [Permission.ORG_DELETE.value]
        # Viewer has ORG_VIEW from role, ORG_DELETE from custom
        assert has_all_permissions(
            MembershipRole.VIEWER.value,
            [Permission.ORG_VIEW, Permission.ORG_DELETE],
            custom_permissions=custom_perms
        ) is True


class TestGetAllPermissions:
    """Tests for the get_all_permissions function."""

    def test_get_all_permissions_returns_all(self):
        """Test that get_all_permissions returns all permissions."""
        all_perms = get_all_permissions()
        assert len(all_perms) == len(Permission)

    def test_get_all_permissions_returns_strings(self):
        """Test that get_all_permissions returns string values."""
        all_perms = get_all_permissions()
        for perm in all_perms:
            assert isinstance(perm, str)

    def test_get_all_permissions_returns_copy(self):
        """Test that get_all_permissions returns a copy."""
        perms = get_all_permissions()
        original_len = len(perms)
        perms.append("fake:permission")
        assert len(get_all_permissions()) == original_len


class TestPermissionEdgeCases:
    """Tests for edge cases in the permission system."""

    def test_check_permission_with_none_custom_permissions(self):
        """Test check_permission when custom_permissions is None."""
        assert check_permission(
            MembershipRole.OWNER.value,
            Permission.ORG_VIEW,
            custom_permissions=None
        ) is True

    def test_check_permission_with_empty_custom_permissions(self):
        """Test check_permission when custom_permissions is empty list."""
        assert check_permission(
            MembershipRole.VIEWER.value,
            Permission.ORG_DELETE,
            custom_permissions=[]
        ) is False

    def test_permission_enum_is_string_enum(self):
        """Test that Permission is a string enum."""
        assert isinstance(Permission.ORG_VIEW.value, str)
        assert Permission.ORG_VIEW == "org:view"

    def test_check_permission_case_sensitivity(self):
        """Test that permission checking is case-sensitive."""
        # Should not match with different case
        assert check_permission(MembershipRole.OWNER.value, "ORG:VIEW") is False
        assert check_permission(MembershipRole.OWNER.value, "Org:View") is False

    def test_all_membership_roles_have_permissions(self):
        """Test that all MembershipRole values have permission mappings."""
        for role in MembershipRole:
            assert role.value in ROLE_PERMISSIONS, f"Role {role.value} missing from ROLE_PERMISSIONS"
