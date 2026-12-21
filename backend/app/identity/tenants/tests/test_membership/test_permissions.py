"""
Tests for membership permissions module.
"""

from unittest.mock import Mock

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
from app.identity.tenants.models import Membership, MembershipRole
from app.identity.tenants.permissions import Permission


class TestGetEffectivePermissions:
    """Tests for get_effective_permissions function."""

    def test_includes_role_permissions(self):
        """Test that role permissions are included."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.MEMBER.value
        membership.custom_permissions = []

        perms = get_effective_permissions(membership)

        assert Permission.DOCUMENT_CREATE.value in perms
        assert Permission.CHAT_CREATE.value in perms

    def test_includes_custom_permissions(self):
        """Test that custom permissions are included."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.VIEWER.value
        membership.custom_permissions = ["custom:permission"]

        perms = get_effective_permissions(membership)

        assert "custom:permission" in perms

    def test_deduplicates_permissions(self):
        """Test that duplicate permissions are removed."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.MEMBER.value
        membership.custom_permissions = [Permission.DOCUMENT_CREATE.value]

        perms = get_effective_permissions(membership)

        assert perms.count(Permission.DOCUMENT_CREATE.value) == 1


class TestCheckMembershipPermission:
    """Tests for check_membership_permission function."""

    def test_owner_has_all_permissions(self):
        """Test that owner has all permissions."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.OWNER.value
        membership.custom_permissions = []

        assert check_membership_permission(membership, Permission.ORG_DELETE) is True
        assert check_membership_permission(membership, Permission.DOCUMENT_CREATE) is True

    def test_admin_lacks_owner_permissions(self):
        """Test that admin lacks owner-only permissions."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.ADMIN.value
        membership.custom_permissions = []

        assert check_membership_permission(membership, Permission.ORG_DELETE) is False
        assert check_membership_permission(membership, Permission.TEAM_CREATE) is True

    def test_viewer_has_read_only_permissions(self):
        """Test that viewer has read-only permissions."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.VIEWER.value
        membership.custom_permissions = []

        assert check_membership_permission(membership, Permission.DOCUMENT_READ) is True
        assert check_membership_permission(membership, Permission.DOCUMENT_CREATE) is False

    def test_custom_permission_grants_access(self):
        """Test that custom permission grants access."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.VIEWER.value
        membership.custom_permissions = [Permission.DOCUMENT_CREATE.value]

        assert check_membership_permission(membership, Permission.DOCUMENT_CREATE) is True


class TestHasAnyMembershipPermission:
    """Tests for has_any_membership_permission function."""

    def test_returns_true_if_has_any(self):
        """Test that True is returned if any permission is held."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.MEMBER.value
        membership.custom_permissions = []

        result = has_any_membership_permission(
            membership,
            [Permission.ORG_DELETE, Permission.DOCUMENT_CREATE],
        )

        assert result is True

    def test_returns_false_if_has_none(self):
        """Test that False is returned if no permission is held."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.VIEWER.value
        membership.custom_permissions = []

        result = has_any_membership_permission(
            membership,
            [Permission.DOCUMENT_CREATE, Permission.TEAM_CREATE],
        )

        assert result is False


class TestHasAllMembershipPermissions:
    """Tests for has_all_membership_permissions function."""

    def test_returns_true_if_has_all(self):
        """Test that True is returned if all permissions are held."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.ADMIN.value
        membership.custom_permissions = []

        result = has_all_membership_permissions(
            membership,
            [Permission.TEAM_CREATE, Permission.DOCUMENT_CREATE],
        )

        assert result is True

    def test_returns_false_if_missing_any(self):
        """Test that False is returned if any permission is missing."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.MEMBER.value
        membership.custom_permissions = []

        result = has_all_membership_permissions(
            membership,
            [Permission.TEAM_CREATE, Permission.DOCUMENT_CREATE],
        )

        assert result is False


class TestCanManageMember:
    """Tests for can_manage_member function."""

    def test_owner_can_manage_admin(self):
        """Test that owner can manage admin."""
        actor = Mock(spec=Membership)
        actor.role = MembershipRole.OWNER.value
        target = Mock(spec=Membership)
        target.role = MembershipRole.ADMIN.value

        assert can_manage_member(actor, target) is True

    def test_admin_can_manage_member(self):
        """Test that admin can manage member."""
        actor = Mock(spec=Membership)
        actor.role = MembershipRole.ADMIN.value
        target = Mock(spec=Membership)
        target.role = MembershipRole.MEMBER.value

        assert can_manage_member(actor, target) is True

    def test_admin_cannot_manage_owner(self):
        """Test that admin cannot manage owner."""
        actor = Mock(spec=Membership)
        actor.role = MembershipRole.ADMIN.value
        target = Mock(spec=Membership)
        target.role = MembershipRole.OWNER.value

        assert can_manage_member(actor, target) is False

    def test_member_cannot_manage_viewer(self):
        """Test that member cannot manage viewer."""
        actor = Mock(spec=Membership)
        actor.role = MembershipRole.MEMBER.value
        target = Mock(spec=Membership)
        target.role = MembershipRole.VIEWER.value

        assert can_manage_member(actor, target) is False


class TestCanAssignRole:
    """Tests for can_assign_role function."""

    def test_owner_can_assign_admin(self):
        """Test that owner can assign admin role."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.OWNER.value

        assert can_assign_role(membership, MembershipRole.ADMIN) is True

    def test_owner_cannot_assign_owner(self):
        """Test that owner cannot assign owner role."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.OWNER.value

        assert can_assign_role(membership, MembershipRole.OWNER) is False

    def test_admin_can_assign_member(self):
        """Test that admin can assign member role."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.ADMIN.value

        assert can_assign_role(membership, MembershipRole.MEMBER) is True

    def test_admin_cannot_assign_admin(self):
        """Test that admin cannot assign admin role."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.ADMIN.value

        assert can_assign_role(membership, MembershipRole.ADMIN) is False

    def test_member_cannot_assign_roles(self):
        """Test that member cannot assign any roles."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.MEMBER.value

        assert can_assign_role(membership, MembershipRole.VIEWER) is False


class TestCanInviteMember:
    """Tests for can_invite_member function."""

    def test_admin_can_invite(self):
        """Test that admin can invite."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.ADMIN.value
        membership.custom_permissions = []

        assert can_invite_member(membership) is True

    def test_member_cannot_invite(self):
        """Test that member cannot invite."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.MEMBER.value
        membership.custom_permissions = []

        assert can_invite_member(membership) is False


class TestCanRemoveMember:
    """Tests for can_remove_member function."""

    def test_admin_can_remove_member(self):
        """Test that admin can remove member."""
        actor = Mock(spec=Membership)
        actor.role = MembershipRole.ADMIN.value
        actor.custom_permissions = []

        target = Mock(spec=Membership)
        target.role = MembershipRole.MEMBER.value

        assert can_remove_member(actor, target) is True

    def test_cannot_remove_owner(self):
        """Test that owner cannot be removed."""
        actor = Mock(spec=Membership)
        actor.role = MembershipRole.ADMIN.value
        actor.custom_permissions = []

        target = Mock(spec=Membership)
        target.role = MembershipRole.OWNER.value

        assert can_remove_member(actor, target) is False

    def test_member_cannot_remove_others(self):
        """Test that member cannot remove others."""
        actor = Mock(spec=Membership)
        actor.role = MembershipRole.MEMBER.value
        actor.custom_permissions = []

        target = Mock(spec=Membership)
        target.role = MembershipRole.VIEWER.value

        assert can_remove_member(actor, target) is False


class TestCanUpdateMemberRole:
    """Tests for can_update_member_role function."""

    def test_owner_can_promote_member_to_admin(self):
        """Test that owner can promote member to admin."""
        actor = Mock(spec=Membership)
        actor.role = MembershipRole.OWNER.value
        actor.custom_permissions = []

        target = Mock(spec=Membership)
        target.role = MembershipRole.MEMBER.value

        assert can_update_member_role(actor, target, MembershipRole.ADMIN) is True

    def test_admin_cannot_promote_to_admin(self):
        """Test that admin cannot promote others to admin."""
        actor = Mock(spec=Membership)
        actor.role = MembershipRole.ADMIN.value
        actor.custom_permissions = []

        target = Mock(spec=Membership)
        target.role = MembershipRole.MEMBER.value

        assert can_update_member_role(actor, target, MembershipRole.ADMIN) is False

    def test_member_cannot_update_roles(self):
        """Test that member cannot update any roles."""
        actor = Mock(spec=Membership)
        actor.role = MembershipRole.MEMBER.value
        actor.custom_permissions = []

        target = Mock(spec=Membership)
        target.role = MembershipRole.VIEWER.value

        assert can_update_member_role(actor, target, MembershipRole.MEMBER) is False


class TestIsOrganizationAdmin:
    """Tests for is_organization_admin function."""

    def test_owner_is_admin(self):
        """Test that owner is considered admin."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.OWNER.value

        assert is_organization_admin(membership) is True

    def test_admin_is_admin(self):
        """Test that admin is considered admin."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.ADMIN.value

        assert is_organization_admin(membership) is True

    def test_member_is_not_admin(self):
        """Test that member is not considered admin."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.MEMBER.value

        assert is_organization_admin(membership) is False


class TestIsOrganizationOwner:
    """Tests for is_organization_owner function."""

    def test_owner_is_owner(self):
        """Test that owner is owner."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.OWNER.value

        assert is_organization_owner(membership) is True

    def test_admin_is_not_owner(self):
        """Test that admin is not owner."""
        membership = Mock(spec=Membership)
        membership.role = MembershipRole.ADMIN.value

        assert is_organization_owner(membership) is False
