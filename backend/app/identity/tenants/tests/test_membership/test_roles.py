"""
Tests for membership roles module.
"""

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
from app.identity.tenants.models import MembershipRole


class TestRoleDefinitions:
    """Tests for role definitions."""

    def test_all_roles_have_definitions(self):
        """Test that all MembershipRole values have definitions."""
        for role in MembershipRole:
            assert role in ROLE_DEFINITIONS

    def test_owner_has_all_permissions(self):
        """Test that owner has the most permissions."""
        owner_info = ROLE_DEFINITIONS[MembershipRole.OWNER]
        assert len(owner_info.permissions) > 0
        assert owner_info.level == 100

    def test_owner_cannot_be_assigned(self):
        """Test that owner role cannot be directly assigned."""
        owner_info = ROLE_DEFINITIONS[MembershipRole.OWNER]
        assert owner_info.can_be_assigned is False

    def test_assignable_roles_can_be_assigned(self):
        """Test that assignable roles have can_be_assigned=True."""
        for role in [MembershipRole.ADMIN, MembershipRole.MEMBER, MembershipRole.VIEWER]:
            assert ROLE_DEFINITIONS[role].can_be_assigned is True


class TestGetRoleInfo:
    """Tests for get_role_info function."""

    def test_returns_role_info(self):
        """Test that function returns RoleInfo."""
        info = get_role_info(MembershipRole.ADMIN)

        assert isinstance(info, RoleInfo)
        assert info.role == MembershipRole.ADMIN

    def test_role_info_has_all_fields(self):
        """Test that RoleInfo has all required fields."""
        info = get_role_info(MembershipRole.MEMBER)

        assert info.name is not None
        assert info.description is not None
        assert info.level is not None
        assert info.permissions is not None


class TestGetAllRoles:
    """Tests for get_all_roles function."""

    def test_returns_all_roles(self):
        """Test that all roles are returned."""
        roles = get_all_roles()

        assert len(roles) == 4

    def test_sorted_by_level_descending(self):
        """Test that roles are sorted by level (highest first)."""
        roles = get_all_roles()

        for i in range(len(roles) - 1):
            assert roles[i].level >= roles[i + 1].level


class TestGetAssignableRoles:
    """Tests for get_assignable_roles function."""

    def test_excludes_owner(self):
        """Test that owner is not in assignable roles."""
        roles = get_assignable_roles()

        role_enums = [r.role for r in roles]
        assert MembershipRole.OWNER not in role_enums

    def test_includes_admin_member_viewer(self):
        """Test that admin, member, viewer are assignable."""
        roles = get_assignable_roles()

        role_enums = [r.role for r in roles]
        assert MembershipRole.ADMIN in role_enums
        assert MembershipRole.MEMBER in role_enums
        assert MembershipRole.VIEWER in role_enums


class TestCompareRoles:
    """Tests for compare_roles function."""

    def test_owner_higher_than_admin(self):
        """Test that owner is higher than admin."""
        result = compare_roles(MembershipRole.OWNER, MembershipRole.ADMIN)
        assert result > 0

    def test_admin_higher_than_member(self):
        """Test that admin is higher than member."""
        result = compare_roles(MembershipRole.ADMIN, MembershipRole.MEMBER)
        assert result > 0

    def test_member_higher_than_viewer(self):
        """Test that member is higher than viewer."""
        result = compare_roles(MembershipRole.MEMBER, MembershipRole.VIEWER)
        assert result > 0

    def test_same_role_equals_zero(self):
        """Test that comparing same role returns 0."""
        result = compare_roles(MembershipRole.ADMIN, MembershipRole.ADMIN)
        assert result == 0


class TestIsRoleHigher:
    """Tests for is_role_higher function."""

    def test_owner_is_higher_than_admin(self):
        """Test owner > admin."""
        assert is_role_higher(MembershipRole.OWNER, MembershipRole.ADMIN) is True

    def test_admin_is_not_higher_than_owner(self):
        """Test admin < owner."""
        assert is_role_higher(MembershipRole.ADMIN, MembershipRole.OWNER) is False

    def test_same_role_is_not_higher(self):
        """Test role is not higher than itself."""
        assert is_role_higher(MembershipRole.ADMIN, MembershipRole.ADMIN) is False


class TestIsRoleAtLeast:
    """Tests for is_role_at_least function."""

    def test_owner_is_at_least_admin(self):
        """Test owner >= admin."""
        assert is_role_at_least(MembershipRole.OWNER, MembershipRole.ADMIN) is True

    def test_admin_is_at_least_admin(self):
        """Test admin >= admin."""
        assert is_role_at_least(MembershipRole.ADMIN, MembershipRole.ADMIN) is True

    def test_member_is_not_at_least_admin(self):
        """Test member < admin."""
        assert is_role_at_least(MembershipRole.MEMBER, MembershipRole.ADMIN) is False


class TestGetRoleLevel:
    """Tests for get_role_level function."""

    def test_owner_has_highest_level(self):
        """Test that owner has highest level."""
        owner_level = get_role_level(MembershipRole.OWNER)
        admin_level = get_role_level(MembershipRole.ADMIN)

        assert owner_level > admin_level

    def test_viewer_has_lowest_level(self):
        """Test that viewer has lowest level."""
        viewer_level = get_role_level(MembershipRole.VIEWER)
        member_level = get_role_level(MembershipRole.MEMBER)

        assert viewer_level < member_level


class TestValidateRoleChange:
    """Tests for validate_role_change function."""

    def test_valid_promotion_by_owner(self):
        """Test valid promotion by owner."""
        is_valid, error = validate_role_change(
            current_role=MembershipRole.MEMBER,
            new_role=MembershipRole.ADMIN,
            actor_role=MembershipRole.OWNER,
        )

        assert is_valid is True
        assert error is None

    def test_same_role_invalid(self):
        """Test changing to same role is invalid."""
        is_valid, error = validate_role_change(
            current_role=MembershipRole.MEMBER,
            new_role=MembershipRole.MEMBER,
            actor_role=MembershipRole.OWNER,
        )

        assert is_valid is False
        assert "same" in error.lower()

    def test_promote_to_owner_invalid(self):
        """Test that promoting to owner is invalid."""
        is_valid, error = validate_role_change(
            current_role=MembershipRole.ADMIN,
            new_role=MembershipRole.OWNER,
            actor_role=MembershipRole.OWNER,
        )

        assert is_valid is False
        assert "transfer" in error.lower()

    def test_demote_owner_invalid(self):
        """Test that demoting owner is invalid."""
        is_valid, error = validate_role_change(
            current_role=MembershipRole.OWNER,
            new_role=MembershipRole.ADMIN,
            actor_role=MembershipRole.OWNER,
        )

        assert is_valid is False
        assert "transfer" in error.lower()

    def test_member_cannot_change_roles(self):
        """Test that member cannot change roles."""
        is_valid, error = validate_role_change(
            current_role=MembershipRole.VIEWER,
            new_role=MembershipRole.MEMBER,
            actor_role=MembershipRole.MEMBER,
        )

        assert is_valid is False
        assert "owners and admins" in error.lower()

    def test_admin_cannot_promote_to_admin(self):
        """Test that admin cannot promote to admin."""
        is_valid, error = validate_role_change(
            current_role=MembershipRole.MEMBER,
            new_role=MembershipRole.ADMIN,
            actor_role=MembershipRole.ADMIN,
        )

        assert is_valid is False

    def test_admin_cannot_change_other_admin(self):
        """Test that admin cannot change other admin's role."""
        is_valid, error = validate_role_change(
            current_role=MembershipRole.ADMIN,
            new_role=MembershipRole.MEMBER,
            actor_role=MembershipRole.ADMIN,
        )

        assert is_valid is False


class TestGetRoleHierarchy:
    """Tests for get_role_hierarchy function."""

    def test_owner_can_manage_all_others(self):
        """Test that owner can manage all other roles."""
        hierarchy = get_role_hierarchy()
        owner_manageable = hierarchy[MembershipRole.OWNER.value]

        assert MembershipRole.ADMIN.value in owner_manageable
        assert MembershipRole.MEMBER.value in owner_manageable
        assert MembershipRole.VIEWER.value in owner_manageable

    def test_admin_can_manage_member_and_viewer(self):
        """Test that admin can manage member and viewer."""
        hierarchy = get_role_hierarchy()
        admin_manageable = hierarchy[MembershipRole.ADMIN.value]

        assert MembershipRole.MEMBER.value in admin_manageable
        assert MembershipRole.VIEWER.value in admin_manageable
        assert MembershipRole.OWNER.value not in admin_manageable

    def test_member_cannot_manage_anyone(self):
        """Test that member cannot manage anyone."""
        hierarchy = get_role_hierarchy()
        member_manageable = hierarchy[MembershipRole.MEMBER.value]

        assert len(member_manageable) == 0


class TestCanRoleManage:
    """Tests for can_role_manage function."""

    def test_owner_can_manage_admin(self):
        """Test owner can manage admin."""
        assert can_role_manage(MembershipRole.OWNER, MembershipRole.ADMIN) is True

    def test_admin_can_manage_member(self):
        """Test admin can manage member."""
        assert can_role_manage(MembershipRole.ADMIN, MembershipRole.MEMBER) is True

    def test_admin_cannot_manage_owner(self):
        """Test admin cannot manage owner."""
        assert can_role_manage(MembershipRole.ADMIN, MembershipRole.OWNER) is False

    def test_member_cannot_manage_viewer(self):
        """Test member cannot manage viewer."""
        assert can_role_manage(MembershipRole.MEMBER, MembershipRole.VIEWER) is False


class TestGetDefaultRole:
    """Tests for get_default_role function."""

    def test_returns_member(self):
        """Test that default role is member."""
        assert get_default_role() == MembershipRole.MEMBER


class TestParseRole:
    """Tests for parse_role function."""

    def test_parses_valid_role(self):
        """Test parsing valid role string."""
        assert parse_role("admin") == MembershipRole.ADMIN
        assert parse_role("member") == MembershipRole.MEMBER

    def test_parses_uppercase(self):
        """Test parsing uppercase role string."""
        assert parse_role("ADMIN") == MembershipRole.ADMIN

    def test_returns_none_for_invalid(self):
        """Test returning None for invalid role."""
        assert parse_role("invalid") is None
        assert parse_role("") is None


class TestGetRoleDisplayName:
    """Tests for get_role_display_name function."""

    def test_returns_display_name(self):
        """Test that display names are returned."""
        assert get_role_display_name(MembershipRole.OWNER) == "Owner"
        assert get_role_display_name(MembershipRole.ADMIN) == "Admin"
        assert get_role_display_name(MembershipRole.MEMBER) == "Member"
        assert get_role_display_name(MembershipRole.VIEWER) == "Viewer"


class TestGetRoleDescription:
    """Tests for get_role_description function."""

    def test_returns_description(self):
        """Test that descriptions are returned."""
        description = get_role_description(MembershipRole.OWNER)

        assert isinstance(description, str)
        assert len(description) > 0
