"""
Tests for dependencies module.

Tests FastAPI dependency injection for tenant services.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock, AsyncMock
from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.identity.tenants.dependencies import (
    get_tenant_service,
    get_organization_manager,
    get_team_manager,
    get_membership_manager,
    get_invitation_manager,
    get_current_org_id,
    get_current_org,
    get_current_membership,
    require_org_membership,
    require_org_admin,
    require_org_owner,
    require_permission,
    OrgContext,
)
from app.identity.tenants.models import MembershipRole, Organization, Membership
from app.identity.tenants.permissions import Permission


class TestGetTenantService:
    """Tests for get_tenant_service dependency."""

    def test_creates_tenant_service_with_repositories(self):
        """Test that TenantService is created with all repositories."""
        mock_db = Mock(spec=Session)

        with patch(
            "app.identity.tenants.dependencies.OrganizationRepository"
        ) as mock_org_repo, patch(
            "app.identity.tenants.dependencies.TeamRepository"
        ) as mock_team_repo, patch(
            "app.identity.tenants.dependencies.MembershipRepository"
        ) as mock_membership_repo, patch(
            "app.identity.tenants.dependencies.InvitationRepository"
        ) as mock_invitation_repo, patch(
            "app.identity.tenants.dependencies.TenantService"
        ) as mock_service:
            result = get_tenant_service(mock_db)

            mock_org_repo.assert_called_once_with(mock_db)
            mock_team_repo.assert_called_once_with(mock_db)
            mock_membership_repo.assert_called_once_with(mock_db)
            mock_invitation_repo.assert_called_once_with(mock_db)

            mock_service.assert_called_once()

    def test_returns_tenant_service_instance(self):
        """Test that a TenantService instance is returned."""
        mock_db = Mock(spec=Session)

        with patch(
            "app.identity.tenants.dependencies.TenantService"
        ) as mock_service_class:
            mock_service = Mock()
            mock_service_class.return_value = mock_service

            result = get_tenant_service(mock_db)
            assert result == mock_service


class TestGetOrganizationManager:
    """Tests for get_organization_manager dependency."""

    def test_creates_organization_manager(self):
        """Test that OrganizationManager is created."""
        mock_db = Mock(spec=Session)

        with patch(
            "app.identity.tenants.dependencies.OrganizationRepository"
        ) as mock_repo, patch(
            "app.identity.tenants.dependencies.OrganizationManager"
        ) as mock_manager:
            result = get_organization_manager(mock_db)

            mock_repo.assert_called_once_with(mock_db)
            mock_manager.assert_called_once()


class TestGetTeamManager:
    """Tests for get_team_manager dependency."""

    def test_creates_team_manager(self):
        """Test that TeamManager is created."""
        mock_db = Mock(spec=Session)

        with patch(
            "app.identity.tenants.dependencies.TeamRepository"
        ) as mock_repo, patch(
            "app.identity.tenants.dependencies.TeamManager"
        ) as mock_manager:
            result = get_team_manager(mock_db)

            mock_repo.assert_called_once_with(mock_db)
            mock_manager.assert_called_once()


class TestGetMembershipManager:
    """Tests for get_membership_manager dependency."""

    def test_creates_membership_manager(self):
        """Test that MembershipManager is created."""
        mock_db = Mock(spec=Session)

        with patch(
            "app.identity.tenants.dependencies.MembershipRepository"
        ) as mock_repo, patch(
            "app.identity.tenants.dependencies.MembershipManager"
        ) as mock_manager:
            result = get_membership_manager(mock_db)

            mock_repo.assert_called_once_with(mock_db)
            mock_manager.assert_called_once()


class TestGetInvitationManager:
    """Tests for get_invitation_manager dependency."""

    def test_creates_invitation_manager(self):
        """Test that InvitationManager is created."""
        mock_db = Mock(spec=Session)

        with patch(
            "app.identity.tenants.dependencies.InvitationRepository"
        ) as mock_repo, patch(
            "app.identity.tenants.dependencies.InvitationManager"
        ) as mock_manager:
            result = get_invitation_manager(mock_db)

            mock_repo.assert_called_once_with(mock_db)
            mock_manager.assert_called_once()


class TestOrgContext:
    """Tests for OrgContext dataclass."""

    def test_creates_context_with_all_fields(self):
        """Test OrgContext creation with all required fields."""
        mock_org = Mock(spec=Organization)
        mock_membership = Mock(spec=Membership)

        context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=mock_org,
            membership=mock_membership,
        )

        assert context.org_id == "org-123"
        assert context.user_id == "user-456"
        assert context.organization == mock_org
        assert context.membership == mock_membership

    def test_role_property_returns_membership_role(self):
        """Test that role property returns the membership role."""
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.ADMIN.value

        context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=Mock(spec=Organization),
            membership=mock_membership,
        )

        assert context.role == MembershipRole.ADMIN.value

    def test_is_owner_property(self):
        """Test is_owner property."""
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.OWNER.value

        context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=Mock(spec=Organization),
            membership=mock_membership,
        )

        assert context.is_owner is True

    def test_is_owner_false_for_admin(self):
        """Test is_owner is False for admin."""
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.ADMIN.value

        context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=Mock(spec=Organization),
            membership=mock_membership,
        )

        assert context.is_owner is False

    def test_is_admin_property_true_for_admin(self):
        """Test is_admin property for admin role."""
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.ADMIN.value

        context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=Mock(spec=Organization),
            membership=mock_membership,
        )

        assert context.is_admin is True

    def test_is_admin_property_true_for_owner(self):
        """Test is_admin property returns True for owner."""
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.OWNER.value

        context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=Mock(spec=Organization),
            membership=mock_membership,
        )

        assert context.is_admin is True

    def test_is_admin_property_false_for_member(self):
        """Test is_admin property returns False for member."""
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.MEMBER.value

        context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=Mock(spec=Organization),
            membership=mock_membership,
        )

        assert context.is_admin is False


class TestGetCurrentOrgId:
    """Tests for get_current_org_id dependency."""

    def test_returns_org_id_from_path(self):
        """Test returning org_id from path parameter."""
        result = get_current_org_id("org-123")
        assert result == "org-123"

    def test_returns_empty_string_for_none(self):
        """Test handling None org_id."""
        result = get_current_org_id(None)
        assert result is None


class TestGetCurrentOrg:
    """Tests for get_current_org dependency."""

    @pytest.mark.asyncio
    async def test_returns_organization_when_found(self):
        """Test returning organization when found."""
        mock_service = Mock()
        mock_org = Mock(spec=Organization)
        mock_service.get_organization = AsyncMock(return_value=mock_org)

        result = await get_current_org("org-123", mock_service)

        mock_service.get_organization.assert_awaited_once_with("org-123", user_id=None)
        assert result == mock_org

    @pytest.mark.asyncio
    async def test_raises_404_when_not_found(self):
        """Test raising 404 when organization not found."""
        from app.platform.exceptions import NotFoundError

        mock_service = Mock()
        mock_service.get_organization = AsyncMock(
            side_effect=NotFoundError("Organization", "org-123")
        )

        with pytest.raises(HTTPException) as exc_info:
            await get_current_org("org-123", mock_service)

        assert exc_info.value.status_code == 404


class TestGetCurrentMembership:
    """Tests for get_current_membership dependency."""

    @pytest.mark.asyncio
    async def test_returns_membership_when_found(self):
        """Test returning membership when found."""
        mock_service = Mock()
        mock_membership = Mock(spec=Membership)
        mock_service.get_user_membership = AsyncMock(return_value=mock_membership)

        result = await get_current_membership("org-123", "user-456", mock_service)

        mock_service.get_user_membership.assert_awaited_once_with("user-456", "org-123")
        assert result == mock_membership

    @pytest.mark.asyncio
    async def test_raises_403_when_not_member(self):
        """Test raising 403 when user is not a member."""
        mock_service = Mock()
        mock_service.get_user_membership = AsyncMock(return_value=None)

        with pytest.raises(HTTPException) as exc_info:
            await get_current_membership("org-123", "user-456", mock_service)

        assert exc_info.value.status_code == 403
        assert "not a member" in exc_info.value.detail.lower()


class TestRequireOrgMembership:
    """Tests for require_org_membership dependency."""

    @pytest.mark.asyncio
    async def test_returns_org_context_when_member(self):
        """Test returning OrgContext when user is a member."""
        mock_org = Mock(spec=Organization)
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.MEMBER.value

        result = await require_org_membership(
            org_id="org-123",
            user_id="user-456",
            organization=mock_org,
            membership=mock_membership,
        )

        assert result.org_id == "org-123"
        assert result.user_id == "user-456"
        assert result.organization == mock_org
        assert result.membership == mock_membership


class TestRequireOrgAdmin:
    """Tests for require_org_admin dependency."""

    @pytest.mark.asyncio
    async def test_returns_context_for_admin(self):
        """Test returning context for admin role."""
        mock_org = Mock(spec=Organization)
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.ADMIN.value
        mock_membership.role_enum = MembershipRole.ADMIN

        mock_context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=mock_org,
            membership=mock_membership,
        )

        result = await require_org_admin(mock_context)
        assert result == mock_context

    @pytest.mark.asyncio
    async def test_returns_context_for_owner(self):
        """Test returning context for owner role."""
        mock_org = Mock(spec=Organization)
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.OWNER.value
        mock_membership.role_enum = MembershipRole.OWNER

        mock_context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=mock_org,
            membership=mock_membership,
        )

        result = await require_org_admin(mock_context)
        assert result == mock_context

    @pytest.mark.asyncio
    async def test_raises_403_for_member(self):
        """Test raising 403 for member role."""
        mock_org = Mock(spec=Organization)
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.MEMBER.value
        mock_membership.role_enum = MembershipRole.MEMBER

        mock_context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=mock_org,
            membership=mock_membership,
        )

        with pytest.raises(HTTPException) as exc_info:
            await require_org_admin(mock_context)

        assert exc_info.value.status_code == 403
        assert "admin" in exc_info.value.detail.lower()

    @pytest.mark.asyncio
    async def test_raises_403_for_viewer(self):
        """Test raising 403 for viewer role."""
        mock_org = Mock(spec=Organization)
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.VIEWER.value
        mock_membership.role_enum = MembershipRole.VIEWER

        mock_context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=mock_org,
            membership=mock_membership,
        )

        with pytest.raises(HTTPException) as exc_info:
            await require_org_admin(mock_context)

        assert exc_info.value.status_code == 403


class TestRequireOrgOwner:
    """Tests for require_org_owner dependency."""

    @pytest.mark.asyncio
    async def test_returns_context_for_owner(self):
        """Test returning context for owner role."""
        mock_org = Mock(spec=Organization)
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.OWNER.value
        mock_membership.role_enum = MembershipRole.OWNER

        mock_context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=mock_org,
            membership=mock_membership,
        )

        result = await require_org_owner(mock_context)
        assert result == mock_context

    @pytest.mark.asyncio
    async def test_raises_403_for_admin(self):
        """Test raising 403 for admin role."""
        mock_org = Mock(spec=Organization)
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.ADMIN.value
        mock_membership.role_enum = MembershipRole.ADMIN

        mock_context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=mock_org,
            membership=mock_membership,
        )

        with pytest.raises(HTTPException) as exc_info:
            await require_org_owner(mock_context)

        assert exc_info.value.status_code == 403
        assert "owner" in exc_info.value.detail.lower()

    @pytest.mark.asyncio
    async def test_raises_403_for_member(self):
        """Test raising 403 for member role."""
        mock_org = Mock(spec=Organization)
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.MEMBER.value
        mock_membership.role_enum = MembershipRole.MEMBER

        mock_context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=mock_org,
            membership=mock_membership,
        )

        with pytest.raises(HTTPException) as exc_info:
            await require_org_owner(mock_context)

        assert exc_info.value.status_code == 403


class TestRequirePermission:
    """Tests for require_permission dependency factory."""

    def test_creates_dependency_for_permission(self):
        """Test creating a dependency for a specific permission."""
        dependency = require_permission(Permission.DOCUMENT_CREATE)

        assert callable(dependency)

    @pytest.mark.asyncio
    async def test_allows_when_permission_granted(self):
        """Test allowing access when permission is granted."""
        mock_org = Mock(spec=Organization)
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.MEMBER.value

        mock_context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=mock_org,
            membership=mock_membership,
        )

        dependency = require_permission(Permission.DOCUMENT_CREATE)
        # Member has document:create permission
        result = await dependency(mock_context)
        assert result == mock_context

    @pytest.mark.asyncio
    async def test_raises_403_when_permission_denied(self):
        """Test raising 403 when permission is denied."""
        mock_org = Mock(spec=Organization)
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.VIEWER.value

        mock_context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=mock_org,
            membership=mock_membership,
        )

        dependency = require_permission(Permission.DOCUMENT_CREATE)
        # Viewer doesn't have document:create permission
        with pytest.raises(HTTPException) as exc_info:
            await dependency(mock_context)

        assert exc_info.value.status_code == 403
        assert "permission" in exc_info.value.detail.lower()

    @pytest.mark.asyncio
    async def test_owner_has_all_permissions(self):
        """Test that owner has all permissions."""
        mock_org = Mock(spec=Organization)
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.OWNER.value

        mock_context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=mock_org,
            membership=mock_membership,
        )

        # Test a permission that only owner has
        dependency = require_permission(Permission.ORG_DELETE)
        result = await dependency(mock_context)
        assert result == mock_context

    @pytest.mark.asyncio
    async def test_admin_lacks_owner_only_permissions(self):
        """Test that admin lacks owner-only permissions."""
        mock_org = Mock(spec=Organization)
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.ADMIN.value

        mock_context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=mock_org,
            membership=mock_membership,
        )

        dependency = require_permission(Permission.ORG_DELETE)
        with pytest.raises(HTTPException) as exc_info:
            await dependency(mock_context)

        assert exc_info.value.status_code == 403


class TestMultiplePermissions:
    """Tests for checking multiple permissions."""

    @pytest.mark.asyncio
    async def test_check_any_permission(self):
        """Test checking if user has any of multiple permissions."""
        from app.identity.tenants.dependencies import require_any_permission

        mock_org = Mock(spec=Organization)
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.MEMBER.value

        mock_context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=mock_org,
            membership=mock_membership,
        )

        # Member has DOCUMENT_CREATE but not ORG_UPDATE
        dependency = require_any_permission(
            [Permission.ORG_UPDATE, Permission.DOCUMENT_CREATE]
        )
        result = await dependency(mock_context)
        assert result == mock_context

    @pytest.mark.asyncio
    async def test_check_any_permission_denied(self):
        """Test that require_any_permission raises when none granted."""
        from app.identity.tenants.dependencies import require_any_permission

        mock_org = Mock(spec=Organization)
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.VIEWER.value

        mock_context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=mock_org,
            membership=mock_membership,
        )

        # Viewer has neither of these
        dependency = require_any_permission(
            [Permission.DOCUMENT_CREATE, Permission.TEAM_CREATE]
        )
        with pytest.raises(HTTPException) as exc_info:
            await dependency(mock_context)

        assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    async def test_check_all_permissions(self):
        """Test checking if user has all permissions."""
        from app.identity.tenants.dependencies import require_all_permissions

        mock_org = Mock(spec=Organization)
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.ADMIN.value

        mock_context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=mock_org,
            membership=mock_membership,
        )

        # Admin has both TEAM_CREATE and DOCUMENT_CREATE
        dependency = require_all_permissions(
            [Permission.TEAM_CREATE, Permission.DOCUMENT_CREATE]
        )
        result = await dependency(mock_context)
        assert result == mock_context

    @pytest.mark.asyncio
    async def test_check_all_permissions_denied(self):
        """Test that require_all_permissions raises when any missing."""
        from app.identity.tenants.dependencies import require_all_permissions

        mock_org = Mock(spec=Organization)
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.MEMBER.value

        mock_context = OrgContext(
            org_id="org-123",
            user_id="user-456",
            organization=mock_org,
            membership=mock_membership,
        )

        # Member has DOCUMENT_CREATE but not TEAM_CREATE
        dependency = require_all_permissions(
            [Permission.TEAM_CREATE, Permission.DOCUMENT_CREATE]
        )
        with pytest.raises(HTTPException) as exc_info:
            await dependency(mock_context)

        assert exc_info.value.status_code == 403
