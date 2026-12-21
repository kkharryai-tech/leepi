"""
Tests for the permissions module decorators.

Comprehensive tests for FastAPI permission decorators.
Target: 30+ tests
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi import HTTPException, status
from fastapi.testclient import TestClient
from fastapi import FastAPI, Depends

from app.security.permissions.decorators import (
    RequirePermission,
    RequireRole,
    RequireOrgMembership,
    _get_current_user_id,
    _get_org_id_from_request,
    check_permission_helper,
    get_user_permissions_helper,
)


@pytest.fixture
def mock_request():
    """Create a mock request object."""
    request = MagicMock()
    request.state = MagicMock()
    request.state.user_id = None
    request.state.org_id = None
    request.path_params = {}
    request.query_params = {}
    request.client = MagicMock()
    request.client.host = "127.0.0.1"
    request.headers = {"user-agent": "Test Agent"}
    request.url = MagicMock()
    request.url.path = "/test"
    return request


@pytest.fixture
def mock_db():
    """Create a mock database session."""
    return MagicMock()


class TestGetCurrentUserId:
    """Tests for _get_current_user_id helper."""

    @pytest.mark.asyncio
    async def test_returns_user_id_from_state(self, mock_request):
        """Test extracting user_id from request state."""
        mock_request.state.user_id = "user-123"

        result = await _get_current_user_id(mock_request)

        assert result == "user-123"

    @pytest.mark.asyncio
    async def test_returns_none_when_not_set(self, mock_request):
        """Test returns None when user_id is not set."""
        mock_request.state.user_id = None

        result = await _get_current_user_id(mock_request)

        assert result is None


class TestGetOrgIdFromRequest:
    """Tests for _get_org_id_from_request helper."""

    @pytest.mark.asyncio
    async def test_extracts_org_id_from_path_params(self, mock_request):
        """Test extracting org_id from path parameters."""
        mock_request.path_params = {"org_id": "org-123"}

        result = await _get_org_id_from_request(mock_request)

        assert result == "org-123"

    @pytest.mark.asyncio
    async def test_extracts_org_id_from_query_params(self, mock_request):
        """Test extracting org_id from query parameters."""
        mock_request.path_params = {}
        mock_request.query_params = MagicMock()
        mock_request.query_params.get.return_value = "org-456"

        result = await _get_org_id_from_request(mock_request)

        assert result == "org-456"

    @pytest.mark.asyncio
    async def test_extracts_org_id_from_state(self, mock_request):
        """Test extracting org_id from request state."""
        mock_request.path_params = {}
        mock_request.query_params = MagicMock()
        mock_request.query_params.get.return_value = None
        mock_request.state.org_id = "org-789"

        result = await _get_org_id_from_request(mock_request)

        assert result == "org-789"

    @pytest.mark.asyncio
    async def test_returns_none_when_not_found(self, mock_request):
        """Test returns None when org_id is not found."""
        mock_request.path_params = {}
        mock_request.query_params = MagicMock()
        mock_request.query_params.get.return_value = None
        mock_request.state.org_id = None

        result = await _get_org_id_from_request(mock_request)

        assert result is None


class TestRequirePermissionDecorator:
    """Tests for RequirePermission dependency class."""

    @pytest.mark.asyncio
    async def test_allows_when_has_permission(self, mock_request, mock_db):
        """Test allows request when user has permission."""
        mock_request.state.user_id = "user-123"
        mock_request.path_params = {"org_id": "org-123"}

        with patch(
            "app.security.permissions.decorators.PermissionService"
        ) as MockService:
            mock_service = MockService.return_value
            mock_service.check_permission = AsyncMock(return_value=True)

            require_perm = RequirePermission("documents", "read")

            # Should not raise
            await require_perm(mock_request, mock_db)

    @pytest.mark.asyncio
    async def test_denies_when_no_permission(self, mock_request, mock_db):
        """Test denies request when user lacks permission."""
        mock_request.state.user_id = "user-123"
        mock_request.path_params = {"org_id": "org-123"}

        with patch(
            "app.security.permissions.decorators.PermissionService"
        ) as MockService:
            mock_service = MockService.return_value
            mock_service.check_permission = AsyncMock(return_value=False)

            require_perm = RequirePermission("documents", "delete")

            with pytest.raises(HTTPException) as exc_info:
                await require_perm(mock_request, mock_db)

            assert exc_info.value.status_code == status.HTTP_403_FORBIDDEN
            assert "documents:delete" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_denies_unauthenticated(self, mock_request, mock_db):
        """Test denies unauthenticated requests."""
        mock_request.state.user_id = None

        require_perm = RequirePermission("documents", "read")

        with pytest.raises(HTTPException) as exc_info:
            await require_perm(mock_request, mock_db)

        assert exc_info.value.status_code == status.HTTP_401_UNAUTHORIZED

    @pytest.mark.asyncio
    async def test_requires_org_id(self, mock_request, mock_db):
        """Test requires org_id in request."""
        mock_request.state.user_id = "user-123"
        mock_request.path_params = {}
        mock_request.query_params = MagicMock()
        mock_request.query_params.get.return_value = None
        mock_request.state.org_id = None

        require_perm = RequirePermission("documents", "read")

        with pytest.raises(HTTPException) as exc_info:
            await require_perm(mock_request, mock_db)

        assert exc_info.value.status_code == status.HTTP_400_BAD_REQUEST
        assert "Organization ID" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_passes_request_metadata(self, mock_request, mock_db):
        """Test passes IP and user agent to permission service."""
        mock_request.state.user_id = "user-123"
        mock_request.path_params = {"org_id": "org-123"}

        with patch(
            "app.security.permissions.decorators.PermissionService"
        ) as MockService:
            mock_service = MockService.return_value
            mock_service.check_permission = AsyncMock(return_value=True)

            require_perm = RequirePermission("documents", "read")
            await require_perm(mock_request, mock_db)

            mock_service.check_permission.assert_called_once()
            call_kwargs = mock_service.check_permission.call_args.kwargs
            assert call_kwargs["ip_address"] == "127.0.0.1"
            assert call_kwargs["user_agent"] == "Test Agent"


class TestRequireRoleDecorator:
    """Tests for RequireRole dependency class."""

    @pytest.mark.asyncio
    async def test_allows_when_has_role(self, mock_request, mock_db):
        """Test allows request when user has required role."""
        mock_request.state.user_id = "user-123"
        mock_request.path_params = {"org_id": "org-123"}

        with patch(
            "app.security.permissions.decorators.PermissionService"
        ) as MockService:
            mock_service = MockService.return_value
            mock_service.has_role = AsyncMock(return_value=True)

            require_role = RequireRole(["admin", "owner"])

            # Should not raise
            await require_role(mock_request, mock_db)

    @pytest.mark.asyncio
    async def test_allows_any_of_multiple_roles(self, mock_request, mock_db):
        """Test allows request when user has any of multiple roles."""
        mock_request.state.user_id = "user-123"
        mock_request.path_params = {"org_id": "org-123"}

        with patch(
            "app.security.permissions.decorators.PermissionService"
        ) as MockService:
            mock_service = MockService.return_value
            mock_service.has_role = AsyncMock(return_value=True)

            require_role = RequireRole(["viewer", "member", "admin", "owner"])
            await require_role(mock_request, mock_db)

            # Check that all roles were passed
            mock_service.has_role.assert_called_once()
            call_args = mock_service.has_role.call_args
            assert call_args[0][2] == ["viewer", "member", "admin", "owner"]

    @pytest.mark.asyncio
    async def test_denies_when_no_matching_role(self, mock_request, mock_db):
        """Test denies request when user has no matching role."""
        mock_request.state.user_id = "user-123"
        mock_request.path_params = {"org_id": "org-123"}

        with patch(
            "app.security.permissions.decorators.PermissionService"
        ) as MockService:
            mock_service = MockService.return_value
            mock_service.has_role = AsyncMock(return_value=False)

            require_role = RequireRole(["admin", "owner"])

            with pytest.raises(HTTPException) as exc_info:
                await require_role(mock_request, mock_db)

            assert exc_info.value.status_code == status.HTTP_403_FORBIDDEN

    @pytest.mark.asyncio
    async def test_denies_unauthenticated(self, mock_request, mock_db):
        """Test denies unauthenticated requests."""
        mock_request.state.user_id = None

        require_role = RequireRole(["admin"])

        with pytest.raises(HTTPException) as exc_info:
            await require_role(mock_request, mock_db)

        assert exc_info.value.status_code == status.HTTP_401_UNAUTHORIZED

    @pytest.mark.asyncio
    async def test_error_message_lists_roles(self, mock_request, mock_db):
        """Test error message lists required roles."""
        mock_request.state.user_id = "user-123"
        mock_request.path_params = {"org_id": "org-123"}

        with patch(
            "app.security.permissions.decorators.PermissionService"
        ) as MockService:
            mock_service = MockService.return_value
            mock_service.has_role = AsyncMock(return_value=False)

            require_role = RequireRole(["admin", "owner"])

            with pytest.raises(HTTPException) as exc_info:
                await require_role(mock_request, mock_db)

            assert "admin" in exc_info.value.detail
            assert "owner" in exc_info.value.detail


class TestRequireOrgMembershipDecorator:
    """Tests for RequireOrgMembership dependency class."""

    @pytest.mark.asyncio
    async def test_allows_org_member(self, mock_request, mock_db):
        """Test allows request when user is org member."""
        mock_request.state.user_id = "user-123"
        mock_request.path_params = {"org_id": "org-123"}

        with patch(
            "app.security.permissions.decorators.PermissionService"
        ) as MockService:
            mock_service = MockService.return_value
            mock_service.is_org_member = AsyncMock(return_value=True)

            require_membership = RequireOrgMembership()

            # Should not raise
            await require_membership(mock_request, mock_db)

    @pytest.mark.asyncio
    async def test_denies_non_member(self, mock_request, mock_db):
        """Test denies request when user is not a member."""
        mock_request.state.user_id = "user-123"
        mock_request.path_params = {"org_id": "org-123"}

        with patch(
            "app.security.permissions.decorators.PermissionService"
        ) as MockService:
            mock_service = MockService.return_value
            mock_service.is_org_member = AsyncMock(return_value=False)

            require_membership = RequireOrgMembership()

            with pytest.raises(HTTPException) as exc_info:
                await require_membership(mock_request, mock_db)

            assert exc_info.value.status_code == status.HTTP_403_FORBIDDEN
            assert "not a member" in exc_info.value.detail.lower()

    @pytest.mark.asyncio
    async def test_denies_unauthenticated(self, mock_request, mock_db):
        """Test denies unauthenticated requests."""
        mock_request.state.user_id = None

        require_membership = RequireOrgMembership()

        with pytest.raises(HTTPException) as exc_info:
            await require_membership(mock_request, mock_db)

        assert exc_info.value.status_code == status.HTTP_401_UNAUTHORIZED

    @pytest.mark.asyncio
    async def test_requires_org_id(self, mock_request, mock_db):
        """Test requires org_id in request."""
        mock_request.state.user_id = "user-123"
        mock_request.path_params = {}
        mock_request.query_params = MagicMock()
        mock_request.query_params.get.return_value = None
        mock_request.state.org_id = None

        require_membership = RequireOrgMembership()

        with pytest.raises(HTTPException) as exc_info:
            await require_membership(mock_request, mock_db)

        assert exc_info.value.status_code == status.HTTP_400_BAD_REQUEST


class TestCheckPermissionHelper:
    """Tests for check_permission_helper function."""

    @pytest.mark.asyncio
    async def test_returns_true_when_allowed(self, mock_db):
        """Test returns True when permission is granted."""
        with patch(
            "app.security.permissions.decorators.PermissionService"
        ) as MockService:
            mock_service = MockService.return_value
            mock_service.check_permission = AsyncMock(return_value=True)

            result = await check_permission_helper(
                "user-123", "org-123", "documents", "read", mock_db
            )

            assert result is True

    @pytest.mark.asyncio
    async def test_returns_false_when_denied(self, mock_db):
        """Test returns False when permission is denied."""
        with patch(
            "app.security.permissions.decorators.PermissionService"
        ) as MockService:
            mock_service = MockService.return_value
            mock_service.check_permission = AsyncMock(return_value=False)

            result = await check_permission_helper(
                "user-123", "org-123", "billing", "update", mock_db
            )

            assert result is False


class TestGetUserPermissionsHelper:
    """Tests for get_user_permissions_helper function."""

    @pytest.mark.asyncio
    async def test_returns_permissions(self, mock_db):
        """Test returns user permissions."""
        with patch(
            "app.security.permissions.decorators.PermissionService"
        ) as MockService:
            mock_service = MockService.return_value
            mock_service.get_user_permissions = AsyncMock(
                return_value=["documents:read", "queries:create"]
            )

            result = await get_user_permissions_helper("user-123", "org-123", mock_db)

            assert len(result) == 2
            assert "documents:read" in result

    @pytest.mark.asyncio
    async def test_returns_empty_for_non_member(self, mock_db):
        """Test returns empty list for non-members."""
        with patch(
            "app.security.permissions.decorators.PermissionService"
        ) as MockService:
            mock_service = MockService.return_value
            mock_service.get_user_permissions = AsyncMock(return_value=[])

            result = await get_user_permissions_helper("user-123", "org-123", mock_db)

            assert result == []


class TestRequirePermissionInit:
    """Tests for RequirePermission initialization."""

    def test_init_with_resource_and_action(self):
        """Test initialization with resource and action."""
        require_perm = RequirePermission("documents", "read")

        assert require_perm.resource == "documents"
        assert require_perm.action == "read"

    def test_init_with_org_id_param(self):
        """Test initialization with custom org_id parameter."""
        require_perm = RequirePermission("documents", "read", org_id_param="organization_id")

        assert require_perm.org_id_param == "organization_id"


class TestRequireRoleInit:
    """Tests for RequireRole initialization."""

    def test_init_with_single_role(self):
        """Test initialization with single role."""
        require_role = RequireRole(["admin"])

        assert require_role.roles == ["admin"]

    def test_init_with_multiple_roles(self):
        """Test initialization with multiple roles."""
        require_role = RequireRole(["admin", "owner", "member"])

        assert len(require_role.roles) == 3
        assert "admin" in require_role.roles
