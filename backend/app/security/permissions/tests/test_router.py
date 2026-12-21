"""
Tests for the permissions module router.

Tests FastAPI endpoints for RBAC.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from fastapi.testclient import TestClient
from fastapi import FastAPI
from datetime import datetime

from app.security.permissions.router import router, get_permission_service
from app.identity.auth.dependencies import get_current_user
from app.security.permissions.models import Role, RoleAssignment
from app.platform.exceptions import NotFoundError, ConflictError, AuthorizationError


# Shared mock user for auth override — matches org_id in test URLs
_MOCK_USER = MagicMock()
_MOCK_USER.id = "user-123"
_MOCK_USER.org_id = "org-123"


@pytest.fixture
def app():
    """Create test FastAPI app."""
    app = FastAPI()
    app.include_router(router)
    return app


@pytest.fixture
def mock_service():
    """Create mock permission service."""
    return AsyncMock()


def create_mock_role(
    role_id="role-123",
    org_id="org-123",
    name="member",
    is_system=False,
    permissions=None,
):
    """Create a mock Role object."""
    role = MagicMock(spec=Role)
    role.id = role_id
    role.org_id = org_id
    role.name = name
    role.description = None
    role.is_system = is_system
    role.permissions = permissions or ["documents:read"]
    role.created_at = datetime.utcnow()
    role.updated_at = None
    role.created_by_id = None
    role.get_expanded_permissions = MagicMock(return_value=permissions or ["documents:read"])
    return role


class TestListPermissions:
    """Tests for GET /permissions endpoint."""

    def test_list_permissions_success(self, app):
        """Test listing all permissions."""
        async def override_auth():
            return _MOCK_USER

        app.dependency_overrides[get_current_user] = override_auth

        client = TestClient(app)
        response = client.get("/api/v1/permissions")

        assert response.status_code == 200
        data = response.json()
        assert "resources" in data
        assert "documents" in data["resources"]
        assert "create" in data["resources"]["documents"]

        app.dependency_overrides.clear()


class TestListRoles:
    """Tests for GET /organizations/{org_id}/roles endpoint."""

    def test_list_roles_requires_auth(self, app):
        """Test that listing roles requires authentication."""
        client = TestClient(app)
        response = client.get("/api/v1/organizations/org-123/roles")

        assert response.status_code == 401

    def test_list_roles_success(self, app, mock_service):
        """Test listing roles successfully."""
        mock_role = create_mock_role()
        mock_service.is_org_member.return_value = True
        mock_service.list_roles.return_value = [mock_role]
        mock_service.get_role_members_count.return_value = 5

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_permission_service] = override_service

        client = TestClient(app)
        response = client.get("/api/v1/organizations/org-123/roles")

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["name"] == "member"

        app.dependency_overrides.clear()

    def test_list_roles_non_member_forbidden(self, app, mock_service):
        """Test that non-members cannot list roles."""
        mock_service.is_org_member.return_value = False

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_permission_service] = override_service

        client = TestClient(app)
        response = client.get("/api/v1/organizations/org-123/roles")

        assert response.status_code == 403

        app.dependency_overrides.clear()


class TestCreateRole:
    """Tests for POST /organizations/{org_id}/roles endpoint."""

    def test_create_role_requires_auth(self, app):
        """Test that creating role requires authentication."""
        client = TestClient(app)
        response = client.post(
            "/api/v1/organizations/org-123/roles",
            json={"name": "test_role"},
        )

        assert response.status_code == 401

    def test_create_role_success(self, app, mock_service):
        """Test creating a role successfully."""
        mock_role = create_mock_role(name="custom_editor")
        mock_service.check_permission.return_value = True
        mock_service.create_custom_role.return_value = mock_role

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_permission_service] = override_service

        client = TestClient(app)
        response = client.post(
            "/api/v1/organizations/org-123/roles",
            json={
                "name": "custom_editor",
                "description": "Custom editor role",
                "permissions": ["documents:read", "documents:update"],
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "custom_editor"

        app.dependency_overrides.clear()

    def test_create_role_permission_denied(self, app, mock_service):
        """Test that creating role requires permission."""
        mock_service.check_permission.return_value = False

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_permission_service] = override_service

        client = TestClient(app)
        response = client.post(
            "/api/v1/organizations/org-123/roles",
            json={"name": "test_role"},
        )

        assert response.status_code == 403

        app.dependency_overrides.clear()

    def test_create_role_conflict(self, app, mock_service):
        """Test creating duplicate role returns conflict."""
        mock_service.check_permission.return_value = True
        mock_service.create_custom_role.side_effect = ConflictError(
            "Role already exists"
        )

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_permission_service] = override_service

        client = TestClient(app)
        response = client.post(
            "/api/v1/organizations/org-123/roles",
            json={"name": "existing_role"},
        )

        assert response.status_code == 409

        app.dependency_overrides.clear()


class TestGetRole:
    """Tests for GET /organizations/{org_id}/roles/{role_id} endpoint."""

    def test_get_role_success(self, app, mock_service):
        """Test getting role details."""
        mock_role = create_mock_role()
        mock_service.is_org_member.return_value = True
        mock_service.get_role.return_value = mock_role

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_permission_service] = override_service

        client = TestClient(app)
        response = client.get("/api/v1/organizations/org-123/roles/role-123")

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "role-123"
        assert "expanded_permissions" in data

        app.dependency_overrides.clear()

    def test_get_role_not_found(self, app, mock_service):
        """Test getting non-existent role returns 404."""
        mock_service.is_org_member.return_value = True
        mock_service.get_role.side_effect = NotFoundError("Role", "non-existent")

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_permission_service] = override_service

        client = TestClient(app)
        response = client.get("/api/v1/organizations/org-123/roles/non-existent")

        assert response.status_code == 404

        app.dependency_overrides.clear()


class TestUpdateRole:
    """Tests for PATCH /organizations/{org_id}/roles/{role_id} endpoint."""

    def test_update_role_success(self, app, mock_service):
        """Test updating role successfully."""
        mock_role = create_mock_role(name="updated_name")
        mock_service.check_permission.return_value = True
        mock_service.update_role.return_value = mock_role

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_permission_service] = override_service

        client = TestClient(app)
        response = client.patch(
            "/api/v1/organizations/org-123/roles/role-123",
            json={"name": "updated_name"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "updated_name"

        app.dependency_overrides.clear()

    def test_update_system_role_forbidden(self, app, mock_service):
        """Test that system roles cannot be updated."""
        mock_service.check_permission.return_value = True
        mock_service.update_role.side_effect = AuthorizationError(
            "Cannot modify system roles"
        )

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_permission_service] = override_service

        client = TestClient(app)
        response = client.patch(
            "/api/v1/organizations/org-123/roles/role-123",
            json={"name": "new_name"},
        )

        assert response.status_code == 403

        app.dependency_overrides.clear()


class TestDeleteRole:
    """Tests for DELETE /organizations/{org_id}/roles/{role_id} endpoint."""

    def test_delete_role_success(self, app, mock_service):
        """Test deleting role successfully."""
        mock_service.check_permission.return_value = True
        mock_service.delete_role.return_value = None

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_permission_service] = override_service

        client = TestClient(app)
        response = client.delete("/api/v1/organizations/org-123/roles/role-123")

        assert response.status_code == 204

        app.dependency_overrides.clear()

    def test_delete_system_role_forbidden(self, app, mock_service):
        """Test that system roles cannot be deleted."""
        mock_service.check_permission.return_value = True
        mock_service.delete_role.side_effect = AuthorizationError(
            "Cannot delete system roles"
        )

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_permission_service] = override_service

        client = TestClient(app)
        response = client.delete("/api/v1/organizations/org-123/roles/role-123")

        assert response.status_code == 403

        app.dependency_overrides.clear()


class TestAssignRole:
    """Tests for POST /organizations/{org_id}/roles/assign endpoint."""

    def test_assign_role_success(self, app, mock_service):
        """Test assigning role successfully."""
        mock_assignment = MagicMock()
        mock_assignment.id = "assign-123"
        mock_assignment.user_id = "user-456"
        mock_assignment.role_id = "role-123"
        mock_assignment.org_id = "org-123"
        mock_assignment.assigned_by_id = "user-123"
        mock_assignment.assigned_at = datetime.utcnow()
        mock_assignment.is_active = True

        mock_role = create_mock_role()

        mock_service.check_permission.return_value = True
        mock_service.assign_role.return_value = mock_assignment
        mock_service.get_role.return_value = mock_role

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_permission_service] = override_service

        client = TestClient(app)
        response = client.post(
            "/api/v1/organizations/org-123/roles/assign",
            json={"user_id": "user-456", "role_id": "role-123"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["user_id"] == "user-456"
        assert data["role_name"] == "member"

        app.dependency_overrides.clear()


class TestGetMyPermissions:
    """Tests for GET /users/me/permissions endpoint."""

    def test_get_my_permissions_success(self, app, mock_service):
        """Test getting current user's permissions."""
        mock_role = create_mock_role()
        mock_service.get_user_role.return_value = mock_role
        mock_service.get_user_permissions.return_value = ["documents:read"]

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_permission_service] = override_service

        client = TestClient(app)
        response = client.get(
            "/api/v1/users/me/permissions",
            params={"org_id": "org-123"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["user_id"] == "user-123"
        assert data["org_id"] == "org-123"
        assert "documents:read" in data["permissions"]

        app.dependency_overrides.clear()


class TestCheckMyPermission:
    """Tests for GET /users/me/permissions/check endpoint."""

    def test_check_permission_allowed(self, app, mock_service):
        """Test checking permission that is allowed."""
        mock_role = create_mock_role()
        mock_service.check_permission.return_value = True
        mock_service.get_user_role.return_value = mock_role

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_permission_service] = override_service

        client = TestClient(app)
        response = client.get(
            "/api/v1/users/me/permissions/check",
            params={
                "org_id": "org-123",
                "resource": "documents",
                "action": "read",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["allowed"] is True
        assert data["permission"] == "documents:read"

        app.dependency_overrides.clear()

    def test_check_permission_denied(self, app, mock_service):
        """Test checking permission that is denied."""
        mock_role = create_mock_role()
        mock_service.check_permission.return_value = False
        mock_service.get_user_role.return_value = mock_role

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_permission_service] = override_service

        client = TestClient(app)
        response = client.get(
            "/api/v1/users/me/permissions/check",
            params={
                "org_id": "org-123",
                "resource": "billing",
                "action": "update",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["allowed"] is False

        app.dependency_overrides.clear()
