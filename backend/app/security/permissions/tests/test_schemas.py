"""
Tests for the permissions module schemas.

Tests Pydantic validation for RBAC schemas.
"""

import pytest
from datetime import datetime
from pydantic import ValidationError as PydanticValidationError

from app.security.permissions.schemas import (
    PermissionResponse,
    PermissionListResponse,
    RoleBase,
    RoleCreate,
    RoleUpdate,
    RoleResponse,
    RoleListResponse,
    RoleDetailResponse,
    RoleAssignmentCreate,
    RoleAssignmentResponse,
    UserPermissionsResponse,
    PermissionCheckResponse,
)


class TestPermissionResponse:
    """Tests for PermissionResponse schema."""

    def test_valid_permission_response(self):
        """Test creating a valid permission response."""
        response = PermissionResponse(
            id="perm-123",
            resource="documents",
            action="create",
            description="Create documents",
            permission_string="documents:create",
            created_at=datetime.utcnow(),
        )

        assert response.id == "perm-123"
        assert response.resource == "documents"
        assert response.action == "create"
        assert response.description == "Create documents"
        assert response.permission_string == "documents:create"

    def test_permission_response_without_description(self):
        """Test permission response with optional description."""
        response = PermissionResponse(
            id="perm-123",
            resource="documents",
            action="read",
            permission_string="documents:read",
            created_at=datetime.utcnow(),
        )

        assert response.description is None


class TestPermissionListResponse:
    """Tests for PermissionListResponse schema."""

    def test_valid_permission_list_response(self):
        """Test creating a valid permission list response."""
        response = PermissionListResponse(
            resources={
                "documents": ["create", "read", "update", "delete"],
                "queries": ["create", "read"],
            }
        )

        assert "documents" in response.resources
        assert "queries" in response.resources
        assert len(response.resources["documents"]) == 4


class TestRoleCreate:
    """Tests for RoleCreate schema."""

    def test_valid_role_create(self):
        """Test creating a valid role create schema."""
        role = RoleCreate(
            name="custom_editor",
            description="Custom editor role",
            permissions=["documents:read", "documents:update"],
        )

        assert role.name == "custom_editor"
        assert role.description == "Custom editor role"
        assert len(role.permissions) == 2

    def test_role_create_minimal(self):
        """Test role create with minimal required fields."""
        role = RoleCreate(name="minimal_role")

        assert role.name == "minimal_role"
        assert role.description is None
        assert role.permissions == []

    def test_role_create_system_role_name_rejected(self):
        """Test that system role names are rejected."""
        with pytest.raises(PydanticValidationError) as exc_info:
            RoleCreate(name="owner")

        assert "system role name" in str(exc_info.value).lower()

    def test_role_create_system_role_name_case_insensitive(self):
        """Test that system role name check is case-insensitive."""
        with pytest.raises(PydanticValidationError):
            RoleCreate(name="ADMIN")

        with pytest.raises(PydanticValidationError):
            RoleCreate(name="Member")

    def test_role_create_invalid_permission_format(self):
        """Test that invalid permission formats are rejected."""
        with pytest.raises(PydanticValidationError) as exc_info:
            RoleCreate(
                name="test_role",
                permissions=["invalid_permission"],
            )

        assert "invalid" in str(exc_info.value).lower()

    def test_role_create_valid_wildcard_permission(self):
        """Test that wildcard permissions are valid."""
        role = RoleCreate(
            name="test_role",
            permissions=["documents:*"],
        )

        assert "documents:*" in role.permissions

    def test_role_create_name_too_long(self):
        """Test that name length is validated."""
        with pytest.raises(PydanticValidationError):
            RoleCreate(name="a" * 100)

    def test_role_create_empty_name(self):
        """Test that empty name is rejected."""
        with pytest.raises(PydanticValidationError):
            RoleCreate(name="")

    def test_role_create_multiple_valid_permissions(self):
        """Test creating role with multiple valid permissions."""
        role = RoleCreate(
            name="multi_perm_role",
            permissions=[
                "documents:read",
                "documents:create",
                "queries:read",
                "analytics:export",
            ],
        )

        assert len(role.permissions) == 4

    def test_role_create_invalid_resource(self):
        """Test that invalid resource names are rejected."""
        with pytest.raises(PydanticValidationError):
            RoleCreate(
                name="test_role",
                permissions=["invalid_resource:read"],
            )

    def test_role_create_invalid_action(self):
        """Test that invalid action names are rejected."""
        with pytest.raises(PydanticValidationError):
            RoleCreate(
                name="test_role",
                permissions=["documents:invalid_action"],
            )


class TestRoleUpdate:
    """Tests for RoleUpdate schema."""

    def test_valid_role_update(self):
        """Test creating a valid role update schema."""
        update = RoleUpdate(
            name="new_name",
            description="New description",
            permissions=["documents:read"],
        )

        assert update.name == "new_name"
        assert update.description == "New description"
        assert update.permissions == ["documents:read"]

    def test_role_update_partial(self):
        """Test partial update with only some fields."""
        update = RoleUpdate(name="just_name")

        assert update.name == "just_name"
        assert update.description is None
        assert update.permissions is None

    def test_role_update_empty(self):
        """Test empty update is valid."""
        update = RoleUpdate()

        assert update.name is None
        assert update.description is None
        assert update.permissions is None

    def test_role_update_system_role_name_rejected(self):
        """Test that system role names are rejected in updates."""
        with pytest.raises(PydanticValidationError):
            RoleUpdate(name="viewer")

    def test_role_update_invalid_permission(self):
        """Test that invalid permissions are rejected in updates."""
        with pytest.raises(PydanticValidationError):
            RoleUpdate(permissions=["bad:permission"])

    def test_role_update_extra_fields_forbidden(self):
        """Test that extra fields are forbidden."""
        with pytest.raises(PydanticValidationError):
            RoleUpdate(name="test", extra_field="value")


class TestRoleResponse:
    """Tests for RoleResponse schema."""

    def test_valid_role_response(self):
        """Test creating a valid role response."""
        response = RoleResponse(
            id="role-123",
            org_id="org-123",
            name="custom_role",
            description="Custom role description",
            is_system=False,
            permissions=["documents:read"],
            created_at=datetime.utcnow(),
            updated_at=None,
            created_by_id="user-123",
        )

        assert response.id == "role-123"
        assert response.org_id == "org-123"
        assert response.name == "custom_role"
        assert response.is_system is False

    def test_role_response_from_attributes(self):
        """Test role response with from_attributes config."""
        # Simulating ORM object behavior
        class MockRole:
            id = "role-123"
            org_id = "org-123"
            name = "test"
            description = None
            is_system = True
            permissions = ["*"]
            created_at = datetime.utcnow()
            updated_at = None
            created_by_id = None

        response = RoleResponse.model_validate(MockRole())

        assert response.id == "role-123"
        assert response.is_system is True


class TestRoleListResponse:
    """Tests for RoleListResponse schema."""

    def test_valid_role_list_response(self):
        """Test creating a valid role list response."""
        response = RoleListResponse(
            id="role-123",
            name="admin",
            description="Admin role",
            is_system=True,
            permissions_count=10,
            members_count=5,
        )

        assert response.id == "role-123"
        assert response.permissions_count == 10
        assert response.members_count == 5


class TestRoleDetailResponse:
    """Tests for RoleDetailResponse schema."""

    def test_valid_role_detail_response(self):
        """Test creating a valid role detail response."""
        response = RoleDetailResponse(
            id="role-123",
            org_id="org-123",
            name="admin",
            description="Admin role",
            is_system=True,
            permissions=["documents:*"],
            created_at=datetime.utcnow(),
            expanded_permissions=["documents:create", "documents:read"],
        )

        assert response.expanded_permissions == ["documents:create", "documents:read"]


class TestRoleAssignmentCreate:
    """Tests for RoleAssignmentCreate schema."""

    def test_valid_assignment_create(self):
        """Test creating a valid assignment create schema."""
        assignment = RoleAssignmentCreate(
            user_id="user-123",
            role_id="role-123",
        )

        assert assignment.user_id == "user-123"
        assert assignment.role_id == "role-123"

    def test_assignment_create_missing_fields(self):
        """Test that missing required fields raise error."""
        with pytest.raises(PydanticValidationError):
            RoleAssignmentCreate(user_id="user-123")

        with pytest.raises(PydanticValidationError):
            RoleAssignmentCreate(role_id="role-123")


class TestRoleAssignmentResponse:
    """Tests for RoleAssignmentResponse schema."""

    def test_valid_assignment_response(self):
        """Test creating a valid assignment response."""
        response = RoleAssignmentResponse(
            id="assign-123",
            user_id="user-123",
            role_id="role-123",
            org_id="org-123",
            assigned_by_id="admin-123",
            assigned_at=datetime.utcnow(),
            is_active=True,
            role_name="admin",
        )

        assert response.id == "assign-123"
        assert response.is_active is True
        assert response.role_name == "admin"

    def test_assignment_response_optional_fields(self):
        """Test assignment response with optional fields."""
        response = RoleAssignmentResponse(
            id="assign-123",
            user_id="user-123",
            role_id="role-123",
            org_id="org-123",
            assigned_at=datetime.utcnow(),
            is_active=True,
        )

        assert response.assigned_by_id is None
        assert response.role_name is None


class TestUserPermissionsResponse:
    """Tests for UserPermissionsResponse schema."""

    def test_valid_user_permissions_response(self):
        """Test creating a valid user permissions response."""
        response = UserPermissionsResponse(
            user_id="user-123",
            org_id="org-123",
            role=RoleResponse(
                id="role-123",
                org_id="org-123",
                name="admin",
                is_system=True,
                permissions=["*"],
                created_at=datetime.utcnow(),
            ),
            permissions=["documents:read", "documents:create"],
            has_any_permission=True,
        )

        assert response.user_id == "user-123"
        assert response.role is not None
        assert response.role.name == "admin"
        assert len(response.permissions) == 2
        assert response.has_any_permission is True

    def test_user_permissions_response_no_role(self):
        """Test user permissions response without role."""
        response = UserPermissionsResponse(
            user_id="user-123",
            org_id="org-123",
            role=None,
            permissions=[],
            has_any_permission=False,
        )

        assert response.role is None
        assert response.permissions == []
        assert response.has_any_permission is False


class TestPermissionCheckResponse:
    """Tests for PermissionCheckResponse schema."""

    def test_valid_permission_check_allowed(self):
        """Test permission check response for allowed action."""
        response = PermissionCheckResponse(
            allowed=True,
            permission="documents:read",
            user_id="user-123",
            org_id="org-123",
            role_name="admin",
        )

        assert response.allowed is True
        assert response.permission == "documents:read"
        assert response.role_name == "admin"

    def test_valid_permission_check_denied(self):
        """Test permission check response for denied action."""
        response = PermissionCheckResponse(
            allowed=False,
            permission="billing:update",
            user_id="user-123",
            org_id="org-123",
            role_name="member",
        )

        assert response.allowed is False
        assert response.permission == "billing:update"
