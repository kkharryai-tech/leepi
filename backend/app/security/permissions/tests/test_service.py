"""
Tests for the permissions module service.

Comprehensive tests for PermissionService business logic.
Target: 60+ tests
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from app.platform.exceptions import (
    NotFoundError,
    ValidationError,
    ConflictError,
    AuthorizationError,
)
from app.security.permissions.models import Role, RoleAssignment
from app.security.permissions.schemas import RoleCreate, RoleUpdate
from app.security.permissions.service import PermissionService
from app.security.permissions.events import (
    RoleCreated,
    RoleUpdated,
    RoleDeleted,
    RoleAssigned,
    PermissionDenied,
)


@pytest.fixture
def mock_role_repo():
    """Create mocked role repository."""
    return AsyncMock()


@pytest.fixture
def mock_assignment_repo():
    """Create mocked assignment repository."""
    return AsyncMock()


@pytest.fixture
def mock_event_bus():
    """Create mocked event bus."""
    return MagicMock()


@pytest.fixture
def permission_service(mock_role_repo, mock_assignment_repo, mock_event_bus):
    """Create PermissionService with mocked dependencies."""
    return PermissionService(
        role_repo=mock_role_repo,
        assignment_repo=mock_assignment_repo,
        event_bus=mock_event_bus,
    )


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
    role.is_system = is_system
    role.permissions = permissions or ["documents:read"]
    role.description = None
    role.created_by_id = None
    role.created_at = None
    role.updated_at = None

    def has_permission(perm):
        if "*" in role.permissions:
            return True
        if perm in role.permissions:
            return True
        if ":" in perm:
            resource, _ = perm.split(":", 1)
            if f"{resource}:*" in role.permissions:
                return True
        return False

    role.has_permission = has_permission
    role.get_expanded_permissions = MagicMock(return_value=permissions or ["documents:read"])
    return role


def create_mock_assignment(
    assignment_id="assign-123",
    user_id="user-123",
    role_id="role-123",
    org_id="org-123",
    is_active=True,
):
    """Create a mock RoleAssignment object."""
    assignment = MagicMock(spec=RoleAssignment)
    assignment.id = assignment_id
    assignment.user_id = user_id
    assignment.role_id = role_id
    assignment.org_id = org_id
    assignment.is_active = is_active
    assignment.assigned_by_id = None
    assignment.assigned_at = None
    return assignment


class TestCheckPermission:
    """Tests for check_permission method."""

    @pytest.mark.asyncio
    async def test_owner_has_all_permissions(
        self, permission_service, mock_role_repo, mock_assignment_repo
    ):
        """Test that owner role has all permissions."""
        assignment = create_mock_assignment()
        role = create_mock_role(name="owner", permissions=["*"])

        mock_assignment_repo.get_user_assignment.return_value = assignment
        mock_role_repo.get_by_id.return_value = role

        result = await permission_service.check_permission(
            "user-123", "org-123", "billing", "update"
        )

        assert result is True

    @pytest.mark.asyncio
    async def test_admin_has_admin_permissions(
        self, permission_service, mock_role_repo, mock_assignment_repo
    ):
        """Test that admin role has admin permissions."""
        assignment = create_mock_assignment()
        role = create_mock_role(name="admin", permissions=["documents:*", "settings:*"])

        mock_assignment_repo.get_user_assignment.return_value = assignment
        mock_role_repo.get_by_id.return_value = role

        result = await permission_service.check_permission(
            "user-123", "org-123", "documents", "delete"
        )

        assert result is True

    @pytest.mark.asyncio
    async def test_member_has_member_permissions(
        self, permission_service, mock_role_repo, mock_assignment_repo
    ):
        """Test that member role has member permissions."""
        assignment = create_mock_assignment()
        role = create_mock_role(
            name="member",
            permissions=["documents:read", "documents:create", "queries:read"],
        )

        mock_assignment_repo.get_user_assignment.return_value = assignment
        mock_role_repo.get_by_id.return_value = role

        result = await permission_service.check_permission(
            "user-123", "org-123", "documents", "read"
        )

        assert result is True

    @pytest.mark.asyncio
    async def test_viewer_has_viewer_permissions(
        self, permission_service, mock_role_repo, mock_assignment_repo
    ):
        """Test that viewer role has viewer permissions."""
        assignment = create_mock_assignment()
        role = create_mock_role(
            name="viewer",
            permissions=["documents:read", "analytics:read"],
        )

        mock_assignment_repo.get_user_assignment.return_value = assignment
        mock_role_repo.get_by_id.return_value = role

        result = await permission_service.check_permission(
            "user-123", "org-123", "documents", "read"
        )

        assert result is True

    @pytest.mark.asyncio
    async def test_permission_denied_for_unauthorized(
        self, permission_service, mock_role_repo, mock_assignment_repo, mock_event_bus
    ):
        """Test permission is denied for unauthorized actions."""
        assignment = create_mock_assignment()
        role = create_mock_role(name="viewer", permissions=["documents:read"])

        mock_assignment_repo.get_user_assignment.return_value = assignment
        mock_role_repo.get_by_id.return_value = role

        result = await permission_service.check_permission(
            "user-123", "org-123", "documents", "delete"
        )

        assert result is False
        mock_event_bus.publish.assert_called()

    @pytest.mark.asyncio
    async def test_wildcard_permission_grants_all(
        self, permission_service, mock_role_repo, mock_assignment_repo
    ):
        """Test that wildcard (*) grants all permissions."""
        assignment = create_mock_assignment()
        role = create_mock_role(permissions=["*"])

        mock_assignment_repo.get_user_assignment.return_value = assignment
        mock_role_repo.get_by_id.return_value = role

        # Test various permissions
        assert await permission_service.check_permission(
            "user-123", "org-123", "billing", "update"
        ) is True
        assert await permission_service.check_permission(
            "user-123", "org-123", "settings", "read"
        ) is True

    @pytest.mark.asyncio
    async def test_resource_wildcard_grants_all_actions(
        self, permission_service, mock_role_repo, mock_assignment_repo
    ):
        """Test that resource wildcard grants all actions for that resource."""
        assignment = create_mock_assignment()
        role = create_mock_role(permissions=["documents:*"])

        mock_assignment_repo.get_user_assignment.return_value = assignment
        mock_role_repo.get_by_id.return_value = role

        assert await permission_service.check_permission(
            "user-123", "org-123", "documents", "create"
        ) is True
        assert await permission_service.check_permission(
            "user-123", "org-123", "documents", "delete"
        ) is True

    @pytest.mark.asyncio
    async def test_non_member_has_no_permissions(
        self, permission_service, mock_role_repo, mock_assignment_repo, mock_event_bus
    ):
        """Test that non-members have no permissions."""
        mock_assignment_repo.get_user_assignment.return_value = None

        result = await permission_service.check_permission(
            "user-123", "org-123", "documents", "read"
        )

        assert result is False
        mock_event_bus.publish.assert_called()

    @pytest.mark.asyncio
    async def test_inactive_assignment_has_no_permissions(
        self, permission_service, mock_role_repo, mock_assignment_repo, mock_event_bus
    ):
        """Test that inactive assignments have no permissions."""
        assignment = create_mock_assignment(is_active=False)
        mock_assignment_repo.get_user_assignment.return_value = assignment

        result = await permission_service.check_permission(
            "user-123", "org-123", "documents", "read"
        )

        assert result is False

    @pytest.mark.asyncio
    async def test_permission_denied_event_emitted(
        self, permission_service, mock_role_repo, mock_assignment_repo, mock_event_bus
    ):
        """Test that PermissionDenied event is emitted on denial."""
        assignment = create_mock_assignment()
        role = create_mock_role(permissions=["documents:read"])

        mock_assignment_repo.get_user_assignment.return_value = assignment
        mock_role_repo.get_by_id.return_value = role

        await permission_service.check_permission(
            "user-123", "org-123", "billing", "update",
            ip_address="127.0.0.1",
            user_agent="Test Agent",
        )

        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, PermissionDenied)


class TestGetUserPermissions:
    """Tests for get_user_permissions method."""

    @pytest.mark.asyncio
    async def test_returns_all_user_permissions(
        self, permission_service, mock_role_repo, mock_assignment_repo
    ):
        """Test that all user permissions are returned."""
        assignment = create_mock_assignment()
        role = create_mock_role(
            permissions=["documents:read", "documents:create", "queries:read"]
        )
        role.get_expanded_permissions.return_value = [
            "documents:read", "documents:create", "queries:read"
        ]

        mock_assignment_repo.get_user_assignment.return_value = assignment
        mock_role_repo.get_by_id.return_value = role

        result = await permission_service.get_user_permissions("user-123", "org-123")

        assert len(result) == 3
        assert "documents:read" in result

    @pytest.mark.asyncio
    async def test_expands_wildcards(
        self, permission_service, mock_role_repo, mock_assignment_repo
    ):
        """Test that wildcard permissions are expanded."""
        assignment = create_mock_assignment()
        role = create_mock_role(permissions=["documents:*"])
        role.get_expanded_permissions.return_value = [
            "documents:create", "documents:read", "documents:update",
            "documents:delete", "documents:share"
        ]

        mock_assignment_repo.get_user_assignment.return_value = assignment
        mock_role_repo.get_by_id.return_value = role

        result = await permission_service.get_user_permissions("user-123", "org-123")

        assert "documents:create" in result
        assert "documents:read" in result
        assert "documents:delete" in result

    @pytest.mark.asyncio
    async def test_empty_for_non_member(
        self, permission_service, mock_assignment_repo
    ):
        """Test that non-members get empty permissions."""
        mock_assignment_repo.get_user_assignment.return_value = None

        result = await permission_service.get_user_permissions("user-123", "org-123")

        assert result == []

    @pytest.mark.asyncio
    async def test_empty_for_role_not_found(
        self, permission_service, mock_role_repo, mock_assignment_repo
    ):
        """Test empty permissions when role is not found."""
        assignment = create_mock_assignment()
        mock_assignment_repo.get_user_assignment.return_value = assignment
        mock_role_repo.get_by_id.return_value = None

        result = await permission_service.get_user_permissions("user-123", "org-123")

        assert result == []


class TestGetUserRole:
    """Tests for get_user_role method."""

    @pytest.mark.asyncio
    async def test_returns_user_role(
        self, permission_service, mock_role_repo, mock_assignment_repo
    ):
        """Test that user role is returned."""
        assignment = create_mock_assignment()
        role = create_mock_role(name="admin")

        mock_assignment_repo.get_user_assignment.return_value = assignment
        mock_role_repo.get_by_id.return_value = role

        result = await permission_service.get_user_role("user-123", "org-123")

        assert result is not None
        assert result.name == "admin"

    @pytest.mark.asyncio
    async def test_returns_none_for_non_member(
        self, permission_service, mock_assignment_repo
    ):
        """Test None returned for non-members."""
        mock_assignment_repo.get_user_assignment.return_value = None

        result = await permission_service.get_user_role("user-123", "org-123")

        assert result is None


class TestCreateCustomRole:
    """Tests for create_custom_role method."""

    @pytest.mark.asyncio
    async def test_create_custom_role_success(
        self, permission_service, mock_role_repo, mock_event_bus
    ):
        """Test successful custom role creation."""
        mock_role_repo.get_by_name.return_value = None
        mock_role_repo.create.return_value = create_mock_role(name="custom_editor")

        role_data = RoleCreate(
            name="custom_editor",
            description="Custom editor role",
            permissions=["documents:read", "documents:update"],
        )

        result = await permission_service.create_custom_role(
            "org-123", role_data, "user-123"
        )

        assert result is not None
        mock_role_repo.create.assert_called_once()
        mock_event_bus.publish.assert_called()

    @pytest.mark.asyncio
    async def test_create_validates_permissions(
        self, permission_service, mock_role_repo
    ):
        """Test that permissions are validated during creation."""
        mock_role_repo.get_by_name.return_value = None

        # RoleCreate schema validates permissions
        with pytest.raises(Exception):  # Pydantic validation error
            RoleCreate(
                name="test_role",
                permissions=["invalid:permission"],
            )

    @pytest.mark.asyncio
    async def test_create_duplicate_name_raises(
        self, permission_service, mock_role_repo
    ):
        """Test that duplicate role names raise ConflictError."""
        mock_role_repo.get_by_name.return_value = create_mock_role(name="existing_role")

        role_data = RoleCreate(name="existing_role")

        with pytest.raises(ConflictError) as exc_info:
            await permission_service.create_custom_role("org-123", role_data, "user-123")

        assert "already exists" in str(exc_info.value.message)

    @pytest.mark.asyncio
    async def test_create_emits_event(
        self, permission_service, mock_role_repo, mock_event_bus
    ):
        """Test that RoleCreated event is emitted."""
        mock_role_repo.get_by_name.return_value = None
        mock_role_repo.create.return_value = create_mock_role(name="new_role")

        role_data = RoleCreate(name="new_role", permissions=["documents:read"])

        await permission_service.create_custom_role("org-123", role_data, "user-123")

        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, RoleCreated)

    @pytest.mark.asyncio
    async def test_cannot_create_system_role(
        self, permission_service, mock_role_repo
    ):
        """Test that system role names cannot be used."""
        # This is validated by the schema
        with pytest.raises(Exception):
            RoleCreate(name="owner")

    @pytest.mark.asyncio
    async def test_create_validates_system_role_name(
        self, permission_service, mock_role_repo
    ):
        """Test validation rejects system role names."""
        mock_role_repo.get_by_name.return_value = None

        role_data = MagicMock()
        role_data.name = "admin"
        role_data.description = None
        role_data.permissions = []

        with pytest.raises(ValidationError):
            await permission_service.create_custom_role("org-123", role_data, "user-123")


class TestUpdateRole:
    """Tests for update_role method."""

    @pytest.mark.asyncio
    async def test_update_custom_role_success(
        self, permission_service, mock_role_repo, mock_event_bus
    ):
        """Test successful custom role update."""
        existing_role = create_mock_role(name="old_name", is_system=False)
        existing_role.description = "Old description"
        existing_role.permissions = ["documents:read"]

        mock_role_repo.get_by_id.return_value = existing_role
        mock_role_repo.get_by_name.return_value = None
        mock_role_repo.update.return_value = existing_role

        role_data = RoleUpdate(
            name="new_name",
            description="New description",
        )

        result = await permission_service.update_role(
            "role-123", "org-123", role_data, "user-123"
        )

        assert result is not None
        mock_role_repo.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_update_system_role_forbidden(
        self, permission_service, mock_role_repo
    ):
        """Test that system roles cannot be updated."""
        system_role = create_mock_role(name="owner", is_system=True)
        mock_role_repo.get_by_id.return_value = system_role

        role_data = RoleUpdate(description="New description")

        with pytest.raises(AuthorizationError) as exc_info:
            await permission_service.update_role(
                "role-123", "org-123", role_data, "user-123"
            )

        assert "system role" in str(exc_info.value.message).lower()

    @pytest.mark.asyncio
    async def test_update_validates_permissions(
        self, permission_service, mock_role_repo
    ):
        """Test that updated permissions are validated."""
        # Schema validation
        with pytest.raises(Exception):
            RoleUpdate(permissions=["invalid:perm"])

    @pytest.mark.asyncio
    async def test_update_emits_event(
        self, permission_service, mock_role_repo, mock_event_bus
    ):
        """Test that RoleUpdated event is emitted."""
        existing_role = create_mock_role(is_system=False)
        existing_role.description = "Old"

        mock_role_repo.get_by_id.return_value = existing_role
        mock_role_repo.update.return_value = existing_role

        role_data = RoleUpdate(description="New")

        await permission_service.update_role(
            "role-123", "org-123", role_data, "user-123"
        )

        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, RoleUpdated)

    @pytest.mark.asyncio
    async def test_update_not_found_raises(
        self, permission_service, mock_role_repo
    ):
        """Test that updating non-existent role raises NotFoundError."""
        mock_role_repo.get_by_id.return_value = None

        role_data = RoleUpdate(name="new_name")

        with pytest.raises(NotFoundError):
            await permission_service.update_role(
                "non-existent", "org-123", role_data, "user-123"
            )

    @pytest.mark.asyncio
    async def test_update_wrong_org_raises(
        self, permission_service, mock_role_repo
    ):
        """Test that updating role from different org raises NotFoundError."""
        role = create_mock_role(org_id="different-org")
        mock_role_repo.get_by_id.return_value = role

        role_data = RoleUpdate(name="new_name")

        with pytest.raises(NotFoundError):
            await permission_service.update_role(
                "role-123", "org-123", role_data, "user-123"
            )


class TestDeleteRole:
    """Tests for delete_role method."""

    @pytest.mark.asyncio
    async def test_delete_custom_role_success(
        self, permission_service, mock_role_repo, mock_assignment_repo, mock_event_bus
    ):
        """Test successful custom role deletion."""
        role = create_mock_role(name="custom", is_system=False)

        mock_role_repo.get_by_id.return_value = role
        mock_assignment_repo.count_by_role.return_value = 0
        mock_assignment_repo.list_by_role.return_value = []

        await permission_service.delete_role("role-123", "org-123", "user-123")

        mock_role_repo.delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_system_role_forbidden(
        self, permission_service, mock_role_repo
    ):
        """Test that system roles cannot be deleted."""
        system_role = create_mock_role(name="admin", is_system=True)
        mock_role_repo.get_by_id.return_value = system_role

        with pytest.raises(AuthorizationError) as exc_info:
            await permission_service.delete_role("role-123", "org-123", "user-123")

        assert "system role" in str(exc_info.value.message).lower()

    @pytest.mark.asyncio
    async def test_delete_role_in_use_forbidden(
        self, permission_service, mock_role_repo, mock_assignment_repo
    ):
        """Test that roles with active assignments cannot be deleted."""
        role = create_mock_role(is_system=False)

        mock_role_repo.get_by_id.return_value = role
        mock_assignment_repo.count_by_role.return_value = 5  # Role in use

        with pytest.raises(ValidationError) as exc_info:
            await permission_service.delete_role("role-123", "org-123", "user-123")

        assert "active assignments" in str(exc_info.value.message)

    @pytest.mark.asyncio
    async def test_delete_emits_event(
        self, permission_service, mock_role_repo, mock_assignment_repo, mock_event_bus
    ):
        """Test that RoleDeleted event is emitted."""
        role = create_mock_role(is_system=False)

        mock_role_repo.get_by_id.return_value = role
        mock_assignment_repo.count_by_role.return_value = 0
        mock_assignment_repo.list_by_role.return_value = []

        await permission_service.delete_role("role-123", "org-123", "user-123")

        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, RoleDeleted)

    @pytest.mark.asyncio
    async def test_delete_not_found_raises(
        self, permission_service, mock_role_repo
    ):
        """Test that deleting non-existent role raises NotFoundError."""
        mock_role_repo.get_by_id.return_value = None

        with pytest.raises(NotFoundError):
            await permission_service.delete_role("non-existent", "org-123", "user-123")


class TestAssignRole:
    """Tests for assign_role method."""

    @pytest.mark.asyncio
    async def test_assign_role_success(
        self, permission_service, mock_role_repo, mock_assignment_repo, mock_event_bus
    ):
        """Test successful role assignment."""
        role = create_mock_role(name="member")
        assignment = create_mock_assignment()

        mock_role_repo.get_by_id.return_value = role
        mock_assignment_repo.get_user_assignment.return_value = None
        mock_assignment_repo.create.return_value = assignment

        result = await permission_service.assign_role(
            "user-123", "role-123", "org-123", "admin-123"
        )

        assert result is not None
        mock_assignment_repo.create.assert_called_once()

    @pytest.mark.asyncio
    async def test_assign_emits_event(
        self, permission_service, mock_role_repo, mock_assignment_repo, mock_event_bus
    ):
        """Test that RoleAssigned event is emitted."""
        role = create_mock_role(name="admin")
        assignment = create_mock_assignment()

        mock_role_repo.get_by_id.return_value = role
        mock_assignment_repo.get_user_assignment.return_value = None
        mock_assignment_repo.create.return_value = assignment

        await permission_service.assign_role(
            "user-123", "role-123", "org-123", "admin-123"
        )

        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, RoleAssigned)

    @pytest.mark.asyncio
    async def test_reassign_replaces_existing(
        self, permission_service, mock_role_repo, mock_assignment_repo, mock_event_bus
    ):
        """Test that reassigning updates existing assignment."""
        role = create_mock_role(name="admin")
        old_role = create_mock_role(role_id="old-role", name="member")
        existing_assignment = create_mock_assignment(role_id="old-role")

        mock_role_repo.get_by_id.side_effect = [role, old_role]
        mock_assignment_repo.get_user_assignment.return_value = existing_assignment
        mock_assignment_repo.update.return_value = existing_assignment

        await permission_service.assign_role(
            "user-123", "role-123", "org-123", "admin-123"
        )

        mock_assignment_repo.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_assign_role_not_found_raises(
        self, permission_service, mock_role_repo
    ):
        """Test that assigning non-existent role raises NotFoundError."""
        mock_role_repo.get_by_id.return_value = None

        with pytest.raises(NotFoundError):
            await permission_service.assign_role(
                "user-123", "non-existent", "org-123", "admin-123"
            )

    @pytest.mark.asyncio
    async def test_assign_role_wrong_org_raises(
        self, permission_service, mock_role_repo
    ):
        """Test that assigning role from different org raises NotFoundError."""
        role = create_mock_role(org_id="different-org")
        mock_role_repo.get_by_id.return_value = role

        with pytest.raises(NotFoundError):
            await permission_service.assign_role(
                "user-123", "role-123", "org-123", "admin-123"
            )


class TestHasRole:
    """Tests for has_role method."""

    @pytest.mark.asyncio
    async def test_has_role_true(
        self, permission_service, mock_role_repo, mock_assignment_repo
    ):
        """Test has_role returns True when user has the role."""
        assignment = create_mock_assignment()
        role = create_mock_role(name="admin")

        mock_assignment_repo.get_user_assignment.return_value = assignment
        mock_role_repo.get_by_id.return_value = role

        result = await permission_service.has_role(
            "user-123", "org-123", ["admin", "owner"]
        )

        assert result is True

    @pytest.mark.asyncio
    async def test_has_role_false(
        self, permission_service, mock_role_repo, mock_assignment_repo
    ):
        """Test has_role returns False when user doesn't have the role."""
        assignment = create_mock_assignment()
        role = create_mock_role(name="member")

        mock_assignment_repo.get_user_assignment.return_value = assignment
        mock_role_repo.get_by_id.return_value = role

        result = await permission_service.has_role(
            "user-123", "org-123", ["admin", "owner"]
        )

        assert result is False

    @pytest.mark.asyncio
    async def test_has_role_case_insensitive(
        self, permission_service, mock_role_repo, mock_assignment_repo
    ):
        """Test has_role is case-insensitive."""
        assignment = create_mock_assignment()
        role = create_mock_role(name="Admin")  # Capital A

        mock_assignment_repo.get_user_assignment.return_value = assignment
        mock_role_repo.get_by_id.return_value = role

        result = await permission_service.has_role(
            "user-123", "org-123", ["admin"]  # lowercase
        )

        assert result is True

    @pytest.mark.asyncio
    async def test_has_role_non_member(
        self, permission_service, mock_assignment_repo
    ):
        """Test has_role returns False for non-members."""
        mock_assignment_repo.get_user_assignment.return_value = None

        result = await permission_service.has_role(
            "user-123", "org-123", ["admin"]
        )

        assert result is False


class TestIsOrgMember:
    """Tests for is_org_member method."""

    @pytest.mark.asyncio
    async def test_is_member_true(
        self, permission_service, mock_assignment_repo
    ):
        """Test is_org_member returns True for members."""
        assignment = create_mock_assignment(is_active=True)
        mock_assignment_repo.get_user_assignment.return_value = assignment

        result = await permission_service.is_org_member("user-123", "org-123")

        assert result is True

    @pytest.mark.asyncio
    async def test_is_member_false_no_assignment(
        self, permission_service, mock_assignment_repo
    ):
        """Test is_org_member returns False when no assignment."""
        mock_assignment_repo.get_user_assignment.return_value = None

        result = await permission_service.is_org_member("user-123", "org-123")

        assert result is False

    @pytest.mark.asyncio
    async def test_is_member_false_inactive(
        self, permission_service, mock_assignment_repo
    ):
        """Test is_org_member returns False for inactive assignments."""
        assignment = create_mock_assignment(is_active=False)
        mock_assignment_repo.get_user_assignment.return_value = assignment

        result = await permission_service.is_org_member("user-123", "org-123")

        assert result is False


class TestInitializeOrgRoles:
    """Tests for initialize_org_roles method."""

    @pytest.mark.asyncio
    async def test_creates_default_roles(
        self, permission_service, mock_role_repo
    ):
        """Test that default roles are created."""
        mock_role_repo.get_by_name.return_value = None
        mock_role_repo.create.side_effect = lambda role: role

        result = await permission_service.initialize_org_roles("org-123", "user-123")

        assert len(result) == 4  # owner, admin, member, viewer
        assert mock_role_repo.create.call_count == 4

    @pytest.mark.asyncio
    async def test_skips_existing_roles(
        self, permission_service, mock_role_repo
    ):
        """Test that existing roles are skipped."""
        existing_owner = create_mock_role(name="owner", is_system=True)
        mock_role_repo.get_by_name.side_effect = [
            existing_owner,  # owner exists
            None,  # admin doesn't exist
            None,  # member doesn't exist
            None,  # viewer doesn't exist
        ]
        mock_role_repo.create.side_effect = lambda role: role

        result = await permission_service.initialize_org_roles("org-123", "user-123")

        assert len(result) == 4
        assert mock_role_repo.create.call_count == 3  # Only 3 created


class TestListRoles:
    """Tests for list_roles method."""

    @pytest.mark.asyncio
    async def test_list_all_roles(
        self, permission_service, mock_role_repo
    ):
        """Test listing all roles."""
        roles = [
            create_mock_role(name="owner", is_system=True),
            create_mock_role(name="admin", is_system=True),
            create_mock_role(name="custom", is_system=False),
        ]
        mock_role_repo.list_by_org.return_value = roles

        result = await permission_service.list_roles("org-123")

        assert len(result) == 3

    @pytest.mark.asyncio
    async def test_list_non_system_roles(
        self, permission_service, mock_role_repo
    ):
        """Test listing only non-system roles."""
        roles = [create_mock_role(name="custom", is_system=False)]
        mock_role_repo.list_by_org.return_value = roles

        result = await permission_service.list_roles("org-123", include_system=False)

        assert len(result) == 1
        mock_role_repo.list_by_org.assert_called_with("org-123", False)


class TestGetAllPermissions:
    """Tests for get_all_permissions method."""

    @pytest.mark.asyncio
    async def test_returns_permission_matrix(self, permission_service):
        """Test that permission matrix is returned."""
        result = await permission_service.get_all_permissions()

        assert "documents" in result
        assert "queries" in result
        assert "create" in result["documents"]
        assert "read" in result["documents"]
