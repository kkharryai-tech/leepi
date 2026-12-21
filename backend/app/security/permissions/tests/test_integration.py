"""
Integration tests for the permissions module.

End-to-end tests covering the full permission workflow.
"""

import pytest
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.platform.database.connection import Base
from app.security.permissions.models import Role, RoleAssignment
from app.security.permissions.repository import (
    RoleRepository,
    RoleAssignmentRepository,
)
from app.security.permissions.service import PermissionService
from app.security.permissions.schemas import RoleCreate, RoleUpdate


@pytest.fixture(scope="function")
def db_session():
    """Create a test database session."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    yield session
    session.close()


@pytest.fixture
def permission_service(db_session):
    """Create permission service with real repositories."""
    return PermissionService(
        role_repo=RoleRepository(db_session),
        assignment_repo=RoleAssignmentRepository(db_session),
    )


class TestRoleLifecycle:
    """Integration tests for role lifecycle."""

    @pytest.mark.asyncio
    async def test_create_and_list_roles(self, permission_service):
        """Test creating and listing roles."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        # Initialize default roles
        roles = await permission_service.initialize_org_roles(org_id, user_id)
        assert len(roles) == 4

        # Create custom role
        role_data = RoleCreate(
            name="custom_editor",
            description="Custom editor role",
            permissions=["documents:read", "documents:update"],
        )
        custom_role = await permission_service.create_custom_role(
            org_id, role_data, user_id
        )
        assert custom_role.name == "custom_editor"

        # List all roles
        all_roles = await permission_service.list_roles(org_id)
        assert len(all_roles) == 5

        # List only custom roles
        custom_roles = await permission_service.list_roles(org_id, include_system=False)
        assert len(custom_roles) == 1

    @pytest.mark.asyncio
    async def test_update_and_delete_role(self, permission_service):
        """Test updating and deleting a custom role."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        # Create role
        role_data = RoleCreate(
            name="temp_role",
            permissions=["documents:read"],
        )
        role = await permission_service.create_custom_role(org_id, role_data, user_id)

        # Update role
        update_data = RoleUpdate(
            name="updated_role",
            description="Updated description",
            permissions=["documents:read", "documents:create"],
        )
        updated_role = await permission_service.update_role(
            role.id, org_id, update_data, user_id
        )
        assert updated_role.name == "updated_role"
        assert len(updated_role.permissions) == 2

        # Delete role
        await permission_service.delete_role(role.id, org_id, user_id)

        # Verify deleted
        roles = await permission_service.list_roles(org_id, include_system=False)
        assert len(roles) == 0


class TestPermissionChecking:
    """Integration tests for permission checking."""

    @pytest.mark.asyncio
    async def test_owner_has_all_permissions(self, permission_service, db_session):
        """Test that owner role grants all permissions."""
        org_id = str(uuid4())
        user_id = str(uuid4())
        owner_user_id = str(uuid4())

        # Initialize roles
        roles = await permission_service.initialize_org_roles(org_id, user_id)
        owner_role = next(r for r in roles if r.name == "owner")

        # Assign owner role
        await permission_service.assign_role(
            owner_user_id, owner_role.id, org_id, user_id
        )

        # Check various permissions
        assert await permission_service.check_permission(
            owner_user_id, org_id, "documents", "delete"
        ) is True
        assert await permission_service.check_permission(
            owner_user_id, org_id, "billing", "update"
        ) is True
        assert await permission_service.check_permission(
            owner_user_id, org_id, "settings", "update"
        ) is True

    @pytest.mark.asyncio
    async def test_member_has_limited_permissions(self, permission_service, db_session):
        """Test that member role has limited permissions."""
        org_id = str(uuid4())
        user_id = str(uuid4())
        member_user_id = str(uuid4())

        # Initialize roles
        roles = await permission_service.initialize_org_roles(org_id, user_id)
        member_role = next(r for r in roles if r.name == "member")

        # Assign member role
        await permission_service.assign_role(
            member_user_id, member_role.id, org_id, user_id
        )

        # Check permissions
        assert await permission_service.check_permission(
            member_user_id, org_id, "documents", "read"
        ) is True
        assert await permission_service.check_permission(
            member_user_id, org_id, "documents", "create"
        ) is True
        # Members shouldn't have billing permissions
        assert await permission_service.check_permission(
            member_user_id, org_id, "billing", "update"
        ) is False

    @pytest.mark.asyncio
    async def test_custom_role_permissions(self, permission_service, db_session):
        """Test custom role with specific permissions."""
        org_id = str(uuid4())
        user_id = str(uuid4())
        custom_user_id = str(uuid4())

        # Create custom role
        role_data = RoleCreate(
            name="document_manager",
            permissions=["documents:*"],  # All document permissions
        )
        custom_role = await permission_service.create_custom_role(
            org_id, role_data, user_id
        )

        # Assign custom role
        await permission_service.assign_role(
            custom_user_id, custom_role.id, org_id, user_id
        )

        # Check permissions
        assert await permission_service.check_permission(
            custom_user_id, org_id, "documents", "create"
        ) is True
        assert await permission_service.check_permission(
            custom_user_id, org_id, "documents", "delete"
        ) is True
        # Should not have query permissions
        assert await permission_service.check_permission(
            custom_user_id, org_id, "queries", "create"
        ) is False


class TestRoleAssignment:
    """Integration tests for role assignment."""

    @pytest.mark.asyncio
    async def test_assign_and_reassign_role(self, permission_service, db_session):
        """Test assigning and reassigning roles."""
        org_id = str(uuid4())
        admin_id = str(uuid4())
        target_user_id = str(uuid4())

        # Initialize roles
        roles = await permission_service.initialize_org_roles(org_id, admin_id)
        member_role = next(r for r in roles if r.name == "member")
        admin_role = next(r for r in roles if r.name == "admin")

        # Assign member role
        assignment = await permission_service.assign_role(
            target_user_id, member_role.id, org_id, admin_id
        )
        assert assignment.role_id == member_role.id

        # Check role
        user_role = await permission_service.get_user_role(target_user_id, org_id)
        assert user_role.name == "member"

        # Reassign to admin
        new_assignment = await permission_service.assign_role(
            target_user_id, admin_role.id, org_id, admin_id
        )
        assert new_assignment.role_id == admin_role.id

        # Check new role
        user_role = await permission_service.get_user_role(target_user_id, org_id)
        assert user_role.name == "admin"

    @pytest.mark.asyncio
    async def test_unassign_role(self, permission_service, db_session):
        """Test unassigning a role."""
        org_id = str(uuid4())
        admin_id = str(uuid4())
        target_user_id = str(uuid4())

        # Initialize roles and assign
        roles = await permission_service.initialize_org_roles(org_id, admin_id)
        member_role = next(r for r in roles if r.name == "member")

        await permission_service.assign_role(
            target_user_id, member_role.id, org_id, admin_id
        )

        # Verify membership
        assert await permission_service.is_org_member(target_user_id, org_id) is True

        # Unassign
        await permission_service.unassign_role(target_user_id, org_id, admin_id)

        # Verify no longer member
        assert await permission_service.is_org_member(target_user_id, org_id) is False


class TestUserPermissions:
    """Integration tests for user permission retrieval."""

    @pytest.mark.asyncio
    async def test_get_user_permissions(self, permission_service, db_session):
        """Test getting a user's permissions."""
        org_id = str(uuid4())
        admin_id = str(uuid4())
        target_user_id = str(uuid4())

        # Initialize roles and assign
        roles = await permission_service.initialize_org_roles(org_id, admin_id)
        admin_role = next(r for r in roles if r.name == "admin")

        await permission_service.assign_role(
            target_user_id, admin_role.id, org_id, admin_id
        )

        # Get permissions
        permissions = await permission_service.get_user_permissions(
            target_user_id, org_id
        )

        # Admin should have many permissions
        assert len(permissions) > 10
        assert "documents:create" in permissions
        assert "documents:read" in permissions
        assert "settings:read" in permissions

    @pytest.mark.asyncio
    async def test_non_member_has_no_permissions(self, permission_service, db_session):
        """Test that non-members have no permissions."""
        org_id = str(uuid4())
        admin_id = str(uuid4())
        non_member_id = str(uuid4())

        # Initialize roles (but don't assign to non_member)
        await permission_service.initialize_org_roles(org_id, admin_id)

        # Get permissions for non-member
        permissions = await permission_service.get_user_permissions(
            non_member_id, org_id
        )

        assert permissions == []


class TestHasRole:
    """Integration tests for role checking."""

    @pytest.mark.asyncio
    async def test_has_role_check(self, permission_service, db_session):
        """Test checking if user has specific role."""
        org_id = str(uuid4())
        admin_id = str(uuid4())
        target_user_id = str(uuid4())

        # Initialize roles and assign
        roles = await permission_service.initialize_org_roles(org_id, admin_id)
        admin_role = next(r for r in roles if r.name == "admin")

        await permission_service.assign_role(
            target_user_id, admin_role.id, org_id, admin_id
        )

        # Check roles
        assert await permission_service.has_role(
            target_user_id, org_id, ["admin"]
        ) is True
        assert await permission_service.has_role(
            target_user_id, org_id, ["owner"]
        ) is False
        assert await permission_service.has_role(
            target_user_id, org_id, ["admin", "owner"]
        ) is True


class TestMultiOrgScenario:
    """Integration tests for multi-organization scenarios."""

    @pytest.mark.asyncio
    async def test_user_different_roles_in_orgs(self, permission_service, db_session):
        """Test user having different roles in different organizations."""
        org1_id = str(uuid4())
        org2_id = str(uuid4())
        admin_id = str(uuid4())
        user_id = str(uuid4())

        # Initialize roles for both orgs
        org1_roles = await permission_service.initialize_org_roles(org1_id, admin_id)
        org2_roles = await permission_service.initialize_org_roles(org2_id, admin_id)

        # Get roles
        org1_owner = next(r for r in org1_roles if r.name == "owner")
        org2_viewer = next(r for r in org2_roles if r.name == "viewer")

        # Assign different roles in different orgs
        await permission_service.assign_role(user_id, org1_owner.id, org1_id, admin_id)
        await permission_service.assign_role(user_id, org2_viewer.id, org2_id, admin_id)

        # Check permissions in org1 (owner - all permissions)
        assert await permission_service.check_permission(
            user_id, org1_id, "billing", "update"
        ) is True

        # Check permissions in org2 (viewer - read only)
        assert await permission_service.check_permission(
            user_id, org2_id, "documents", "read"
        ) is True
        assert await permission_service.check_permission(
            user_id, org2_id, "documents", "delete"
        ) is False

    @pytest.mark.asyncio
    async def test_roles_are_org_isolated(self, permission_service, db_session):
        """Test that roles are isolated per organization."""
        org1_id = str(uuid4())
        org2_id = str(uuid4())
        admin_id = str(uuid4())

        # Initialize roles for org1
        await permission_service.initialize_org_roles(org1_id, admin_id)

        # Create custom role in org1
        role_data = RoleCreate(name="custom_role", permissions=["documents:read"])
        custom_role = await permission_service.create_custom_role(
            org1_id, role_data, admin_id
        )

        # Custom role should not be visible in org2
        org2_roles = await permission_service.list_roles(org2_id)
        role_names = [r.name for r in org2_roles]
        assert "custom_role" not in role_names
