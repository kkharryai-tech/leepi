"""
Tests for the permissions module repositories.

Tests PermissionRepository, RoleRepository, and RoleAssignmentRepository.
"""

import pytest
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.platform.database.connection import Base
from app.security.permissions.models import Permission, Role, RoleAssignment
from app.security.permissions.repository import (
    PermissionRepository,
    RoleRepository,
    RoleAssignmentRepository,
)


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
def permission_repo(db_session):
    """Create permission repository."""
    return PermissionRepository(db_session)


@pytest.fixture
def role_repo(db_session):
    """Create role repository."""
    return RoleRepository(db_session)


@pytest.fixture
def assignment_repo(db_session):
    """Create role assignment repository."""
    return RoleAssignmentRepository(db_session)


class TestPermissionRepository:
    """Tests for the PermissionRepository."""

    @pytest.mark.asyncio
    async def test_create_permission(self, permission_repo):
        """Test creating a permission."""
        permission = Permission(
            id=str(uuid4()),
            resource="documents",
            action="create",
            description="Create documents",
        )

        result = await permission_repo.create(permission)

        assert result.id == permission.id
        assert result.resource == "documents"
        assert result.action == "create"

    @pytest.mark.asyncio
    async def test_get_permission_by_id(self, permission_repo):
        """Test getting a permission by ID."""
        permission = Permission(
            id=str(uuid4()),
            resource="documents",
            action="read",
        )
        await permission_repo.create(permission)

        result = await permission_repo.get_by_id(permission.id)

        assert result is not None
        assert result.id == permission.id

    @pytest.mark.asyncio
    async def test_get_permission_by_id_not_found(self, permission_repo):
        """Test getting a non-existent permission by ID."""
        result = await permission_repo.get_by_id("non-existent-id")

        assert result is None

    @pytest.mark.asyncio
    async def test_get_permission_by_resource_action(self, permission_repo):
        """Test getting a permission by resource and action."""
        permission = Permission(
            id=str(uuid4()),
            resource="queries",
            action="create",
        )
        await permission_repo.create(permission)

        result = await permission_repo.get_by_resource_action("queries", "create")

        assert result is not None
        assert result.resource == "queries"
        assert result.action == "create"

    @pytest.mark.asyncio
    async def test_get_permission_by_resource_action_not_found(self, permission_repo):
        """Test getting a non-existent permission by resource and action."""
        result = await permission_repo.get_by_resource_action("unknown", "action")

        assert result is None

    @pytest.mark.asyncio
    async def test_list_all_permissions(self, permission_repo):
        """Test listing all permissions."""
        permissions = [
            Permission(id=str(uuid4()), resource="documents", action="create"),
            Permission(id=str(uuid4()), resource="documents", action="read"),
            Permission(id=str(uuid4()), resource="queries", action="create"),
        ]
        for perm in permissions:
            await permission_repo.create(perm)

        result = await permission_repo.list_all()

        assert len(result) == 3

    @pytest.mark.asyncio
    async def test_bulk_create_permissions(self, permission_repo):
        """Test bulk creating permissions."""
        permissions = [
            Permission(id=str(uuid4()), resource="analytics", action="read"),
            Permission(id=str(uuid4()), resource="analytics", action="export"),
        ]

        result = await permission_repo.bulk_create(permissions)

        assert len(result) == 2
        assert result[0].resource == "analytics"


class TestRoleRepository:
    """Tests for the RoleRepository."""

    @pytest.mark.asyncio
    async def test_create_role(self, role_repo):
        """Test creating a role."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="custom_role",
            description="A custom role",
            permissions=["documents:read"],
        )

        result = await role_repo.create(role)

        assert result.id == role.id
        assert result.name == "custom_role"
        assert result.org_id == "org-123"

    @pytest.mark.asyncio
    async def test_get_role_by_id(self, role_repo):
        """Test getting a role by ID."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="test_role",
        )
        await role_repo.create(role)

        result = await role_repo.get_by_id(role.id)

        assert result is not None
        assert result.id == role.id

    @pytest.mark.asyncio
    async def test_get_role_by_id_not_found(self, role_repo):
        """Test getting a non-existent role by ID."""
        result = await role_repo.get_by_id("non-existent-id")

        assert result is None

    @pytest.mark.asyncio
    async def test_get_role_by_name(self, role_repo):
        """Test getting a role by name within an organization."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="editor",
        )
        await role_repo.create(role)

        result = await role_repo.get_by_name("org-123", "editor")

        assert result is not None
        assert result.name == "editor"

    @pytest.mark.asyncio
    async def test_get_role_by_name_different_org(self, role_repo):
        """Test getting a role by name from different org returns None."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="editor",
        )
        await role_repo.create(role)

        result = await role_repo.get_by_name("org-456", "editor")

        assert result is None

    @pytest.mark.asyncio
    async def test_list_roles_by_org(self, role_repo):
        """Test listing all roles for an organization."""
        roles = [
            Role(id=str(uuid4()), org_id="org-123", name="admin", is_system=True),
            Role(id=str(uuid4()), org_id="org-123", name="custom1"),
            Role(id=str(uuid4()), org_id="org-456", name="admin"),  # Different org
        ]
        for role in roles:
            await role_repo.create(role)

        result = await role_repo.list_by_org("org-123")

        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_list_roles_by_org_exclude_system(self, role_repo):
        """Test listing roles excluding system roles."""
        roles = [
            Role(id=str(uuid4()), org_id="org-123", name="owner", is_system=True),
            Role(id=str(uuid4()), org_id="org-123", name="custom1", is_system=False),
        ]
        for role in roles:
            await role_repo.create(role)

        result = await role_repo.list_by_org("org-123", include_system=False)

        assert len(result) == 1
        assert result[0].name == "custom1"

    @pytest.mark.asyncio
    async def test_update_role(self, role_repo):
        """Test updating a role."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="old_name",
            description="Old description",
        )
        await role_repo.create(role)

        role.name = "new_name"
        role.description = "New description"
        result = await role_repo.update(role)

        assert result.name == "new_name"
        assert result.description == "New description"

    @pytest.mark.asyncio
    async def test_delete_role(self, role_repo):
        """Test deleting a role."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="to_delete",
        )
        await role_repo.create(role)

        await role_repo.delete(role)

        result = await role_repo.get_by_id(role.id)
        assert result is None

    @pytest.mark.asyncio
    async def test_get_system_role(self, role_repo):
        """Test getting a system role by name."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="owner",
            is_system=True,
        )
        await role_repo.create(role)

        result = await role_repo.get_system_role("org-123", "owner")

        assert result is not None
        assert result.is_system is True

    @pytest.mark.asyncio
    async def test_get_system_role_non_system(self, role_repo):
        """Test get_system_role doesn't return non-system roles."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="owner",
            is_system=False,  # Not a system role
        )
        await role_repo.create(role)

        result = await role_repo.get_system_role("org-123", "owner")

        assert result is None

    @pytest.mark.asyncio
    async def test_exists_by_name(self, role_repo):
        """Test checking if role exists by name."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="existing_role",
        )
        await role_repo.create(role)

        assert await role_repo.exists_by_name("org-123", "existing_role") is True
        assert await role_repo.exists_by_name("org-123", "non_existing") is False
        assert await role_repo.exists_by_name("org-456", "existing_role") is False


class TestRoleAssignmentRepository:
    """Tests for the RoleAssignmentRepository."""

    @pytest.fixture
    def setup_role(self, role_repo):
        """Create a role for testing assignments."""
        async def _create_role(org_id="org-123"):
            role = Role(
                id=str(uuid4()),
                org_id=org_id,
                name="test_role",
            )
            return await role_repo.create(role)
        return _create_role

    @pytest.mark.asyncio
    async def test_create_assignment(self, assignment_repo, setup_role, role_repo):
        """Test creating a role assignment."""
        role = await setup_role()
        assignment = RoleAssignment(
            id=str(uuid4()),
            user_id="user-123",
            role_id=role.id,
            org_id="org-123",
            assigned_by_id="admin-123",
        )

        result = await assignment_repo.create(assignment)

        assert result.id == assignment.id
        assert result.user_id == "user-123"
        assert result.role_id == role.id

    @pytest.mark.asyncio
    async def test_get_assignment_by_id(self, assignment_repo, setup_role, role_repo):
        """Test getting an assignment by ID."""
        role = await setup_role()
        assignment = RoleAssignment(
            id=str(uuid4()),
            user_id="user-123",
            role_id=role.id,
            org_id="org-123",
        )
        await assignment_repo.create(assignment)

        result = await assignment_repo.get_by_id(assignment.id)

        assert result is not None
        assert result.id == assignment.id

    @pytest.mark.asyncio
    async def test_get_user_assignment(self, assignment_repo, setup_role, role_repo):
        """Test getting a user's assignment in an organization."""
        role = await setup_role()
        assignment = RoleAssignment(
            id=str(uuid4()),
            user_id="user-123",
            role_id=role.id,
            org_id="org-123",
            is_active=True,
        )
        await assignment_repo.create(assignment)

        result = await assignment_repo.get_user_assignment("user-123", "org-123")

        assert result is not None
        assert result.user_id == "user-123"
        assert result.org_id == "org-123"

    @pytest.mark.asyncio
    async def test_get_user_assignment_inactive(self, assignment_repo, setup_role, role_repo):
        """Test that inactive assignments are not returned."""
        role = await setup_role()
        assignment = RoleAssignment(
            id=str(uuid4()),
            user_id="user-123",
            role_id=role.id,
            org_id="org-123",
            is_active=False,
        )
        await assignment_repo.create(assignment)

        result = await assignment_repo.get_user_assignment("user-123", "org-123")

        assert result is None

    @pytest.mark.asyncio
    async def test_list_by_role(self, assignment_repo, setup_role, role_repo):
        """Test listing assignments by role."""
        role = await setup_role()
        assignments = [
            RoleAssignment(id=str(uuid4()), user_id=f"user-{i}", role_id=role.id, org_id="org-123")
            for i in range(3)
        ]
        for a in assignments:
            await assignment_repo.create(a)

        result = await assignment_repo.list_by_role(role.id)

        assert len(result) == 3

    @pytest.mark.asyncio
    async def test_list_by_role_excludes_inactive(self, assignment_repo, setup_role, role_repo):
        """Test listing by role excludes inactive assignments."""
        role = await setup_role()
        active = RoleAssignment(
            id=str(uuid4()),
            user_id="user-1",
            role_id=role.id,
            org_id="org-123",
            is_active=True,
        )
        inactive = RoleAssignment(
            id=str(uuid4()),
            user_id="user-2",
            role_id=role.id,
            org_id="org-123",
            is_active=False,
        )
        await assignment_repo.create(active)
        await assignment_repo.create(inactive)

        result = await assignment_repo.list_by_role(role.id)

        assert len(result) == 1
        assert result[0].user_id == "user-1"

    @pytest.mark.asyncio
    async def test_list_by_org_paginated(self, assignment_repo, setup_role, role_repo):
        """Test listing assignments by org with pagination."""
        role = await setup_role()
        assignments = [
            RoleAssignment(id=str(uuid4()), user_id=f"user-{i}", role_id=role.id, org_id="org-123")
            for i in range(10)
        ]
        for a in assignments:
            await assignment_repo.create(a)

        result, total = await assignment_repo.list_by_org("org-123", page=1, per_page=5)

        assert len(result) == 5
        assert total == 10

    @pytest.mark.asyncio
    async def test_update_assignment(self, assignment_repo, setup_role, role_repo):
        """Test updating an assignment."""
        role = await setup_role()
        assignment = RoleAssignment(
            id=str(uuid4()),
            user_id="user-123",
            role_id=role.id,
            org_id="org-123",
            is_active=True,
        )
        await assignment_repo.create(assignment)

        assignment.is_active = False
        result = await assignment_repo.update(assignment)

        assert result.is_active is False

    @pytest.mark.asyncio
    async def test_delete_assignment(self, assignment_repo, setup_role, role_repo):
        """Test deleting an assignment."""
        role = await setup_role()
        assignment = RoleAssignment(
            id=str(uuid4()),
            user_id="user-123",
            role_id=role.id,
            org_id="org-123",
        )
        await assignment_repo.create(assignment)

        await assignment_repo.delete(assignment)

        result = await assignment_repo.get_by_id(assignment.id)
        assert result is None

    @pytest.mark.asyncio
    async def test_deactivate_assignment(self, assignment_repo, setup_role, role_repo):
        """Test deactivating an assignment."""
        role = await setup_role()
        assignment = RoleAssignment(
            id=str(uuid4()),
            user_id="user-123",
            role_id=role.id,
            org_id="org-123",
            is_active=True,
        )
        await assignment_repo.create(assignment)

        result = await assignment_repo.deactivate(assignment)

        assert result.is_active is False

    @pytest.mark.asyncio
    async def test_count_by_role(self, assignment_repo, setup_role, role_repo):
        """Test counting assignments by role."""
        role = await setup_role()
        assignments = [
            RoleAssignment(id=str(uuid4()), user_id=f"user-{i}", role_id=role.id, org_id="org-123", is_active=True)
            for i in range(5)
        ]
        inactive = RoleAssignment(
            id=str(uuid4()),
            user_id="user-inactive",
            role_id=role.id,
            org_id="org-123",
            is_active=False,
        )
        for a in assignments:
            await assignment_repo.create(a)
        await assignment_repo.create(inactive)

        count = await assignment_repo.count_by_role(role.id)

        assert count == 5  # Only active

    @pytest.mark.asyncio
    async def test_list_user_orgs(self, assignment_repo, role_repo):
        """Test listing organizations a user belongs to."""
        # Create roles in different orgs
        role1 = Role(id=str(uuid4()), org_id="org-1", name="member")
        role2 = Role(id=str(uuid4()), org_id="org-2", name="admin")
        await role_repo.create(role1)
        await role_repo.create(role2)

        assignments = [
            RoleAssignment(id=str(uuid4()), user_id="user-123", role_id=role1.id, org_id="org-1"),
            RoleAssignment(id=str(uuid4()), user_id="user-123", role_id=role2.id, org_id="org-2"),
        ]
        for a in assignments:
            await assignment_repo.create(a)

        result = await assignment_repo.list_user_orgs("user-123")

        assert len(result) == 2
        org_ids = {a.org_id for a in result}
        assert "org-1" in org_ids
        assert "org-2" in org_ids
