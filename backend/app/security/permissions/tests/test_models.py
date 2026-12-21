"""
Tests for the permissions module models.

Tests Permission, Role, and RoleAssignment SQLAlchemy models.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.platform.database.connection import Base
from app.security.permissions.models import Permission, Role, RoleAssignment


@pytest.fixture(scope="function")
def db_session():
    """Create a test database session."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    yield session
    session.close()


class TestPermissionModel:
    """Tests for the Permission model."""

    def test_permission_creation(self, db_session):
        """Test creating a permission with required fields."""
        permission = Permission(
            id=str(uuid4()),
            resource="documents",
            action="create",
            description="Create documents",
        )

        db_session.add(permission)
        db_session.commit()

        assert permission.id is not None
        assert permission.resource == "documents"
        assert permission.action == "create"
        assert permission.description == "Create documents"
        assert permission.created_at is not None

    def test_permission_string_property(self, db_session):
        """Test permission_string property returns correct format."""
        permission = Permission(
            id=str(uuid4()),
            resource="documents",
            action="read",
        )

        db_session.add(permission)
        db_session.commit()

        assert permission.permission_string == "documents:read"

    def test_permission_to_dict(self, db_session):
        """Test to_dict method returns correct dictionary."""
        permission = Permission(
            id=str(uuid4()),
            resource="queries",
            action="create",
            description="Create queries",
        )

        db_session.add(permission)
        db_session.commit()

        result = permission.to_dict()

        assert result["id"] == permission.id
        assert result["resource"] == "queries"
        assert result["action"] == "create"
        assert result["description"] == "Create queries"
        assert result["permission_string"] == "queries:create"
        assert "created_at" in result

    def test_permission_repr(self, db_session):
        """Test __repr__ method returns expected string."""
        permission = Permission(
            id="test-id",
            resource="analytics",
            action="export",
        )

        assert "test-id" in repr(permission)
        assert "analytics:export" in repr(permission)

    def test_permission_without_description(self, db_session):
        """Test permission can be created without description."""
        permission = Permission(
            id=str(uuid4()),
            resource="settings",
            action="read",
        )

        db_session.add(permission)
        db_session.commit()

        assert permission.description is None


class TestRoleModel:
    """Tests for the Role model."""

    def test_role_creation(self, db_session):
        """Test creating a role with required fields."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="custom_role",
            description="A custom role",
            is_system=False,
            permissions=["documents:read", "queries:create"],
        )

        db_session.add(role)
        db_session.commit()

        assert role.id is not None
        assert role.org_id == "org-123"
        assert role.name == "custom_role"
        assert role.description == "A custom role"
        assert role.is_system is False
        assert role.permissions == ["documents:read", "queries:create"]
        assert role.created_at is not None

    def test_role_default_values(self, db_session):
        """Test role default values."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="test_role",
        )

        db_session.add(role)
        db_session.commit()

        assert role.is_system is False
        assert role.permissions == [] or role.permissions is None
        assert role.description is None

    def test_role_has_permission_exact_match(self, db_session):
        """Test has_permission with exact permission match."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="test_role",
            permissions=["documents:read", "documents:create"],
        )

        db_session.add(role)
        db_session.commit()

        assert role.has_permission("documents:read") is True
        assert role.has_permission("documents:create") is True
        assert role.has_permission("documents:delete") is False

    def test_role_has_permission_global_wildcard(self, db_session):
        """Test has_permission with global wildcard (*)."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="owner",
            permissions=["*"],
        )

        db_session.add(role)
        db_session.commit()

        assert role.has_permission("documents:read") is True
        assert role.has_permission("documents:delete") is True
        assert role.has_permission("settings:update") is True
        assert role.has_permission("any:permission") is True

    def test_role_has_permission_resource_wildcard(self, db_session):
        """Test has_permission with resource wildcard (resource:*)."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="admin",
            permissions=["documents:*", "queries:read"],
        )

        db_session.add(role)
        db_session.commit()

        assert role.has_permission("documents:read") is True
        assert role.has_permission("documents:create") is True
        assert role.has_permission("documents:delete") is True
        assert role.has_permission("queries:read") is True
        assert role.has_permission("queries:create") is False
        assert role.has_permission("settings:read") is False

    def test_role_has_permission_empty_permissions(self, db_session):
        """Test has_permission with empty permissions list."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="empty_role",
            permissions=[],
        )

        db_session.add(role)
        db_session.commit()

        assert role.has_permission("documents:read") is False

    def test_role_has_permission_none_permissions(self, db_session):
        """Test has_permission with None permissions."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="null_role",
            permissions=None,
        )

        db_session.add(role)
        db_session.commit()

        assert role.has_permission("documents:read") is False

    def test_role_get_expanded_permissions(self, db_session):
        """Test get_expanded_permissions expands wildcards."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="admin",
            permissions=["documents:*", "queries:read"],
        )

        db_session.add(role)
        db_session.commit()

        expanded = role.get_expanded_permissions()

        assert "documents:create" in expanded
        assert "documents:read" in expanded
        assert "documents:update" in expanded
        assert "documents:delete" in expanded
        assert "documents:share" in expanded
        assert "queries:read" in expanded
        assert "queries:create" not in expanded

    def test_role_get_expanded_permissions_global_wildcard(self, db_session):
        """Test get_expanded_permissions with global wildcard."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="owner",
            permissions=["*"],
        )

        db_session.add(role)
        db_session.commit()

        expanded = role.get_expanded_permissions()

        # Should contain all permissions
        assert len(expanded) > 10
        assert "documents:create" in expanded
        assert "settings:update" in expanded
        assert "billing:read" in expanded

    def test_role_to_dict(self, db_session):
        """Test to_dict method returns correct dictionary."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="test_role",
            description="Test description",
            is_system=False,
            permissions=["documents:read"],
            created_by_id="user-123",
        )

        db_session.add(role)
        db_session.commit()

        result = role.to_dict()

        assert result["id"] == role.id
        assert result["org_id"] == "org-123"
        assert result["name"] == "test_role"
        assert result["description"] == "Test description"
        assert result["is_system"] is False
        assert result["permissions"] == ["documents:read"]
        assert result["created_by_id"] == "user-123"
        assert "created_at" in result

    def test_role_repr(self, db_session):
        """Test __repr__ method returns expected string."""
        role = Role(
            id="role-id",
            org_id="org-id",
            name="admin",
        )

        result = repr(role)

        assert "role-id" in result
        assert "org-id" in result
        assert "admin" in result

    def test_system_role_flag(self, db_session):
        """Test system role flag is preserved."""
        role = Role(
            id=str(uuid4()),
            org_id="org-123",
            name="owner",
            is_system=True,
            permissions=["*"],
        )

        db_session.add(role)
        db_session.commit()

        assert role.is_system is True


class TestRoleAssignmentModel:
    """Tests for the RoleAssignment model."""

    def test_role_assignment_creation(self, db_session):
        """Test creating a role assignment with required fields."""
        assignment = RoleAssignment(
            id=str(uuid4()),
            user_id="user-123",
            role_id="role-123",
            org_id="org-123",
            assigned_by_id="admin-123",
        )

        db_session.add(assignment)
        db_session.commit()

        assert assignment.id is not None
        assert assignment.user_id == "user-123"
        assert assignment.role_id == "role-123"
        assert assignment.org_id == "org-123"
        assert assignment.assigned_by_id == "admin-123"
        assert assignment.assigned_at is not None
        assert assignment.is_active is True

    def test_role_assignment_default_active(self, db_session):
        """Test assignment is active by default."""
        assignment = RoleAssignment(
            id=str(uuid4()),
            user_id="user-123",
            role_id="role-123",
            org_id="org-123",
        )

        db_session.add(assignment)
        db_session.commit()

        assert assignment.is_active is True

    def test_role_assignment_deactivate(self, db_session):
        """Test deactivating an assignment."""
        assignment = RoleAssignment(
            id=str(uuid4()),
            user_id="user-123",
            role_id="role-123",
            org_id="org-123",
            is_active=True,
        )

        db_session.add(assignment)
        db_session.commit()

        assignment.is_active = False
        db_session.commit()

        assert assignment.is_active is False

    def test_role_assignment_to_dict(self, db_session):
        """Test to_dict method returns correct dictionary."""
        assignment = RoleAssignment(
            id=str(uuid4()),
            user_id="user-123",
            role_id="role-123",
            org_id="org-123",
            assigned_by_id="admin-123",
            is_active=True,
        )

        db_session.add(assignment)
        db_session.commit()

        result = assignment.to_dict()

        assert result["id"] == assignment.id
        assert result["user_id"] == "user-123"
        assert result["role_id"] == "role-123"
        assert result["org_id"] == "org-123"
        assert result["assigned_by_id"] == "admin-123"
        assert result["is_active"] is True
        assert "assigned_at" in result

    def test_role_assignment_repr(self, db_session):
        """Test __repr__ method returns expected string."""
        assignment = RoleAssignment(
            id="assign-id",
            user_id="user-id",
            role_id="role-id",
            org_id="org-id",
        )

        result = repr(assignment)

        assert "assign-id" in result
        assert "user-id" in result
        assert "role-id" in result
        assert "org-id" in result

    def test_role_assignment_without_assigned_by(self, db_session):
        """Test assignment can be created without assigned_by_id."""
        assignment = RoleAssignment(
            id=str(uuid4()),
            user_id="user-123",
            role_id="role-123",
            org_id="org-123",
        )

        db_session.add(assignment)
        db_session.commit()

        assert assignment.assigned_by_id is None
