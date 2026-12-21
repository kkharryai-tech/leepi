"""
SQLAlchemy models for the permissions module.

Provides Role-Based Access Control (RBAC) models.
"""

from datetime import datetime
from typing import Optional, Dict, Any, List
from uuid import uuid4

from sqlalchemy import (
    String,
    DateTime,
    Boolean,
    Text,
    Index,
    JSON,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship, Mapped, mapped_column
from sqlalchemy.sql import func

from app.platform.database.connection import Base


class Permission(Base):
    """
    Permission model representing a resource-action pair.

    Permissions are global (not org-specific) and define what actions
    can be performed on which resources.

    Attributes:
        id: Unique identifier (UUID)
        resource: Resource name (e.g., "documents", "queries")
        action: Action name (e.g., "create", "read", "update", "delete")
        description: Human-readable description
        created_at: When the permission was created
    """

    __tablename__ = "permissions"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    resource: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )
    action: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )
    description: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    __table_args__ = (
        UniqueConstraint("resource", "action", name="uq_permission_resource_action"),
    )

    @property
    def permission_string(self) -> str:
        """Get the permission as a string (resource:action)."""
        return f"{self.resource}:{self.action}"

    def to_dict(self) -> Dict[str, Any]:
        """Convert permission to dictionary."""
        return {
            "id": self.id,
            "resource": self.resource,
            "action": self.action,
            "description": self.description,
            "permission_string": self.permission_string,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self) -> str:
        return f"<Permission(id={self.id}, permission={self.permission_string})>"


class Role(Base):
    """
    Role model for organization-specific roles.

    Roles group permissions together and can be assigned to users.
    System roles (owner, admin, member, viewer) cannot be modified.

    Attributes:
        id: Unique identifier (UUID)
        org_id: Organization this role belongs to
        name: Role name (unique within org)
        description: Human-readable description
        is_system: True for built-in roles
        permissions: JSON array of permission strings
        created_at: When the role was created
        updated_at: When the role was last updated
        created_by_id: User who created the role
    """

    __tablename__ = "roles"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    org_id: Mapped[str] = mapped_column(
        String(36),
        # ForeignKey("organizations.id", ondelete="CASCADE"),  # FK at DB level
        nullable=False,
    )
    name: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )
    description: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )
    is_system: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )
    permissions: Mapped[List[Any]] = mapped_column(
        JSON,
        nullable=False,
        default=list,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=True,
    )
    created_by_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        # ForeignKey("users.id", ondelete="SET NULL"),  # FK at DB level
        nullable=True,
    )

    # Relationships
    assignments: Mapped[List["RoleAssignment"]] = relationship(
        "RoleAssignment",
        back_populates="role",
        cascade="all, delete-orphan",
        primaryjoin="Role.id == foreign(RoleAssignment.role_id)",
    )

    __table_args__ = (
        UniqueConstraint("org_id", "name", name="uq_role_org_name"),
        Index("ix_roles_org_created", "org_id", "created_at"),
    )

    def has_permission(self, permission: str) -> bool:
        """
        Check if this role has a specific permission.

        Handles wildcards (* for all, resource:* for all actions on resource).

        Args:
            permission: Permission string (e.g., "documents:read")

        Returns:
            True if role has the permission
        """
        if not self.permissions:
            return False

        # Check for global wildcard
        if "*" in self.permissions:
            return True

        # Check for exact match
        if permission in self.permissions:
            return True

        # Check for resource wildcard
        if ":" in permission:
            resource, _ = permission.split(":", 1)
            if f"{resource}:*" in self.permissions:
                return True

        return False

    def get_expanded_permissions(self) -> List[str]:
        """
        Get all permissions expanded from wildcards.

        Returns:
            List of concrete permission strings
        """
        from app.security.permissions.constants import expand_permission_pattern

        if not self.permissions:
            return []

        expanded: set[str] = set()
        for pattern in self.permissions:
            expanded.update(expand_permission_pattern(pattern))

        return sorted(list(expanded))

    def to_dict(self) -> Dict[str, Any]:
        """Convert role to dictionary."""
        return {
            "id": self.id,
            "org_id": self.org_id,
            "name": self.name,
            "description": self.description,
            "is_system": self.is_system,
            "permissions": self.permissions or [],
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "created_by_id": self.created_by_id,
        }

    def __repr__(self) -> str:
        return f"<Role(id={self.id}, org_id={self.org_id}, name={self.name})>"


class RoleAssignment(Base):
    """
    Role assignment model linking users to roles within an organization.

    Each user can have one role per organization.

    Attributes:
        id: Unique identifier (UUID)
        user_id: User receiving the role
        role_id: Role being assigned
        org_id: Organization context
        assigned_by_id: User who made the assignment
        assigned_at: When the assignment was made
        is_active: Whether the assignment is currently active
    """

    __tablename__ = "role_assignments"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    user_id: Mapped[str] = mapped_column(
        String(36),
        # ForeignKey("users.id", ondelete="CASCADE"),  # FK at DB level
        nullable=False,
    )
    role_id: Mapped[str] = mapped_column(
        String(36),
        # ForeignKey("roles.id", ondelete="CASCADE"),  # FK at DB level
        nullable=False,
    )
    org_id: Mapped[str] = mapped_column(
        String(36),
        # ForeignKey("organizations.id", ondelete="CASCADE"),  # FK at DB level
        nullable=False,
    )
    assigned_by_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        # ForeignKey("users.id", ondelete="SET NULL"),  # FK at DB level
        nullable=True,
    )
    assigned_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        nullable=False,
    )

    # Relationships
    role: Mapped["Role"] = relationship(
        "Role",
        back_populates="assignments",
        primaryjoin="foreign(RoleAssignment.role_id) == Role.id",
    )

    __table_args__ = (
        # Each user can only have one active role per org
        UniqueConstraint(
            "user_id", "org_id",
            name="uq_role_assignment_user_org",
        ),
        Index("ix_role_assignments_org_role", "org_id", "role_id"),
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert assignment to dictionary."""
        return {
            "id": self.id,
            "user_id": self.user_id,
            "role_id": self.role_id,
            "org_id": self.org_id,
            "assigned_by_id": self.assigned_by_id,
            "assigned_at": self.assigned_at.isoformat() if self.assigned_at else None,
            "is_active": self.is_active,
        }

    def __repr__(self) -> str:
        return (
            f"<RoleAssignment(id={self.id}, user_id={self.user_id}, "
            f"role_id={self.role_id}, org_id={self.org_id})>"
        )
