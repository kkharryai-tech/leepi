"""
Repository layer for the permissions module.

Provides async data access operations for Permission, Role, and RoleAssignment models.

History:
    - Feb 2026: Migrated from sync .query() pattern to async select() pattern.
                Fixed type annotations (Session → AsyncSession).
                Added comprehensive logging for debugging.
"""

from typing import Optional, List, Tuple

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.logging import get_logger
from app.security.permissions.models import Permission, Role, RoleAssignment


# =============================================================================
# Module Logger
# =============================================================================

logger = get_logger(__name__)


# =============================================================================
# Repository Protocol Interfaces
# =============================================================================

class IPermissionRepository:
    """Protocol for permission repository operations."""

    async def get_by_id(self, permission_id: str) -> Optional[Permission]:
        """Get permission by ID."""
        ...

    async def get_by_resource_action(
        self, resource: str, action: str
    ) -> Optional[Permission]:
        """Get permission by resource and action."""
        ...

    async def list_all(self) -> List[Permission]:
        """List all permissions."""
        ...

    async def create(self, permission: Permission) -> Permission:
        """Create a new permission."""
        ...


class IRoleRepository:
    """Protocol for role repository operations."""

    async def get_by_id(self, role_id: str) -> Optional[Role]:
        """Get role by ID."""
        ...

    async def get_by_name(self, org_id: str, name: str) -> Optional[Role]:
        """Get role by name within an organization."""
        ...

    async def list_by_org(
        self,
        org_id: str,
        include_system: bool = True,
    ) -> List[Role]:
        """List all roles for an organization."""
        ...

    async def create(self, role: Role) -> Role:
        """Create a new role."""
        ...

    async def update(self, role: Role) -> Role:
        """Update an existing role."""
        ...

    async def delete(self, role: Role) -> None:
        """Delete a role."""
        ...

    async def get_system_role(self, org_id: str, name: str) -> Optional[Role]:
        """Get a system role by name."""
        ...


class IRoleAssignmentRepository:
    """Protocol for role assignment repository operations."""

    async def get_by_id(self, assignment_id: str) -> Optional[RoleAssignment]:
        """Get assignment by ID."""
        ...

    async def get_user_assignment(
        self, user_id: str, org_id: str
    ) -> Optional[RoleAssignment]:
        """Get a user's role assignment in an organization."""
        ...

    async def list_by_role(self, role_id: str) -> List[RoleAssignment]:
        """List all assignments for a role."""
        ...

    async def list_by_org(
        self,
        org_id: str,
        page: int = 1,
        per_page: int = 50,
    ) -> Tuple[List[RoleAssignment], int]:
        """List all assignments for an organization with pagination."""
        ...

    async def create(self, assignment: RoleAssignment) -> RoleAssignment:
        """Create a new assignment."""
        ...

    async def update(self, assignment: RoleAssignment) -> RoleAssignment:
        """Update an existing assignment."""
        ...

    async def delete(self, assignment: RoleAssignment) -> None:
        """Delete an assignment."""
        ...

    async def count_by_role(self, role_id: str) -> int:
        """Count assignments for a role."""
        ...


# =============================================================================
# Permission Repository Implementation
# =============================================================================

class PermissionRepository:
    """
    Repository for Permission model operations.
    
    Uses async/await pattern with SQLAlchemy 2.0 select() syntax.
    """

    def __init__(self, db: AsyncSession):
        """Initialize with async database session."""
        self.db = db
        self._logger = get_logger(__name__)

    async def get_by_id(self, permission_id: str) -> Optional[Permission]:
        """Get permission by ID."""
        self._logger.debug("Fetching permission", permission_id=permission_id)
        
        stmt = select(Permission).where(Permission.id == permission_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_resource_action(
        self, resource: str, action: str
    ) -> Optional[Permission]:
        """Get permission by resource and action."""
        self._logger.debug(
            "Fetching permission by resource/action",
            resource=resource,
            action=action,
        )
        
        stmt = (
            select(Permission)
            .where(Permission.resource == resource)
            .where(Permission.action == action)
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def list_all(self) -> List[Permission]:
        """List all permissions ordered by resource and action."""
        self._logger.debug("Listing all permissions")
        
        stmt = (
            select(Permission)
            .order_by(Permission.resource, Permission.action)
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def create(self, permission: Permission) -> Permission:
        """Create a new permission."""
        self._logger.debug(
            "Creating permission",
            resource=permission.resource,
            action=permission.action,
        )
        
        self.db.add(permission)
        await self.db.commit()
        await self.db.refresh(permission)
        
        self._logger.info("Created permission", permission_id=permission.id)
        return permission

    async def bulk_create(self, permissions: List[Permission]) -> List[Permission]:
        """Create multiple permissions."""
        self._logger.debug("Bulk creating permissions", count=len(permissions))
        
        self.db.add_all(permissions)
        await self.db.commit()
        for perm in permissions:
            await self.db.refresh(perm)
        
        self._logger.info("Bulk created permissions", count=len(permissions))
        return permissions


# =============================================================================
# Role Repository Implementation
# =============================================================================

class RoleRepository:
    """
    Repository for Role model operations.
    
    Uses async/await pattern with SQLAlchemy 2.0 select() syntax.
    """

    def __init__(self, db: AsyncSession):
        """Initialize with async database session."""
        self.db = db
        self._logger = get_logger(__name__)

    async def get_by_id(self, role_id: str) -> Optional[Role]:
        """Get role by ID."""
        self._logger.debug("Fetching role", role_id=role_id)
        
        stmt = select(Role).where(Role.id == role_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_name(self, org_id: str, name: str) -> Optional[Role]:
        """Get role by name within an organization."""
        self._logger.debug("Fetching role by name", org_id=org_id, name=name)
        
        stmt = (
            select(Role)
            .where(Role.org_id == org_id)
            .where(Role.name == name)
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_org(
        self,
        org_id: str,
        include_system: bool = True,
    ) -> List[Role]:
        """List all roles for an organization."""
        self._logger.debug(
            "Listing roles for org",
            org_id=org_id,
            include_system=include_system,
        )
        
        stmt = select(Role).where(Role.org_id == org_id)

        if not include_system:
            stmt = stmt.where(Role.is_system == False)  # noqa: E712

        stmt = stmt.order_by(Role.is_system.desc(), Role.name)
        
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def create(self, role: Role) -> Role:
        """Create a new role."""
        self._logger.debug("Creating role", name=role.name, org_id=role.org_id)
        
        self.db.add(role)
        await self.db.commit()
        await self.db.refresh(role)
        
        self._logger.info("Created role", role_id=role.id, name=role.name)
        return role

    async def update(self, role: Role) -> Role:
        """Update an existing role."""
        self._logger.debug("Updating role", role_id=role.id)
        
        await self.db.commit()
        await self.db.refresh(role)
        
        self._logger.info("Updated role", role_id=role.id)
        return role

    async def delete(self, role: Role) -> None:
        """Delete a role."""
        self._logger.debug("Deleting role", role_id=role.id)
        
        await self.db.delete(role)
        await self.db.commit()
        
        self._logger.info("Deleted role", role_id=role.id)

    async def get_system_role(self, org_id: str, name: str) -> Optional[Role]:
        """Get a system role by name."""
        self._logger.debug(
            "Fetching system role",
            org_id=org_id,
            name=name,
        )
        
        stmt = (
            select(Role)
            .where(Role.org_id == org_id)
            .where(Role.name == name)
            .where(Role.is_system == True)  # noqa: E712
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def exists_by_name(self, org_id: str, name: str) -> bool:
        """Check if a role exists by name in an organization."""
        self._logger.debug(
            "Checking role existence",
            org_id=org_id,
            name=name,
        )
        
        stmt = (
            select(func.count())
            .select_from(Role)
            .where(Role.org_id == org_id)
            .where(Role.name == name)
        )
        result = await self.db.execute(stmt)
        count = result.scalar() or 0
        return count > 0


# =============================================================================
# Role Assignment Repository Implementation
# =============================================================================

class RoleAssignmentRepository:
    """
    Repository for RoleAssignment model operations.
    
    Uses async/await pattern with SQLAlchemy 2.0 select() syntax.
    """

    def __init__(self, db: AsyncSession):
        """Initialize with async database session."""
        self.db = db
        self._logger = get_logger(__name__)

    async def get_by_id(self, assignment_id: str) -> Optional[RoleAssignment]:
        """Get assignment by ID."""
        self._logger.debug("Fetching assignment", assignment_id=assignment_id)
        
        stmt = select(RoleAssignment).where(RoleAssignment.id == assignment_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_user_assignment(
        self, user_id: str, org_id: str
    ) -> Optional[RoleAssignment]:
        """Get a user's active role assignment in an organization."""
        self._logger.debug(
            "Fetching user assignment",
            user_id=user_id,
            org_id=org_id,
        )
        
        stmt = (
            select(RoleAssignment)
            .where(RoleAssignment.user_id == user_id)
            .where(RoleAssignment.org_id == org_id)
            .where(RoleAssignment.is_active == True)  # noqa: E712
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_role(self, role_id: str) -> List[RoleAssignment]:
        """List all active assignments for a role."""
        self._logger.debug("Listing assignments for role", role_id=role_id)
        
        stmt = (
            select(RoleAssignment)
            .where(RoleAssignment.role_id == role_id)
            .where(RoleAssignment.is_active == True)  # noqa: E712
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def list_by_org(
        self,
        org_id: str,
        page: int = 1,
        per_page: int = 50,
    ) -> Tuple[List[RoleAssignment], int]:
        """List all active assignments for an organization with pagination."""
        self._logger.debug(
            "Listing assignments for org",
            org_id=org_id,
            page=page,
            per_page=per_page,
        )
        
        # Base query for filtering
        base_stmt = (
            select(RoleAssignment)
            .where(RoleAssignment.org_id == org_id)
            .where(RoleAssignment.is_active == True)  # noqa: E712
        )

        # Count query
        count_stmt = (
            select(func.count())
            .select_from(RoleAssignment)
            .where(RoleAssignment.org_id == org_id)
            .where(RoleAssignment.is_active == True)  # noqa: E712
        )
        count_result = await self.db.execute(count_stmt)
        total = count_result.scalar() or 0

        # Paginated results
        offset = (page - 1) * per_page
        stmt = (
            base_stmt
            .order_by(RoleAssignment.assigned_at.desc())
            .offset(offset)
            .limit(per_page)
        )
        result = await self.db.execute(stmt)
        assignments = list(result.scalars().all())

        return assignments, total

    async def create(self, assignment: RoleAssignment) -> RoleAssignment:
        """Create a new role assignment."""
        self._logger.debug(
            "Creating assignment",
            user_id=assignment.user_id,
            role_id=assignment.role_id,
        )
        
        self.db.add(assignment)
        await self.db.commit()
        await self.db.refresh(assignment)
        
        self._logger.info(
            "Created assignment",
            assignment_id=assignment.id,
            user_id=assignment.user_id,
        )
        return assignment

    async def update(self, assignment: RoleAssignment) -> RoleAssignment:
        """Update an existing assignment."""
        self._logger.debug("Updating assignment", assignment_id=assignment.id)
        
        await self.db.commit()
        await self.db.refresh(assignment)
        
        self._logger.info("Updated assignment", assignment_id=assignment.id)
        return assignment

    async def delete(self, assignment: RoleAssignment) -> None:
        """Delete an assignment (hard delete)."""
        self._logger.debug("Deleting assignment", assignment_id=assignment.id)
        
        await self.db.delete(assignment)
        await self.db.commit()
        
        self._logger.info("Deleted assignment", assignment_id=assignment.id)

    async def deactivate(self, assignment: RoleAssignment) -> RoleAssignment:
        """Deactivate an assignment (soft delete)."""
        self._logger.debug("Deactivating assignment", assignment_id=assignment.id)
        
        assignment.is_active = False
        await self.db.commit()
        await self.db.refresh(assignment)
        
        self._logger.info("Deactivated assignment", assignment_id=assignment.id)
        return assignment

    async def count_by_role(self, role_id: str) -> int:
        """Count active assignments for a role."""
        self._logger.debug("Counting assignments for role", role_id=role_id)
        
        stmt = (
            select(func.count())
            .select_from(RoleAssignment)
            .where(RoleAssignment.role_id == role_id)
            .where(RoleAssignment.is_active == True)  # noqa: E712
        )
        result = await self.db.execute(stmt)
        return result.scalar() or 0

    async def list_user_orgs(self, user_id: str) -> List[RoleAssignment]:
        """List all active organizations a user belongs to."""
        self._logger.debug("Listing user orgs", user_id=user_id)
        
        stmt = (
            select(RoleAssignment)
            .where(RoleAssignment.user_id == user_id)
            .where(RoleAssignment.is_active == True)  # noqa: E712
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())
