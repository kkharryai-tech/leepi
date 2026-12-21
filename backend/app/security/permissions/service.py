"""
Service layer for the permissions module.

Provides business logic for RBAC operations.
"""

from typing import Protocol, Optional, List, Any
from uuid import uuid4

from app.platform.exceptions import (
    NotFoundError,
    ValidationError,
    ConflictError,
    AuthorizationError,
)
from app.platform.events.bus import publish_event
from app.security.permissions.models import Role, RoleAssignment
from app.security.permissions.schemas import RoleCreate, RoleUpdate
from app.security.permissions.repository import (
    IRoleRepository,
    IRoleAssignmentRepository,
    RoleRepository,
    RoleAssignmentRepository,
)
from app.security.permissions.events import (
    RoleCreated,
    RoleUpdated,
    RoleDeleted,
    RoleAssigned,
    RoleUnassigned,
    PermissionDenied,
)
from app.security.permissions.constants import (
    PERMISSIONS,
    DEFAULT_ROLES,
    SYSTEM_ROLE_NAMES,
    expand_permission_pattern,
    get_role_permissions,
    is_system_role,
)


class IPermissionService(Protocol):
    """Protocol defining the permission service interface."""

    async def check_permission(
        self, user_id: str, org_id: str, resource: str, action: str
    ) -> bool:
        """Check if a user has a specific permission in an organization."""
        ...

    async def get_user_permissions(
        self, user_id: str, org_id: str
    ) -> List[str]:
        """Get all permissions a user has in an organization."""
        ...

    async def get_user_role(
        self, user_id: str, org_id: str
    ) -> Optional[Role]:
        """Get the user's role in an organization."""
        ...

    async def create_custom_role(
        self,
        org_id: str,
        role_data: RoleCreate,
        created_by: str,
    ) -> Role:
        """Create a custom role for an organization."""
        ...

    async def update_role(
        self,
        role_id: str,
        org_id: str,
        role_data: RoleUpdate,
        updated_by: str,
    ) -> Role:
        """Update a role."""
        ...

    async def delete_role(
        self,
        role_id: str,
        org_id: str,
        deleted_by: str,
    ) -> None:
        """Delete a custom role."""
        ...

    async def assign_role(
        self,
        user_id: str,
        role_id: str,
        org_id: str,
        assigned_by: str,
    ) -> RoleAssignment:
        """Assign a role to a user in an organization."""
        ...

    async def has_role(
        self, user_id: str, org_id: str, role_names: List[str]
    ) -> bool:
        """Check if user has one of the specified roles."""
        ...

    async def is_org_member(
        self, user_id: str, org_id: str
    ) -> bool:
        """Check if user is a member of the organization."""
        ...


class PermissionService:
    """Service for permission management operations."""

    def __init__(
        self,
        role_repo: IRoleRepository,
        assignment_repo: IRoleAssignmentRepository,
        event_bus: Optional[Any] = None,
    ):
        self.role_repo = role_repo
        self.assignment_repo = assignment_repo
        self.event_bus = event_bus

    def _publish_event(self, event: Any) -> None:
        """Publish an event to the event bus."""
        if self.event_bus:
            self.event_bus.publish(event)
        else:
            publish_event(event)

    # ============== Permission Checking ==============

    async def check_permission(
        self,
        user_id: str,
        org_id: str,
        resource: str,
        action: str,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
        endpoint: Optional[str] = None,
    ) -> bool:
        """
        Check if a user has a specific permission in an organization.

        Args:
            user_id: User to check
            org_id: Organization context
            resource: Resource name (e.g., "documents")
            action: Action name (e.g., "create")
            ip_address: Optional IP for audit
            user_agent: Optional user agent for audit
            endpoint: Optional endpoint for audit

        Returns:
            True if user has the permission, False otherwise
        """
        permission = f"{resource}:{action}"

        # Get user's role assignment
        assignment = await self.assignment_repo.get_user_assignment(user_id, org_id)

        if not assignment or not assignment.is_active:
            # User is not a member of the organization
            self._publish_event(
                PermissionDenied(
                    org_id=org_id,
                    denied_user_id=user_id,
                    resource=resource,
                    action=action,
                    required_permission=permission,
                    ip_address=ip_address,
                    user_agent=user_agent,
                    endpoint=endpoint,
                )
            )
            return False

        # Get the role
        role = await self.role_repo.get_by_id(assignment.role_id)

        if not role:
            return False

        # Check if role has the permission
        if role.has_permission(permission):
            return True

        # Permission denied
        self._publish_event(
            PermissionDenied(
                org_id=org_id,
                denied_user_id=user_id,
                resource=resource,
                action=action,
                required_permission=permission,
                user_role=role.name,
                ip_address=ip_address,
                user_agent=user_agent,
                endpoint=endpoint,
            )
        )
        return False

    async def get_user_permissions(
        self, user_id: str, org_id: str
    ) -> List[str]:
        """
        Get all permissions a user has in an organization.

        Returns expanded permissions (no wildcards).

        Args:
            user_id: User to get permissions for
            org_id: Organization context

        Returns:
            List of permission strings
        """
        assignment = await self.assignment_repo.get_user_assignment(user_id, org_id)

        if not assignment or not assignment.is_active:
            return []

        role = await self.role_repo.get_by_id(assignment.role_id)

        if not role:
            return []

        return role.get_expanded_permissions()

    async def get_user_role(
        self, user_id: str, org_id: str
    ) -> Optional[Role]:
        """
        Get the user's role in an organization.

        Args:
            user_id: User to get role for
            org_id: Organization context

        Returns:
            Role if found, None otherwise
        """
        assignment = await self.assignment_repo.get_user_assignment(user_id, org_id)

        if not assignment or not assignment.is_active:
            return None

        return await self.role_repo.get_by_id(assignment.role_id)

    async def has_role(
        self, user_id: str, org_id: str, role_names: List[str]
    ) -> bool:
        """
        Check if user has one of the specified roles.

        Args:
            user_id: User to check
            org_id: Organization context
            role_names: List of role names to check against

        Returns:
            True if user has one of the roles
        """
        role = await self.get_user_role(user_id, org_id)

        if not role:
            return False

        return role.name.lower() in [name.lower() for name in role_names]

    async def is_org_member(
        self, user_id: str, org_id: str
    ) -> bool:
        """
        Check if user is a member of the organization.

        Args:
            user_id: User to check
            org_id: Organization to check

        Returns:
            True if user is a member
        """
        assignment = await self.assignment_repo.get_user_assignment(user_id, org_id)
        return assignment is not None and assignment.is_active

    # ============== Role Management ==============

    async def list_roles(self, org_id: str, include_system: bool = True) -> List[Role]:
        """
        List all roles for an organization.

        Args:
            org_id: Organization to list roles for
            include_system: Include system roles

        Returns:
            List of roles
        """
        return await self.role_repo.list_by_org(org_id, include_system)

    async def get_role(self, role_id: str, org_id: str) -> Role:
        """
        Get a role by ID.

        Args:
            role_id: Role ID
            org_id: Organization context

        Returns:
            Role

        Raises:
            NotFoundError: If role not found
        """
        role = await self.role_repo.get_by_id(role_id)

        if not role or role.org_id != org_id:
            raise NotFoundError("Role", role_id)

        return role

    async def create_custom_role(
        self,
        org_id: str,
        role_data: RoleCreate,
        created_by: str,
    ) -> Role:
        """
        Create a custom role for an organization.

        Args:
            org_id: Organization to create role in
            role_data: Role creation data
            created_by: User creating the role

        Returns:
            Created role

        Raises:
            ConflictError: If role name already exists
            ValidationError: If trying to create a system role
        """
        # Check if name is a system role
        if is_system_role(role_data.name):
            raise ValidationError(
                f"Cannot create role with system role name: {role_data.name}",
                field="name",
            )

        # Check for duplicate name
        existing = await self.role_repo.get_by_name(org_id, role_data.name)
        if existing:
            raise ConflictError(
                f"Role with name '{role_data.name}' already exists",
                resource="Role",
                conflict_field="name",
            )

        # Create the role
        role = Role(
            id=str(uuid4()),
            org_id=org_id,
            name=role_data.name,
            description=role_data.description,
            is_system=False,
            permissions=role_data.permissions,
            created_by_id=created_by,
        )

        role = await self.role_repo.create(role)

        # Emit event
        self._publish_event(
            RoleCreated(
                org_id=org_id,
                user_id=created_by,
                role_id=role.id,
                name=role.name,
                permissions=role.permissions,
                created_by=created_by,
            )
        )

        return role

    async def update_role(
        self,
        role_id: str,
        org_id: str,
        role_data: RoleUpdate,
        updated_by: str,
    ) -> Role:
        """
        Update a role.

        Args:
            role_id: Role to update
            org_id: Organization context
            role_data: Update data
            updated_by: User performing the update

        Returns:
            Updated role

        Raises:
            NotFoundError: If role not found
            AuthorizationError: If trying to modify a system role
            ConflictError: If new name already exists
        """
        role = await self.role_repo.get_by_id(role_id)

        if not role or role.org_id != org_id:
            raise NotFoundError("Role", role_id)

        # Cannot modify system roles
        if role.is_system:
            raise AuthorizationError(
                message="Cannot modify system roles",
                resource="Role",
            )

        # Track changes
        updated_fields = []
        old_values = {}
        new_values = {}

        # Update name
        if role_data.name is not None and role_data.name != role.name:
            # Check for duplicate
            existing = await self.role_repo.get_by_name(org_id, role_data.name)
            if existing and existing.id != role_id:
                raise ConflictError(
                    f"Role with name '{role_data.name}' already exists",
                    resource="Role",
                    conflict_field="name",
                )

            old_values["name"] = role.name
            role.name = role_data.name
            new_values["name"] = role.name
            updated_fields.append("name")

        # Update description
        if role_data.description is not None and role_data.description != role.description:
            old_values["description"] = role.description
            role.description = role_data.description
            new_values["description"] = role.description
            updated_fields.append("description")

        # Update permissions
        if role_data.permissions is not None and role_data.permissions != role.permissions:
            old_values["permissions"] = role.permissions
            role.permissions = role_data.permissions
            new_values["permissions"] = role.permissions
            updated_fields.append("permissions")

        if updated_fields:
            role = await self.role_repo.update(role)

            # Emit event
            self._publish_event(
                RoleUpdated(
                    org_id=org_id,
                    user_id=updated_by,
                    role_id=role.id,
                    name=role.name,
                    updated_fields=updated_fields,
                    old_values=old_values,
                    new_values=new_values,
                    updated_by=updated_by,
                )
            )

        return role

    async def delete_role(
        self,
        role_id: str,
        org_id: str,
        deleted_by: str,
    ) -> None:
        """
        Delete a custom role.

        Args:
            role_id: Role to delete
            org_id: Organization context
            deleted_by: User performing the deletion

        Raises:
            NotFoundError: If role not found
            AuthorizationError: If trying to delete a system role
            ValidationError: If role is still assigned to users
        """
        role = await self.role_repo.get_by_id(role_id)

        if not role or role.org_id != org_id:
            raise NotFoundError("Role", role_id)

        # Cannot delete system roles
        if role.is_system:
            raise AuthorizationError(
                message="Cannot delete system roles",
                resource="Role",
            )

        # Check if role is in use
        assignment_count = await self.assignment_repo.count_by_role(role_id)
        if assignment_count > 0:
            raise ValidationError(
                f"Cannot delete role with {assignment_count} active assignments. "
                "Reassign users first.",
                field="role_id",
            )

        # Get affected users before deletion (for event)
        assignments = await self.assignment_repo.list_by_role(role_id)
        affected_user_ids = [a.user_id for a in assignments]

        # Delete the role
        await self.role_repo.delete(role)

        # Emit event
        self._publish_event(
            RoleDeleted(
                org_id=org_id,
                user_id=deleted_by,
                role_id=role_id,
                name=role.name,
                affected_users=affected_user_ids,
                deleted_by=deleted_by,
            )
        )

    # ============== Role Assignment ==============

    async def assign_role(
        self,
        user_id: str,
        role_id: str,
        org_id: str,
        assigned_by: str,
    ) -> RoleAssignment:
        """
        Assign a role to a user in an organization.

        If user already has a role, it will be replaced.

        Args:
            user_id: User to assign role to
            role_id: Role to assign
            org_id: Organization context
            assigned_by: User performing the assignment

        Returns:
            Role assignment

        Raises:
            NotFoundError: If role not found
        """
        # Validate role exists and belongs to org
        role = await self.role_repo.get_by_id(role_id)

        if not role or role.org_id != org_id:
            raise NotFoundError("Role", role_id)

        # Check for existing assignment
        existing = await self.assignment_repo.get_user_assignment(user_id, org_id)
        previous_role_id = None
        previous_role_name = None

        if existing:
            # Get previous role info for event
            previous_role = await self.role_repo.get_by_id(existing.role_id)
            if previous_role:
                previous_role_id = previous_role.id
                previous_role_name = previous_role.name

            # Update existing assignment
            existing.role_id = role_id
            existing.assigned_by_id = assigned_by
            existing.is_active = True
            assignment = await self.assignment_repo.update(existing)
        else:
            # Create new assignment
            assignment = RoleAssignment(
                id=str(uuid4()),
                user_id=user_id,
                role_id=role_id,
                org_id=org_id,
                assigned_by_id=assigned_by,
                is_active=True,
            )
            assignment = await self.assignment_repo.create(assignment)

        # Emit event
        self._publish_event(
            RoleAssigned(
                org_id=org_id,
                user_id=assigned_by,
                role_id=role.id,
                role_name=role.name,
                assigned_to_user_id=user_id,
                previous_role_id=previous_role_id,
                previous_role_name=previous_role_name,
                assigned_by=assigned_by,
            )
        )

        return assignment

    async def unassign_role(
        self,
        user_id: str,
        org_id: str,
        unassigned_by: str,
        reason: str = "manual",
    ) -> None:
        """
        Remove a user's role assignment in an organization.

        Args:
            user_id: User to remove role from
            org_id: Organization context
            unassigned_by: User performing the unassignment
            reason: Reason for unassignment

        Raises:
            NotFoundError: If no assignment found
        """
        assignment = await self.assignment_repo.get_user_assignment(user_id, org_id)

        if not assignment:
            raise NotFoundError("RoleAssignment", f"{user_id}:{org_id}")

        role = await self.role_repo.get_by_id(assignment.role_id)

        # Deactivate the assignment
        await self.assignment_repo.deactivate(assignment)

        # Emit event
        if role:
            self._publish_event(
                RoleUnassigned(
                    org_id=org_id,
                    user_id=unassigned_by,
                    role_id=role.id,
                    role_name=role.name,
                    unassigned_from_user_id=user_id,
                    unassigned_by=unassigned_by,
                    reason=reason,
                )
            )

    async def get_role_members_count(self, role_id: str) -> int:
        """Get the count of users assigned to a role."""
        return await self.assignment_repo.count_by_role(role_id)

    # ============== Initialization ==============

    async def initialize_org_roles(
        self, org_id: str, created_by: str
    ) -> List[Role]:
        """
        Initialize default system roles for an organization.

        Creates owner, admin, member, and viewer roles with default permissions.

        Args:
            org_id: Organization to initialize roles for
            created_by: User creating the roles

        Returns:
            List of created roles
        """
        roles = []

        for role_name, permission_patterns in DEFAULT_ROLES.items():
            # Check if already exists
            existing = await self.role_repo.get_by_name(org_id, role_name)
            if existing:
                roles.append(existing)
                continue

            role = Role(
                id=str(uuid4()),
                org_id=org_id,
                name=role_name,
                description=f"System {role_name} role",
                is_system=True,
                permissions=permission_patterns,
                created_by_id=created_by,
            )
            role = await self.role_repo.create(role)
            roles.append(role)

        return roles

    async def get_all_permissions(self) -> dict:
        """
        Get all available permissions grouped by resource.

        Returns:
            Dict mapping resource names to lists of actions
        """
        return PERMISSIONS.copy()
