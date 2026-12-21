"""
Permissions module for RBAC (Role-Based Access Control).

Provides role and permission management for multi-tenant access control.

Key components:
- Permission: Resource-action pairs (e.g., "documents:create")
- Role: Collection of permissions (e.g., "admin", "member")
- RoleAssignment: Maps users to roles within an organization

Usage:
    from app.security.permissions import (
        IPermissionService,
        PermissionService,
        require_permission,
        require_role,
    )

    # In a FastAPI endpoint
    @router.get("/documents")
    @require_permission("documents", "read")
    async def list_documents(...):
        ...
"""

from app.security.permissions.models import Permission, Role, RoleAssignment
from app.security.permissions.schemas import (
    PermissionResponse,
    RoleCreate,
    RoleUpdate,
    RoleResponse,
    RoleListResponse,
    RoleAssignmentCreate,
    RoleAssignmentResponse,
    UserPermissionsResponse,
)
from app.security.permissions.service import IPermissionService, PermissionService
from app.security.permissions.repository import (
    IPermissionRepository,
    PermissionRepository,
    IRoleRepository,
    RoleRepository,
    IRoleAssignmentRepository,
    RoleAssignmentRepository,
)
from app.security.permissions.decorators import (
    require_permission,
    require_role,
    require_org_membership,
)
from app.security.permissions.router import router
from app.security.permissions.events import (
    RoleCreated,
    RoleUpdated,
    RoleDeleted,
    RoleAssigned,
    PermissionDenied,
)
from app.security.permissions.constants import PERMISSIONS, DEFAULT_ROLES

__all__ = [
    # Models
    "Permission",
    "Role",
    "RoleAssignment",
    # Schemas
    "PermissionResponse",
    "RoleCreate",
    "RoleUpdate",
    "RoleResponse",
    "RoleListResponse",
    "RoleAssignmentCreate",
    "RoleAssignmentResponse",
    "UserPermissionsResponse",
    # Services
    "IPermissionService",
    "PermissionService",
    # Repositories
    "IPermissionRepository",
    "PermissionRepository",
    "IRoleRepository",
    "RoleRepository",
    "IRoleAssignmentRepository",
    "RoleAssignmentRepository",
    # Decorators
    "require_permission",
    "require_role",
    "require_org_membership",
    # Router
    "router",
    # Events
    "RoleCreated",
    "RoleUpdated",
    "RoleDeleted",
    "RoleAssigned",
    "PermissionDenied",
    # Constants
    "PERMISSIONS",
    "DEFAULT_ROLES",
]
