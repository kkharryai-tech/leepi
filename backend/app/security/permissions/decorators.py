"""
Permission decorators for FastAPI endpoints.

Provides decorators to enforce RBAC on API endpoints.
"""

from functools import wraps
from typing import Optional, List, Callable, Any

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database import get_db
from app.platform.exceptions import AuthorizationError
from app.security.permissions.service import PermissionService
from app.security.permissions.repository import (
    RoleRepository,
    RoleAssignmentRepository,
)


async def get_permission_service(db: AsyncSession = Depends(get_db)) -> PermissionService:
    """Create permission service with dependencies."""
    return PermissionService(
        role_repo=RoleRepository(db),
        assignment_repo=RoleAssignmentRepository(db),
    )


async def _get_current_user_id(request: Request) -> Optional[str]:
    """
    Extract current user ID from request.

    This looks for user_id in the request state, which should be set
    by authentication middleware.
    """
    return getattr(request.state, "user_id", None)


async def _get_org_id_from_request(request: Request) -> Optional[str]:
    """
    Extract organization ID from request.

    Looks in:
    1. Path parameters (org_id)
    2. Query parameters (org_id)
    3. Request body (org_id)
    4. Request state (set by middleware)
    """
    # Check path parameters
    if hasattr(request, "path_params"):
        org_id = request.path_params.get("org_id")
        if org_id:
            return org_id

    # Check query parameters
    org_id = request.query_params.get("org_id")
    if org_id:
        return org_id

    # Check request state (may be set by middleware)
    org_id = getattr(request.state, "org_id", None)
    if org_id:
        return org_id

    return None


class RequirePermission:
    """
    Dependency class that checks if the current user has a specific permission.

    Usage:
        @router.get("/documents")
        async def list_documents(
            permission_check: None = Depends(RequirePermission("documents", "read")),
            ...
        ):
            ...
    """

    def __init__(
        self,
        resource: str,
        action: str,
        org_id_param: Optional[str] = None,
    ):
        """
        Initialize permission requirement.

        Args:
            resource: Resource name (e.g., "documents")
            action: Action name (e.g., "read")
            org_id_param: Optional parameter name for org_id extraction
        """
        self.resource = resource
        self.action = action
        self.org_id_param = org_id_param

    async def __call__(
        self,
        request: Request,
        db: AsyncSession = Depends(get_db),
    ) -> None:
        """Check permission and raise HTTPException if denied."""
        # Get user ID
        user_id = await _get_current_user_id(request)
        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Not authenticated",
                headers={"WWW-Authenticate": "Bearer"},
            )

        # Get org ID
        org_id = await _get_org_id_from_request(request)
        if not org_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Organization ID required",
            )

        # Check permission
        service = PermissionService(
            role_repo=RoleRepository(db),
            assignment_repo=RoleAssignmentRepository(db),
        )

        has_permission = await service.check_permission(
            user_id=user_id,
            org_id=org_id,
            resource=self.resource,
            action=self.action,
            ip_address=request.client.host if request.client else None,
            user_agent=request.headers.get("user-agent"),
            endpoint=str(request.url.path),
        )

        if not has_permission:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Permission denied: {self.resource}:{self.action}",
            )


class RequireRole:
    """
    Dependency class that checks if the current user has one of the specified roles.

    Usage:
        @router.delete("/roles/{role_id}")
        async def delete_role(
            role_check: None = Depends(RequireRole(["owner", "admin"])),
            ...
        ):
            ...
    """

    def __init__(self, roles: List[str]):
        """
        Initialize role requirement.

        Args:
            roles: List of allowed role names
        """
        self.roles = roles

    async def __call__(
        self,
        request: Request,
        db: AsyncSession = Depends(get_db),
    ) -> None:
        """Check role and raise HTTPException if user doesn't have required role."""
        # Get user ID
        user_id = await _get_current_user_id(request)
        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Not authenticated",
                headers={"WWW-Authenticate": "Bearer"},
            )

        # Get org ID
        org_id = await _get_org_id_from_request(request)
        if not org_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Organization ID required",
            )

        # Check role
        service = PermissionService(
            role_repo=RoleRepository(db),
            assignment_repo=RoleAssignmentRepository(db),
        )

        has_role = await service.has_role(user_id, org_id, self.roles)

        if not has_role:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Required role: {' or '.join(self.roles)}",
            )


class RequireOrgMembership:
    """
    Dependency class that verifies user is a member of the organization.

    Usage:
        @router.get("/organizations/{org_id}")
        async def get_organization(
            membership_check: None = Depends(RequireOrgMembership()),
            ...
        ):
            ...
    """

    async def __call__(
        self,
        request: Request,
        db: AsyncSession = Depends(get_db),
    ) -> None:
        """Check membership and raise HTTPException if user is not a member."""
        # Get user ID
        user_id = await _get_current_user_id(request)
        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Not authenticated",
                headers={"WWW-Authenticate": "Bearer"},
            )

        # Get org ID
        org_id = await _get_org_id_from_request(request)
        if not org_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Organization ID required",
            )

        # Check membership
        service = PermissionService(
            role_repo=RoleRepository(db),
            assignment_repo=RoleAssignmentRepository(db),
        )

        is_member = await service.is_org_member(user_id, org_id)

        if not is_member:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not a member of this organization",
            )


# ============== Decorator Functions ==============


def require_permission(resource: str, action: str):
    """
    Decorator factory for permission-based access control.

    Usage:
        @require_permission("documents", "create")
        async def create_document(...):
            ...

    Note: This returns a FastAPI Depends instance, not a decorator.
    Use as a dependency parameter, not as a function decorator.
    """
    return Depends(RequirePermission(resource, action))


def require_role(roles: List[str]):
    """
    Decorator factory for role-based access control.

    Usage:
        @require_role(["owner", "admin"])
        async def admin_action(...):
            ...

    Note: This returns a FastAPI Depends instance.
    """
    return Depends(RequireRole(roles))


def require_org_membership():
    """
    Decorator factory for organization membership verification.

    Usage:
        @require_org_membership()
        async def org_resource(...):
            ...

    Note: This returns a FastAPI Depends instance.
    """
    return Depends(RequireOrgMembership())


# ============== Helper Functions ==============


async def check_permission_helper(
    user_id: str,
    org_id: str,
    resource: str,
    action: str,
    db: AsyncSession,
) -> bool:
    """
    Helper function to check permission programmatically.

    Use this when you need to check permissions outside of endpoint decorators.

    Args:
        user_id: User to check
        org_id: Organization context
        resource: Resource name
        action: Action name
        db: Database session

    Returns:
        True if user has permission, False otherwise
    """
    service = PermissionService(
        role_repo=RoleRepository(db),
        assignment_repo=RoleAssignmentRepository(db),
    )
    return await service.check_permission(user_id, org_id, resource, action)


async def get_user_permissions_helper(
    user_id: str,
    org_id: str,
    db: AsyncSession,
) -> List[str]:
    """
    Helper function to get user permissions programmatically.

    Args:
        user_id: User to get permissions for
        org_id: Organization context
        db: Database session

    Returns:
        List of permission strings
    """
    service = PermissionService(
        role_repo=RoleRepository(db),
        assignment_repo=RoleAssignmentRepository(db),
    )
    return await service.get_user_permissions(user_id, org_id)
