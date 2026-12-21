"""
FastAPI router for the permissions module.

Defines all RBAC-related API endpoints.
"""

from typing import Optional, List, NoReturn
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database import get_db
from app.platform.utils import PaginationParams, PaginatedResponse
from app.identity.auth.dependencies import get_current_user, CurrentUser
from app.platform.exceptions import (
    NotFoundError,
    ValidationError,
    ConflictError,
    AuthorizationError,
)
from app.security.permissions.schemas import (
    PermissionResponse,
    PermissionListResponse,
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
from app.security.permissions.service import PermissionService
from app.security.permissions.repository import (
    RoleRepository,
    RoleAssignmentRepository,
)
from app.security.permissions.constants import PERMISSIONS


router = APIRouter(prefix="/api/v1", tags=["permissions"])


# ============== Dependency Injection ==============


async def get_permission_service(db: AsyncSession = Depends(get_db)) -> PermissionService:
    """Create permission service with async database session."""
    return PermissionService(
        role_repo=RoleRepository(db),
        assignment_repo=RoleAssignmentRepository(db),
    )


def handle_service_exception(e: Exception) -> NoReturn:
    """Convert service exceptions to HTTP exceptions."""
    if isinstance(e, NotFoundError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )
    elif isinstance(e, ValidationError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"message": e.message, "field": e.details.get("field")},
        )
    elif isinstance(e, ConflictError):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=e.message,
        )
    elif isinstance(e, AuthorizationError):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=e.message,
        )
    else:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        )


# ============== Permission Endpoints ==============


@router.get(
    "/permissions",
    response_model=PermissionListResponse,
    summary="List all permissions",
    description="Get all available permissions grouped by resource.",
)
async def list_permissions(
    current_user: CurrentUser,
) -> PermissionListResponse:
    """List all available permissions."""
    return PermissionListResponse(resources=PERMISSIONS)


# ============== Organization Role Endpoints ==============


@router.get(
    "/organizations/{org_id}/roles",
    response_model=List[RoleListResponse],
    summary="List organization roles",
    description="List all roles for an organization.",
)
async def list_roles(
    org_id: str,
    current_user: CurrentUser,
    include_system: bool = Query(default=True, description="Include system roles"),
    service: PermissionService = Depends(get_permission_service),
) -> List[RoleListResponse]:
    """List all roles for an organization."""
    user_id = current_user.id
    try:
        # Check user is member of org
        if not await service.is_org_member(user_id, org_id):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not a member of this organization",
            )

        roles = await service.list_roles(org_id, include_system)

        result = []
        for role in roles:
            members_count = await service.get_role_members_count(role.id)
            result.append(
                RoleListResponse(
                    id=role.id,
                    name=role.name,
                    description=role.description,
                    is_system=role.is_system,
                    permissions_count=len(role.permissions or []),
                    members_count=members_count,
                )
            )

        return result
    except HTTPException:
        raise
    except Exception as e:
        handle_service_exception(e)


@router.post(
    "/organizations/{org_id}/roles",
    response_model=RoleResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create custom role",
    description="Create a new custom role for the organization.",
)
async def create_role(
    org_id: str,
    role_data: RoleCreate,
    current_user: CurrentUser,
    service: PermissionService = Depends(get_permission_service),
) -> RoleResponse:
    """Create a new custom role."""
    user_id = current_user.id
    try:
        # Check user has permission to create roles
        has_permission = await service.check_permission(
            user_id, org_id, "roles", "create"
        )
        if not has_permission:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Permission denied: roles:create",
            )

        role = await service.create_custom_role(org_id, role_data, user_id)
        return RoleResponse.model_validate(role)
    except HTTPException:
        raise
    except Exception as e:
        handle_service_exception(e)


@router.get(
    "/organizations/{org_id}/roles/{role_id}",
    response_model=RoleDetailResponse,
    summary="Get role details",
    description="Get detailed information about a specific role.",
)
async def get_role(
    org_id: str,
    role_id: str,
    current_user: CurrentUser,
    service: PermissionService = Depends(get_permission_service),
) -> RoleDetailResponse:
    """Get role details."""
    user_id = current_user.id
    try:
        # Check user is member of org
        if not await service.is_org_member(user_id, org_id):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not a member of this organization",
            )

        role = await service.get_role(role_id, org_id)

        return RoleDetailResponse(
            id=role.id,
            org_id=role.org_id,
            name=role.name,
            description=role.description,
            is_system=role.is_system,
            permissions=role.permissions or [],
            created_at=role.created_at,
            updated_at=role.updated_at,
            created_by_id=role.created_by_id,
            expanded_permissions=role.get_expanded_permissions(),
        )
    except HTTPException:
        raise
    except Exception as e:
        handle_service_exception(e)


@router.patch(
    "/organizations/{org_id}/roles/{role_id}",
    response_model=RoleResponse,
    summary="Update role",
    description="Update a custom role. System roles cannot be modified.",
)
async def update_role(
    org_id: str,
    role_id: str,
    role_data: RoleUpdate,
    current_user: CurrentUser,
    service: PermissionService = Depends(get_permission_service),
) -> RoleResponse:
    """Update a custom role."""
    user_id = current_user.id
    try:
        # Check user has permission to update roles
        has_permission = await service.check_permission(
            user_id, org_id, "roles", "update"
        )
        if not has_permission:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Permission denied: roles:update",
            )

        role = await service.update_role(role_id, org_id, role_data, user_id)
        return RoleResponse.model_validate(role)
    except HTTPException:
        raise
    except Exception as e:
        handle_service_exception(e)


@router.delete(
    "/organizations/{org_id}/roles/{role_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete role",
    description="Delete a custom role. System roles cannot be deleted.",
)
async def delete_role(
    org_id: str,
    role_id: str,
    current_user: CurrentUser,
    service: PermissionService = Depends(get_permission_service),
) -> None:
    """Delete a custom role."""
    user_id = current_user.id
    try:
        # Check user has permission to delete roles
        has_permission = await service.check_permission(
            user_id, org_id, "roles", "delete"
        )
        if not has_permission:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Permission denied: roles:delete",
            )

        await service.delete_role(role_id, org_id, user_id)
    except HTTPException:
        raise
    except Exception as e:
        handle_service_exception(e)


# ============== Role Assignment Endpoints ==============


@router.post(
    "/organizations/{org_id}/roles/assign",
    response_model=RoleAssignmentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Assign role to user",
    description="Assign a role to a user in the organization.",
)
async def assign_role(
    org_id: str,
    assignment_data: RoleAssignmentCreate,
    current_user: CurrentUser,
    service: PermissionService = Depends(get_permission_service),
) -> RoleAssignmentResponse:
    """Assign a role to a user."""
    user_id = current_user.id
    try:
        # Check user has permission to update roles
        has_permission = await service.check_permission(
            user_id, org_id, "members", "update_role"
        )
        if not has_permission:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Permission denied: members:update_role",
            )

        assignment = await service.assign_role(
            user_id=assignment_data.user_id,
            role_id=assignment_data.role_id,
            org_id=org_id,
            assigned_by=user_id,
        )

        # Get role name for response
        role = await service.get_role(assignment.role_id, org_id)

        return RoleAssignmentResponse(
            id=assignment.id,
            user_id=assignment.user_id,
            role_id=assignment.role_id,
            org_id=assignment.org_id,
            assigned_by_id=assignment.assigned_by_id,
            assigned_at=assignment.assigned_at,
            is_active=assignment.is_active,
            role_name=role.name if role else None,
        )
    except HTTPException:
        raise
    except Exception as e:
        handle_service_exception(e)


# ============== User Permission Endpoints ==============


@router.get(
    "/users/me/permissions",
    response_model=UserPermissionsResponse,
    summary="Get my permissions",
    description="Get the current user's permissions in an organization.",
)
async def get_my_permissions(
    current_user: CurrentUser,
    org_id: str = Query(description="Organization ID"),
    service: PermissionService = Depends(get_permission_service),
) -> UserPermissionsResponse:
    """Get current user's permissions."""
    user_id = current_user.id
    try:
        role = await service.get_user_role(user_id, org_id)
        permissions = await service.get_user_permissions(user_id, org_id)

        return UserPermissionsResponse(
            user_id=user_id,
            org_id=org_id,
            role=RoleResponse.model_validate(role) if role else None,
            permissions=permissions,
            has_any_permission=len(permissions) > 0,
        )
    except Exception as e:
        handle_service_exception(e)


@router.get(
    "/users/me/permissions/check",
    response_model=PermissionCheckResponse,
    summary="Check permission",
    description="Check if the current user has a specific permission.",
)
async def check_my_permission(
    current_user: CurrentUser,
    org_id: str = Query(description="Organization ID"),
    resource: str = Query(description="Resource name"),
    action: str = Query(description="Action name"),
    service: PermissionService = Depends(get_permission_service),
) -> PermissionCheckResponse:
    """Check if current user has a specific permission."""
    user_id = current_user.id
    try:
        has_permission = await service.check_permission(user_id, org_id, resource, action)
        role = await service.get_user_role(user_id, org_id)

        return PermissionCheckResponse(
            allowed=has_permission,
            permission=f"{resource}:{action}",
            user_id=user_id,
            org_id=org_id,
            role_name=role.name if role else None,
        )
    except Exception as e:
        handle_service_exception(e)
