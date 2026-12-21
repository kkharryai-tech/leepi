"""
FastAPI dependency injection for the tenants module.

Provides dependencies for injecting services, managers, and authorization
checks into API endpoints.
"""

from dataclasses import dataclass
from typing import Callable, List

from fastapi import Depends, HTTPException, Path, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database import get_db
from app.platform.exceptions import NotFoundError
from app.identity.tenants.models import Membership, MembershipRole, Organization
from app.identity.tenants.permissions import (
    Permission,
    check_permission,
    has_any_permission,
    has_all_permissions,
)
from app.identity.tenants.repository import (
    InvitationRepository,
    MembershipRepository,
    OrganizationRepository,
    TeamRepository,
)
from app.identity.tenants.service import TenantService
from app.identity.tenants.organization.manager import OrganizationManager
from app.identity.tenants.team.manager import TeamManager
from app.identity.tenants.membership.manager import MembershipManager
from app.identity.tenants.invitation.manager import InvitationManager


@dataclass
class OrgContext:
    """
    Context object containing organization and membership info.

    Used by authorization dependencies to provide access to org details
    and the user's membership/role within the organization.
    """

    org_id: str
    user_id: str
    organization: Organization
    membership: Membership

    @property
    def role(self) -> str:
        """Get the user's role in the organization."""
        return self.membership.role

    @property
    def is_owner(self) -> bool:
        """Check if the user is the organization owner."""
        return self.membership.role == MembershipRole.OWNER.value

    @property
    def is_admin(self) -> bool:
        """Check if the user has admin or owner role."""
        return self.membership.role in (
            MembershipRole.OWNER.value,
            MembershipRole.ADMIN.value,
        )


# ============== Service Dependencies ==============


def get_tenant_service(db: AsyncSession = Depends(get_db)) -> TenantService:
    """
    Create and return a TenantService with all dependencies.

    This is the main service for tenant operations.
    """
    return TenantService(
        org_repo=OrganizationRepository(db),
        team_repo=TeamRepository(db),
        membership_repo=MembershipRepository(db),
        invitation_repo=InvitationRepository(db),
    )


def get_organization_manager(db: AsyncSession = Depends(get_db)) -> OrganizationManager:
    """Create and return an OrganizationManager."""
    return OrganizationManager(
        repository=OrganizationRepository(db),
    )


def get_team_manager(db: AsyncSession = Depends(get_db)) -> TeamManager:
    """Create and return a TeamManager."""
    return TeamManager(
        repository=TeamRepository(db),
    )


def get_membership_manager(db: AsyncSession = Depends(get_db)) -> MembershipManager:
    """Create and return a MembershipManager."""
    return MembershipManager(
        repository=MembershipRepository(db),
    )


def get_invitation_manager(db: AsyncSession = Depends(get_db)) -> InvitationManager:
    """Create and return an InvitationManager."""
    return InvitationManager(
        repository=InvitationRepository(db),
    )


# ============== Organization Context Dependencies ==============


def get_current_org_id(
    org_id: str = Path(..., description="Organization ID"),
) -> str:
    """Extract organization ID from path parameter."""
    return org_id


async def get_current_org(
    org_id: str = Depends(get_current_org_id),
    service: TenantService = Depends(get_tenant_service),
) -> Organization:
    """
    Get the current organization from the path parameter.

    Raises:
        HTTPException: 404 if organization not found
    """
    try:
        return await service.get_organization(org_id, user_id=None)
    except NotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Organization {org_id} not found",
        )


async def get_current_membership(
    org_id: str = Depends(get_current_org_id),
    user_id: str = None,  # Injected by auth dependency
    service: TenantService = Depends(get_tenant_service),
) -> Membership:
    """
    Get the current user's membership in the organization.

    Raises:
        HTTPException: 403 if user is not a member
    """
    membership = await service.get_user_membership(user_id, org_id)
    if not membership:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not a member of this organization",
        )
    return membership


# ============== Authorization Dependencies ==============


async def require_org_membership(
    org_id: str = Depends(get_current_org_id),
    user_id: str = None,  # Injected by auth dependency
    organization: Organization = Depends(get_current_org),
    membership: Membership = Depends(get_current_membership),
) -> OrgContext:
    """
    Require that the user is a member of the organization.

    Returns OrgContext with org and membership details.
    """
    return OrgContext(
        org_id=org_id,
        user_id=user_id,
        organization=organization,
        membership=membership,
    )


async def require_org_admin(
    context: OrgContext = Depends(require_org_membership),
) -> OrgContext:
    """
    Require that the user has admin or owner role in the organization.

    Raises:
        HTTPException: 403 if user lacks admin role
    """
    if not context.membership.role_enum.is_at_least(MembershipRole.ADMIN):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This action requires admin or owner role",
        )
    return context


async def require_org_owner(
    context: OrgContext = Depends(require_org_membership),
) -> OrgContext:
    """
    Require that the user is the organization owner.

    Raises:
        HTTPException: 403 if user is not owner
    """
    if not context.membership.role_enum.is_at_least(MembershipRole.OWNER):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This action requires owner role",
        )
    return context


def require_permission(permission: Permission) -> Callable:
    """
    Create a dependency that requires a specific permission.

    Usage:
        @router.post("/documents")
        async def create_document(
            context: OrgContext = Depends(require_permission(Permission.DOCUMENT_CREATE))
        ):
            ...
    """

    async def _check_permission(
        context: OrgContext = Depends(require_org_membership),
    ) -> OrgContext:
        if not check_permission(context.role, permission):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"You do not have permission: {permission.value}",
            )
        return context

    return _check_permission


def require_any_permission(permissions: List[Permission]) -> Callable:
    """
    Create a dependency that requires any one of the specified permissions.

    Usage:
        @router.get("/reports")
        async def view_reports(
            context: OrgContext = Depends(require_any_permission([
                Permission.DOCUMENT_READ,
                Permission.SETTINGS_VIEW,
            ]))
        ):
            ...
    """

    async def _check_any_permission(
        context: OrgContext = Depends(require_org_membership),
    ) -> OrgContext:
        if not has_any_permission(context.role, permissions):
            perm_list = ", ".join(p.value for p in permissions)
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"You need at least one of these permissions: {perm_list}",
            )
        return context

    return _check_any_permission


def require_all_permissions(permissions: List[Permission]) -> Callable:
    """
    Create a dependency that requires all of the specified permissions.

    Usage:
        @router.post("/admin/bulk-delete")
        async def bulk_delete(
            context: OrgContext = Depends(require_all_permissions([
                Permission.DOCUMENT_DELETE,
                Permission.SETTINGS_UPDATE,
            ]))
        ):
            ...
    """

    async def _check_all_permissions(
        context: OrgContext = Depends(require_org_membership),
    ) -> OrgContext:
        if not has_all_permissions(context.role, permissions):
            perm_list = ", ".join(p.value for p in permissions)
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"You need all of these permissions: {perm_list}",
            )
        return context

    return _check_all_permissions
