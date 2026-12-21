"""
FastAPI router for the tenants module.

Defines all organization, team, membership, and invitation API endpoints.
"""

from typing import Optional, Any, NoReturn
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database import get_db
from app.platform.utils import PaginationParams, PaginatedResponse
from app.platform.exceptions import (
    NotFoundError,
    ValidationError,
    ConflictError,
    AuthorizationError,
    BadRequestError,
)
from app.identity.tenants.schemas import (
    OrganizationCreate,
    OrganizationUpdate,
    OrganizationResponse,
    OrganizationListResponse,
    OrganizationWithMembershipResponse,
    TeamCreate,
    TeamUpdate,
    TeamResponse,
    MembershipCreate,
    MembershipUpdate,
    MembershipResponse,
    InvitationCreate,
    InvitationResponse,
    InvitationPublicResponse,
    OwnershipTransferRequest,
)
from app.identity.tenants.service import TenantService
from app.identity.tenants.repository import (
    OrganizationRepository,
    TeamRepository,
    MembershipRepository,
    InvitationRepository,
)
from app.identity.auth.dependencies import CurrentUser, OptionalUser
from app.identity.auth.models import User


router = APIRouter(prefix="/api/v1/tenants", tags=["tenants"])


# ============== Dependency Injection ==============


def get_tenant_service(db: AsyncSession = Depends(get_db)) -> TenantService:
    """Create tenant service with dependencies."""
    return TenantService(
        org_repo=OrganizationRepository(db),
        team_repo=TeamRepository(db),
        membership_repo=MembershipRepository(db),
        invitation_repo=InvitationRepository(db),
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
    elif isinstance(e, BadRequestError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=e.message,
        )
    else:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        )


# ============== Organization Endpoints ==============


@router.post(
    "/organizations",
    response_model=OrganizationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create organization",
    description="Create a new organization. The authenticated user becomes the owner.",
)
async def create_organization(
    org_data: OrganizationCreate,
    current_user: CurrentUser,
    service: TenantService = Depends(get_tenant_service),
) -> OrganizationResponse:
    """Create a new organization."""
    try:
        organization = await service.create_organization(current_user.id, org_data)
        member_count = await service.org_repo.count_members(organization.id)
        response = OrganizationResponse.model_validate(organization)
        response.member_count = member_count
        return response
    except Exception as e:
        handle_service_exception(e)


@router.get(
    "/organizations",
    response_model=PaginatedResponse,
    summary="List organizations",
    description="List all organizations the authenticated user is a member of.",
)
async def list_organizations(
    current_user: CurrentUser,
    page: int = Query(default=1, ge=1),
    per_page: int = Query(default=20, ge=1, le=100),
    service: TenantService = Depends(get_tenant_service),
) -> PaginatedResponse:
    """List user's organizations."""
    try:
        pagination = PaginationParams(page=page, per_page=per_page)
        organizations, total = await service.list_user_organizations(current_user.id, pagination)

        return PaginatedResponse.create(
            items=[OrganizationListResponse.model_validate(org) for org in organizations],
            total=total,
            pagination=pagination,
        )
    except Exception as e:
        handle_service_exception(e)


@router.get(
    "/organizations/{org_id}",
    response_model=OrganizationWithMembershipResponse,
    summary="Get organization",
    description="Get organization details by ID.",
)
async def get_organization(
    org_id: str,
    current_user: CurrentUser,
    service: TenantService = Depends(get_tenant_service),
) -> OrganizationWithMembershipResponse:
    """Get organization by ID."""
    try:
        organization = await service.get_organization(org_id, current_user.id)
        membership = await service.get_user_membership(current_user.id, org_id)
        member_count = await service.org_repo.count_members(organization.id)

        response = OrganizationWithMembershipResponse.model_validate(organization)
        response.member_count = member_count
        if membership:
            response.membership = MembershipResponse.model_validate(membership)
        return response
    except Exception as e:
        handle_service_exception(e)


@router.patch(
    "/organizations/{org_id}",
    response_model=OrganizationResponse,
    summary="Update organization",
    description="Update organization information. Requires admin role.",
)
async def update_organization(
    org_id: str,
    org_data: OrganizationUpdate,
    current_user: CurrentUser,
    service: TenantService = Depends(get_tenant_service),
) -> OrganizationResponse:
    """Update organization."""
    try:
        organization = await service.update_organization(org_id, org_data, current_user.id)
        return OrganizationResponse.model_validate(organization)
    except Exception as e:
        handle_service_exception(e)


@router.delete(
    "/organizations/{org_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete organization",
    description="Soft delete an organization. Requires owner role.",
)
async def delete_organization(
    org_id: str,
    current_user: CurrentUser,
    service: TenantService = Depends(get_tenant_service),
) -> None:
    """Delete organization."""
    try:
        await service.delete_organization(org_id, current_user.id)
    except Exception as e:
        handle_service_exception(e)


# ============== Team Endpoints ==============


@router.post(
    "/organizations/{org_id}/teams",
    response_model=TeamResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create team",
    description="Create a new team in an organization. Requires admin role.",
)
async def create_team(
    org_id: str,
    team_data: TeamCreate,
    current_user: CurrentUser,
    service: TenantService = Depends(get_tenant_service),
) -> TeamResponse:
    """Create a new team."""
    try:
        team = await service.create_team(org_id, team_data, current_user.id)
        return TeamResponse.model_validate(team)
    except Exception as e:
        handle_service_exception(e)


@router.get(
    "/organizations/{org_id}/teams",
    response_model=PaginatedResponse,
    summary="List teams",
    description="List all teams in an organization.",
)
async def list_teams(
    org_id: str,
    current_user: CurrentUser,
    page: int = Query(default=1, ge=1),
    per_page: int = Query(default=20, ge=1, le=100),
    service: TenantService = Depends(get_tenant_service),
) -> PaginatedResponse:
    """List teams in an organization."""
    try:
        pagination = PaginationParams(page=page, per_page=per_page)
        teams, total = await service.list_teams(org_id, current_user.id, pagination)

        return PaginatedResponse.create(
            items=[TeamResponse.model_validate(t) for t in teams],
            total=total,
            pagination=pagination,
        )
    except Exception as e:
        handle_service_exception(e)


@router.get(
    "/organizations/{org_id}/teams/{team_id}",
    response_model=TeamResponse,
    summary="Get team",
    description="Get team details by ID.",
)
async def get_team(
    org_id: str,
    team_id: str,
    current_user: CurrentUser,
    service: TenantService = Depends(get_tenant_service),
) -> TeamResponse:
    """Get team by ID."""
    try:
        team = await service.get_team(org_id, team_id, current_user.id)
        member_count = await service.team_repo.count_members(team_id)
        response = TeamResponse.model_validate(team)
        response.member_count = member_count
        return response
    except Exception as e:
        handle_service_exception(e)


@router.patch(
    "/organizations/{org_id}/teams/{team_id}",
    response_model=TeamResponse,
    summary="Update team",
    description="Update team information. Requires admin role.",
)
async def update_team(
    org_id: str,
    team_id: str,
    team_data: TeamUpdate,
    current_user: CurrentUser,
    service: TenantService = Depends(get_tenant_service),
) -> TeamResponse:
    """Update team."""
    try:
        team = await service.update_team(org_id, team_id, team_data, current_user.id)
        return TeamResponse.model_validate(team)
    except Exception as e:
        handle_service_exception(e)


@router.delete(
    "/organizations/{org_id}/teams/{team_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete team",
    description="Delete a team. Members are reassigned to the default team. Requires admin role.",
)
async def delete_team(
    org_id: str,
    team_id: str,
    current_user: CurrentUser,
    service: TenantService = Depends(get_tenant_service),
) -> None:
    """Delete team."""
    try:
        await service.delete_team(org_id, team_id, current_user.id)
    except Exception as e:
        handle_service_exception(e)


# ============== Member Endpoints ==============


@router.get(
    "/organizations/{org_id}/members",
    response_model=PaginatedResponse,
    summary="List members",
    description="List all members in an organization.",
)
async def list_members(
    org_id: str,
    current_user: CurrentUser,
    page: int = Query(default=1, ge=1),
    per_page: int = Query(default=20, ge=1, le=100),
    service: TenantService = Depends(get_tenant_service),
) -> PaginatedResponse:
    """List members in an organization."""
    try:
        pagination = PaginationParams(page=page, per_page=per_page)
        members, total = await service.list_members(org_id, current_user.id, pagination)

        items = []
        for m in members:
            resp = MembershipResponse.model_validate(m)
            if hasattr(m, 'user') and m.user:
                resp.user_email = m.user.email
                resp.user_display_name = getattr(m.user, 'full_name', None) or m.user.email
            items.append(resp)

        return PaginatedResponse.create(
            items=items,
            total=total,
            pagination=pagination,
        )
    except Exception as e:
        handle_service_exception(e)


@router.post(
    "/organizations/{org_id}/members",
    response_model=MembershipResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Add member",
    description="Add a user as a member of an organization. Requires admin role.",
)
async def add_member(
    org_id: str,
    member_data: MembershipCreate,
    current_user: CurrentUser,
    service: TenantService = Depends(get_tenant_service),
) -> MembershipResponse:
    """Add a member to an organization."""
    try:
        membership = await service.add_member(org_id, member_data, current_user.id)
        return MembershipResponse.model_validate(membership)
    except Exception as e:
        handle_service_exception(e)


@router.patch(
    "/organizations/{org_id}/members/{member_user_id}",
    response_model=MembershipResponse,
    summary="Update member role",
    description="Update a member's role. Requires owner role.",
)
async def update_member_role(
    org_id: str,
    member_user_id: str,
    member_data: MembershipUpdate,
    current_user: CurrentUser,
    service: TenantService = Depends(get_tenant_service),
) -> MembershipResponse:
    """Update a member's role."""
    try:
        membership = await service.update_member_role(org_id, member_user_id, member_data, current_user.id)
        return MembershipResponse.model_validate(membership)
    except Exception as e:
        handle_service_exception(e)


@router.delete(
    "/organizations/{org_id}/members/{member_user_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Remove member",
    description="Remove a member from an organization. Requires admin role (or self-removal).",
)
async def remove_member(
    org_id: str,
    member_user_id: str,
    current_user: CurrentUser,
    service: TenantService = Depends(get_tenant_service),
) -> None:
    """Remove a member from an organization."""
    try:
        await service.remove_member(org_id, member_user_id, current_user.id)
    except Exception as e:
        handle_service_exception(e)


# ============== Invitation Endpoints ==============


@router.post(
    "/organizations/{org_id}/invitations",
    response_model=InvitationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Send invitation",
    description="Send an invitation to join an organization. Requires admin role.",
)
async def send_invitation(
    org_id: str,
    invitation_data: InvitationCreate,
    current_user: CurrentUser,
    service: TenantService = Depends(get_tenant_service),
) -> InvitationResponse:
    """Send an invitation."""
    try:
        invitation = await service.send_invitation(org_id, invitation_data, current_user.id)
        return InvitationResponse.model_validate(invitation)
    except Exception as e:
        handle_service_exception(e)


@router.get(
    "/organizations/{org_id}/invitations",
    response_model=PaginatedResponse,
    summary="List invitations",
    description="List pending invitations for an organization. Requires admin role.",
)
async def list_invitations(
    org_id: str,
    current_user: CurrentUser,
    page: int = Query(default=1, ge=1),
    per_page: int = Query(default=20, ge=1, le=100),
    service: TenantService = Depends(get_tenant_service),
) -> PaginatedResponse:
    """List pending invitations."""
    try:
        pagination = PaginationParams(page=page, per_page=per_page)
        invitations, total = await service.list_invitations(org_id, current_user.id, pagination)

        return PaginatedResponse.create(
            items=[InvitationResponse.model_validate(i) for i in invitations],
            total=total,
            pagination=pagination,
        )
    except Exception as e:
        handle_service_exception(e)


@router.delete(
    "/organizations/{org_id}/invitations/{invitation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Cancel invitation",
    description="Cancel a pending invitation. Requires admin role.",
)
async def cancel_invitation(
    org_id: str,
    invitation_id: str,
    current_user: CurrentUser,
    service: TenantService = Depends(get_tenant_service),
) -> None:
    """Cancel an invitation."""
    try:
        await service.cancel_invitation(org_id, invitation_id, current_user.id)
    except Exception as e:
        handle_service_exception(e)


# ============== Public Invitation Endpoints ==============


@router.get(
    "/invitations/{token}",
    response_model=InvitationPublicResponse,
    summary="Get invitation",
    description="Get invitation details by token. Available to unauthenticated users.",
)
async def get_invitation_by_token(
    token: str,
    service: TenantService = Depends(get_tenant_service),
) -> InvitationPublicResponse:
    """Get invitation by token (public)."""
    try:
        invitation = await service.get_invitation_by_token(token)
        org = await service.org_repo.get_by_id(invitation.org_id)

        response = InvitationPublicResponse(
            id=invitation.id,
            email=invitation.email,
            role=invitation.role,
            expires_at=invitation.expires_at,
            is_expired=invitation.is_expired,
            is_accepted=invitation.is_accepted,
            organization_name=org.name if org else None,
            organization_slug=org.slug if org else None,
        )
        return response
    except Exception as e:
        handle_service_exception(e)


@router.post(
    "/invitations/{token}/accept",
    response_model=MembershipResponse,
    summary="Accept invitation",
    description="Accept an invitation and join an organization.",
)
async def accept_invitation(
    token: str,
    current_user: CurrentUser,
    service: TenantService = Depends(get_tenant_service),
) -> MembershipResponse:
    """Accept an invitation."""
    try:
        membership = await service.accept_invitation(token, current_user.id, current_user.email)
        return MembershipResponse.model_validate(membership)
    except Exception as e:
        handle_service_exception(e)


# ============== Ownership Transfer Endpoint ==============


@router.post(
    "/organizations/{org_id}/transfer-ownership",
    response_model=OrganizationResponse,
    summary="Transfer ownership",
    description="Transfer organization ownership to another member. Requires owner role.",
)
async def transfer_ownership(
    org_id: str,
    transfer_data: OwnershipTransferRequest,
    current_user: CurrentUser,
    service: TenantService = Depends(get_tenant_service),
) -> OrganizationResponse:
    """Transfer organization ownership."""
    try:
        # transfer_ownership returns a membership, but we want org response
        await service.transfer_ownership(org_id, transfer_data.new_owner_id, current_user.id)
        organization = await service.get_organization(org_id, current_user.id)
        return OrganizationResponse.model_validate(organization)
    except Exception as e:
        handle_service_exception(e)
