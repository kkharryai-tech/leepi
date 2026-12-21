"""
Tenants module for Leepi.ai.

This module provides multi-tenant organization support including:
- Organizations: Top-level tenant entities
- Teams: Sub-groups within organizations
- Memberships: User roles within organizations
- Invitations: Pending organization invites
"""

from app.identity.tenants.models import (
    Organization,
    Team,
    Membership,
    Invitation,
    MembershipRole,
    SubscriptionTier,
)
from app.identity.tenants.schemas import (
    OrganizationCreate,
    OrganizationUpdate,
    OrganizationResponse,
    OrganizationListResponse,
    TeamCreate,
    TeamUpdate,
    TeamResponse,
    MembershipCreate,
    MembershipUpdate,
    MembershipResponse,
    InvitationCreate,
    InvitationResponse,
)
from app.identity.tenants.service import ITenantService, TenantService
from app.identity.tenants.repository import (
    IOrganizationRepository,
    OrganizationRepository,
    ITeamRepository,
    TeamRepository,
    IMembershipRepository,
    MembershipRepository,
    IInvitationRepository,
    InvitationRepository,
)
from app.identity.tenants.events import (
    OrganizationCreated,
    OrganizationUpdated,
    OrganizationDeleted,
    TeamCreated,
    TeamUpdated,
    TeamDeleted,
    MemberAdded,
    MemberRemoved,
    MemberRoleChanged,
    InvitationSent,
    InvitationAccepted,
    InvitationCancelled,
    InvitationExpired,
)

__all__ = [
    # Models
    "Organization",
    "Team",
    "Membership",
    "Invitation",
    "MembershipRole",
    "SubscriptionTier",
    # Schemas
    "OrganizationCreate",
    "OrganizationUpdate",
    "OrganizationResponse",
    "OrganizationListResponse",
    "TeamCreate",
    "TeamUpdate",
    "TeamResponse",
    "MembershipCreate",
    "MembershipUpdate",
    "MembershipResponse",
    "InvitationCreate",
    "InvitationResponse",
    # Service
    "ITenantService",
    "TenantService",
    # Repositories
    "IOrganizationRepository",
    "OrganizationRepository",
    "ITeamRepository",
    "TeamRepository",
    "IMembershipRepository",
    "MembershipRepository",
    "IInvitationRepository",
    "InvitationRepository",
    # Events
    "OrganizationCreated",
    "OrganizationUpdated",
    "OrganizationDeleted",
    "TeamCreated",
    "TeamUpdated",
    "TeamDeleted",
    "MemberAdded",
    "MemberRemoved",
    "MemberRoleChanged",
    "InvitationSent",
    "InvitationAccepted",
    "InvitationCancelled",
    "InvitationExpired",
]
