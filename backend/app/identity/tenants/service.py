"""
Service layer for the tenants module.

Contains business logic for organization, team, membership, and invitation
management. All cross-cutting concerns (events, validation) are handled here.
"""

from typing import Optional, List, Tuple, Protocol, Any
from uuid import uuid4
import re
import secrets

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
    TeamCreate,
    TeamUpdate,
    MembershipCreate,
    MembershipUpdate,
    InvitationCreate,
)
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
    OwnershipTransferred,
    InvitationSent,
    InvitationAccepted,
    InvitationCancelled,
)
from app.platform.events import EventBus, publish_event
from app.platform.exceptions import (
    NotFoundError,
    ValidationError,
    ConflictError,
    AuthorizationError,
    BadRequestError,
)
from app.platform.utils.pagination import PaginationParams


class ITenantService(Protocol):
    """Protocol defining the tenant service interface."""

    # Organization methods
    async def create_organization(
        self,
        owner_id: str,
        org_data: OrganizationCreate,
    ) -> Organization:
        """Create a new organization."""
        ...

    async def get_organization(
        self,
        org_id: str,
        user_id: Optional[str] = None,
    ) -> Organization:
        """Get organization by ID."""
        ...

    async def get_organization_by_slug(
        self,
        slug: str,
        user_id: Optional[str] = None,
    ) -> Organization:
        """Get organization by slug."""
        ...

    async def update_organization(
        self,
        org_id: str,
        org_data: OrganizationUpdate,
        user_id: str,
    ) -> Organization:
        """Update organization information."""
        ...

    async def delete_organization(
        self,
        org_id: str,
        user_id: str,
    ) -> Organization:
        """Soft delete an organization."""
        ...

    async def list_user_organizations(
        self,
        user_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Organization], int]:
        """List organizations for a user."""
        ...

    # Team methods
    async def create_team(
        self,
        org_id: str,
        team_data: TeamCreate,
        user_id: str,
    ) -> Team:
        """Create a new team."""
        ...

    async def get_team(
        self,
        org_id: str,
        team_id: str,
        user_id: str,
    ) -> Team:
        """Get team by ID."""
        ...

    async def update_team(
        self,
        org_id: str,
        team_id: str,
        team_data: TeamUpdate,
        user_id: str,
    ) -> Team:
        """Update team information."""
        ...

    async def delete_team(
        self,
        org_id: str,
        team_id: str,
        user_id: str,
    ) -> None:
        """Delete a team."""
        ...

    async def list_teams(
        self,
        org_id: str,
        user_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Team], int]:
        """List teams in an organization."""
        ...

    # Membership methods
    async def add_member(
        self,
        org_id: str,
        member_data: MembershipCreate,
        added_by_id: str,
    ) -> Membership:
        """Add a member to an organization."""
        ...

    async def remove_member(
        self,
        org_id: str,
        member_user_id: str,
        removed_by_id: str,
    ) -> None:
        """Remove a member from an organization."""
        ...

    async def update_member_role(
        self,
        org_id: str,
        member_user_id: str,
        member_data: MembershipUpdate,
        updated_by_id: str,
    ) -> Membership:
        """Update a member's role."""
        ...

    async def list_members(
        self,
        org_id: str,
        user_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Membership], int]:
        """List members in an organization."""
        ...

    # Invitation methods
    async def send_invitation(
        self,
        org_id: str,
        invitation_data: InvitationCreate,
        invited_by_id: str,
    ) -> Invitation:
        """Send an invitation."""
        ...

    async def accept_invitation(
        self,
        token: str,
        user_id: str,
        user_email: str,
    ) -> Membership:
        """Accept an invitation."""
        ...

    async def cancel_invitation(
        self,
        org_id: str,
        invitation_id: str,
        cancelled_by_id: str,
    ) -> None:
        """Cancel an invitation."""
        ...

    async def get_invitation_by_token(self, token: str) -> Invitation:
        """Get invitation by token."""
        ...

    async def list_invitations(
        self,
        org_id: str,
        user_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Invitation], int]:
        """List pending invitations."""
        ...

    # Ownership
    async def transfer_ownership(
        self,
        org_id: str,
        new_owner_id: str,
        current_owner_id: str,
    ) -> Organization:
        """Transfer organization ownership."""
        ...


def generate_slug(name: str) -> str:
    """Generate a URL-safe slug from a name."""
    # Convert to lowercase
    slug = name.lower()
    # Replace spaces and underscores with hyphens
    slug = re.sub(r'[\s_]+', '-', slug)
    # Remove non-alphanumeric characters except hyphens
    slug = re.sub(r'[^a-z0-9-]', '', slug)
    # Replace multiple consecutive hyphens with single hyphen
    slug = re.sub(r'-+', '-', slug)
    # Remove leading/trailing hyphens
    slug = slug.strip('-')
    # Limit length
    slug = slug[:50]
    return slug


def generate_invitation_token() -> str:
    """Generate a secure random token for invitations."""
    return secrets.token_urlsafe(32)


class TenantService:
    """
    Service for tenant management operations.

    Handles business logic, validation, and event emission
    for organization, team, membership, and invitation operations.
    """

    def __init__(
        self,
        org_repo: IOrganizationRepository,
        team_repo: ITeamRepository,
        membership_repo: IMembershipRepository,
        invitation_repo: IInvitationRepository,
        event_bus: Optional[EventBus] = None,
    ):
        """Initialize the service with dependencies."""
        self.org_repo = org_repo
        self.team_repo = team_repo
        self.membership_repo = membership_repo
        self.invitation_repo = invitation_repo
        self.event_bus = event_bus

    def _publish_event(self, event: Any) -> None:
        """Publish an event to the event bus."""
        if self.event_bus:
            self.event_bus.publish(event)
        else:
            publish_event(event)

    async def _require_membership(
        self,
        user_id: str,
        org_id: str,
        minimum_role: Optional[MembershipRole] = None,
    ) -> Membership:
        """
        Require that a user has membership in an organization.

        Args:
            user_id: User ID
            org_id: Organization ID
            minimum_role: Minimum required role (optional)

        Returns:
            User's membership

        Raises:
            AuthorizationError: If user is not a member or lacks required role
        """
        membership = await self.membership_repo.get_by_user_and_org(user_id, org_id)
        if not membership:
            raise AuthorizationError(
                message="You are not a member of this organization",
                resource="Organization",
            )

        if minimum_role and not membership.role_enum.is_at_least(minimum_role):
            raise AuthorizationError(
                message=f"This action requires at least {minimum_role.value} role",
                required_permission=minimum_role.value,
                resource="Organization",
            )

        return membership

    async def _generate_unique_slug(self, base_slug: str) -> str:
        """Generate a unique slug, appending numbers if necessary."""
        slug = base_slug
        counter = 1

        while await self.org_repo.slug_exists(slug):
            slug = f"{base_slug}-{counter}"
            counter += 1
            if counter > 100:
                # Fallback to UUID suffix
                slug = f"{base_slug}-{str(uuid4())[:8]}"
                break

        return slug

    # ============== Organization Methods ==============

    async def create_organization(
        self,
        owner_id: str,
        org_data: OrganizationCreate,
    ) -> Organization:
        """
        Create a new organization.

        Also creates a default team and owner membership.
        """
        # Generate slug if not provided
        slug = org_data.slug or generate_slug(org_data.name)
        slug = await self._generate_unique_slug(slug)

        # Create organization
        organization = Organization(
            id=str(uuid4()),
            name=org_data.name,
            slug=slug,
            logo_url=org_data.logo_url,
            settings={},
            subscription_tier=org_data.subscription_tier.value,
            is_personal=org_data.is_personal,
            owner_id=owner_id,
        )

        organization = await self.org_repo.create(organization)

        # Create default team
        default_team = Team(
            id=str(uuid4()),
            org_id=organization.id,
            name="General",
            description="Default team",
            is_default=True,
            created_by_id=owner_id,
        )
        await self.team_repo.create(default_team)

        # Create owner membership
        membership = Membership(
            id=str(uuid4()),
            user_id=owner_id,
            org_id=organization.id,
            team_id=default_team.id,
            role=MembershipRole.OWNER.value,
            invited_by_id=None,
        )
        await self.membership_repo.create(membership)

        # Emit event
        self._publish_event(
            OrganizationCreated(
                org_id=organization.id,
                user_id=owner_id,
                name=organization.name,
                slug=organization.slug,
                is_personal=organization.is_personal,
                subscription_tier=organization.subscription_tier,
            )
        )

        return organization

    async def create_personal_organization(
        self,
        user_id: str,
        user_email: str,
    ) -> Organization:
        """Create a personal organization for a new user."""
        # Generate a personal org name from email
        name = user_email.split('@')[0]

        org_data = OrganizationCreate(
            name=f"{name}'s Workspace",
            is_personal=True,
            subscription_tier=SubscriptionTier.FREE,
        )

        return await self.create_organization(user_id, org_data)

    async def get_organization(
        self,
        org_id: str,
        user_id: Optional[str] = None,
    ) -> Organization:
        """Get organization by ID."""
        organization = await self.org_repo.get_by_id(org_id)
        if not organization:
            raise NotFoundError("Organization", org_id)

        # Check membership if user_id provided
        if user_id:
            await self._require_membership(user_id, org_id)

        return organization

    async def get_organization_by_slug(
        self,
        slug: str,
        user_id: Optional[str] = None,
    ) -> Organization:
        """Get organization by slug."""
        organization = await self.org_repo.get_by_slug(slug)
        if not organization:
            raise NotFoundError("Organization", slug, message=f"Organization with slug '{slug}' not found")

        # Check membership if user_id provided
        if user_id:
            await self._require_membership(user_id, organization.id)

        return organization

    async def update_organization(
        self,
        org_id: str,
        org_data: OrganizationUpdate,
        user_id: str,
    ) -> Organization:
        """Update organization information."""
        organization = await self.org_repo.get_by_id(org_id)
        if not organization:
            raise NotFoundError("Organization", org_id)

        # Require admin role
        await self._require_membership(user_id, org_id, MembershipRole.ADMIN)

        # Track changes
        changed_fields = []
        old_values = {}
        new_values = {}

        update_data = org_data.model_dump(exclude_unset=True)

        for field, value in update_data.items():
            current_value = getattr(organization, field, None)
            if current_value != value:
                old_values[field] = current_value
                setattr(organization, field, value)
                new_values[field] = value
                changed_fields.append(field)

        if changed_fields:
            organization = await self.org_repo.update(organization)

            self._publish_event(
                OrganizationUpdated(
                    org_id=organization.id,
                    user_id=user_id,
                    changed_fields=changed_fields,
                    old_values=old_values,
                    new_values=new_values,
                )
            )

        return organization

    async def delete_organization(
        self,
        org_id: str,
        user_id: str,
    ) -> Organization:
        """Soft delete an organization."""
        organization = await self.org_repo.get_by_id(org_id)
        if not organization:
            raise NotFoundError("Organization", org_id)

        # Require owner role
        await self._require_membership(user_id, org_id, MembershipRole.OWNER)

        organization = await self.org_repo.soft_delete(organization, user_id)

        self._publish_event(
            OrganizationDeleted(
                org_id=organization.id,
                user_id=user_id,
                name=organization.name,
                slug=organization.slug,
                deleted_by=user_id,
            )
        )

        return organization

    async def list_user_organizations(
        self,
        user_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Organization], int]:
        """List organizations for a user."""
        return await self.org_repo.list_by_user_id(user_id, pagination)

    # ============== Team Methods ==============

    async def create_team(
        self,
        org_id: str,
        team_data: TeamCreate,
        user_id: str,
    ) -> Team:
        """Create a new team."""
        organization = await self.org_repo.get_by_id(org_id)
        if not organization:
            raise NotFoundError("Organization", org_id)

        # Cannot create teams in personal orgs
        if organization.is_personal:
            raise BadRequestError("Cannot create teams in a personal organization")

        # Require admin role
        await self._require_membership(user_id, org_id, MembershipRole.ADMIN)

        # Check for duplicate name
        if await self.team_repo.name_exists_in_org(org_id, team_data.name):
            raise ConflictError(
                message=f"Team with name '{team_data.name}' already exists in this organization",
                resource="Team",
                conflict_field="name",
            )

        team = Team(
            id=str(uuid4()),
            org_id=org_id,
            name=team_data.name,
            description=team_data.description,
            is_default=False,
            created_by_id=user_id,
        )

        team = await self.team_repo.create(team)

        self._publish_event(
            TeamCreated(
                org_id=org_id,
                user_id=user_id,
                team_id=team.id,
                name=team.name,
                is_default=False,
            )
        )

        return team

    async def get_team(
        self,
        org_id: str,
        team_id: str,
        user_id: str,
    ) -> Team:
        """Get team by ID."""
        # Verify membership
        await self._require_membership(user_id, org_id)

        team = await self.team_repo.get_by_id(team_id)
        if not team or team.org_id != org_id:
            raise NotFoundError("Team", team_id)

        return team

    async def update_team(
        self,
        org_id: str,
        team_id: str,
        team_data: TeamUpdate,
        user_id: str,
    ) -> Team:
        """Update team information."""
        # Require admin role
        await self._require_membership(user_id, org_id, MembershipRole.ADMIN)

        team = await self.team_repo.get_by_id(team_id)
        if not team or team.org_id != org_id:
            raise NotFoundError("Team", team_id)

        # Check for duplicate name if name is being changed
        if team_data.name and team_data.name != team.name:
            if await self.team_repo.name_exists_in_org(org_id, team_data.name, exclude_id=team_id):
                raise ConflictError(
                    message=f"Team with name '{team_data.name}' already exists",
                    resource="Team",
                    conflict_field="name",
                )

        # Track changes
        changed_fields = []
        old_values = {}
        new_values = {}

        update_data = team_data.model_dump(exclude_unset=True)

        for field, value in update_data.items():
            current_value = getattr(team, field, None)
            if current_value != value:
                old_values[field] = current_value
                setattr(team, field, value)
                new_values[field] = value
                changed_fields.append(field)

        if changed_fields:
            team = await self.team_repo.update(team)

            self._publish_event(
                TeamUpdated(
                    org_id=org_id,
                    user_id=user_id,
                    team_id=team.id,
                    changed_fields=changed_fields,
                    old_values=old_values,
                    new_values=new_values,
                )
            )

        return team

    async def delete_team(
        self,
        org_id: str,
        team_id: str,
        user_id: str,
    ) -> None:
        """Delete a team."""
        # Require admin role
        await self._require_membership(user_id, org_id, MembershipRole.ADMIN)

        team = await self.team_repo.get_by_id(team_id)
        if not team or team.org_id != org_id:
            raise NotFoundError("Team", team_id)

        # Cannot delete default team
        if team.is_default:
            raise BadRequestError("Cannot delete the default team")

        # Get default team to reassign members
        default_team = await self.team_repo.get_default_team(org_id)
        if not default_team:
            raise BadRequestError("Default team not found")

        # Reassign members to default team
        members_reassigned = await self.membership_repo.reassign_team_members(
            team_id, default_team.id
        )

        team_name = team.name
        await self.team_repo.delete(team)

        self._publish_event(
            TeamDeleted(
                org_id=org_id,
                user_id=user_id,
                team_id=team_id,
                name=team_name,
                members_reassigned=members_reassigned,
            )
        )

    async def list_teams(
        self,
        org_id: str,
        user_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Team], int]:
        """List teams in an organization."""
        # Verify membership
        await self._require_membership(user_id, org_id)

        return await self.team_repo.list_by_org_id(org_id, pagination)

    # ============== Membership Methods ==============

    async def add_member(
        self,
        org_id: str,
        member_data: MembershipCreate,
        added_by_id: str,
    ) -> Membership:
        """Add a member to an organization."""
        organization = await self.org_repo.get_by_id(org_id)
        if not organization:
            raise NotFoundError("Organization", org_id)

        # Cannot add members to personal orgs
        if organization.is_personal:
            raise BadRequestError("Cannot add members to a personal organization")

        # Require admin role
        await self._require_membership(added_by_id, org_id, MembershipRole.ADMIN)

        # Check if user is already a member
        if await self.membership_repo.exists(member_data.user_id, org_id):
            raise ConflictError(
                message="User is already a member of this organization",
                resource="Membership",
                conflict_field="user_id",
            )

        # Get default team if no team specified
        team_id = member_data.team_id
        if not team_id:
            default_team = await self.team_repo.get_default_team(org_id)
            if default_team:
                team_id = default_team.id

        membership = Membership(
            id=str(uuid4()),
            user_id=member_data.user_id,
            org_id=org_id,
            team_id=team_id,
            role=member_data.role.value,
            invited_by_id=added_by_id,
        )

        membership = await self.membership_repo.create(membership)

        self._publish_event(
            MemberAdded(
                org_id=org_id,
                user_id=added_by_id,
                member_user_id=member_data.user_id,
                role=membership.role,
                invited_by=added_by_id,
                via_invitation=False,
            )
        )

        return membership

    async def remove_member(
        self,
        org_id: str,
        member_user_id: str,
        removed_by_id: str,
    ) -> None:
        """Remove a member from an organization."""
        organization = await self.org_repo.get_by_id(org_id)
        if not organization:
            raise NotFoundError("Organization", org_id)

        membership = await self.membership_repo.get_by_user_and_org(member_user_id, org_id)
        if not membership:
            raise NotFoundError("Membership", member_user_id)

        # Cannot remove owner
        if membership.role == MembershipRole.OWNER.value:
            raise BadRequestError("Cannot remove the organization owner. Transfer ownership first.")

        # Check permissions
        if member_user_id != removed_by_id:
            # Require admin role to remove others
            await self._require_membership(removed_by_id, org_id, MembershipRole.ADMIN)
        # Anyone can remove themselves (except owner, handled above)

        await self.membership_repo.delete(membership)

        self._publish_event(
            MemberRemoved(
                org_id=org_id,
                user_id=removed_by_id,
                member_user_id=member_user_id,
                removed_by=removed_by_id,
            )
        )

    async def update_member_role(
        self,
        org_id: str,
        member_user_id: str,
        member_data: MembershipUpdate,
        updated_by_id: str,
    ) -> Membership:
        """Update a member's role."""
        organization = await self.org_repo.get_by_id(org_id)
        if not organization:
            raise NotFoundError("Organization", org_id)

        membership = await self.membership_repo.get_by_user_and_org(member_user_id, org_id)
        if not membership:
            raise NotFoundError("Membership", member_user_id)

        # Require owner role to change roles
        await self._require_membership(updated_by_id, org_id, MembershipRole.OWNER)

        # Cannot change own role
        if member_user_id == updated_by_id:
            raise BadRequestError("Cannot change your own role")

        old_role = membership.role
        new_role = member_data.role

        if new_role:
            new_role_value = new_role.value

            # If promoting to owner, it's an ownership transfer
            if new_role == MembershipRole.OWNER:
                return await self._transfer_ownership_internal(
                    org_id, member_user_id, updated_by_id, membership
                )

            # Check if this would leave no owners (shouldn't happen since we're not demoting owner to non-owner)
            if old_role == MembershipRole.OWNER.value and new_role_value != MembershipRole.OWNER.value:
                owner_count = await self.membership_repo.count_by_role(org_id, MembershipRole.OWNER.value)
                if owner_count <= 1:
                    raise BadRequestError("Cannot demote the last owner")

            membership.role = new_role_value

        # Update team if specified
        if member_data.team_id:
            # Verify team exists in this org
            team = await self.team_repo.get_by_id(member_data.team_id)
            if not team or team.org_id != org_id:
                raise NotFoundError("Team", member_data.team_id)
            membership.team_id = member_data.team_id

        membership = await self.membership_repo.update(membership)

        if new_role and old_role != membership.role:
            self._publish_event(
                MemberRoleChanged(
                    org_id=org_id,
                    user_id=updated_by_id,
                    member_user_id=member_user_id,
                    old_role=old_role,
                    new_role=membership.role,
                    changed_by=updated_by_id,
                )
            )

        return membership

    async def list_members(
        self,
        org_id: str,
        user_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Membership], int]:
        """List members in an organization."""
        # Verify membership
        await self._require_membership(user_id, org_id)

        return await self.membership_repo.list_by_org_id(org_id, pagination)

    async def get_user_membership(
        self,
        user_id: str,
        org_id: str,
    ) -> Optional[Membership]:
        """Get a user's membership in an organization."""
        return await self.membership_repo.get_by_user_and_org(user_id, org_id)

    # ============== Invitation Methods ==============

    async def send_invitation(
        self,
        org_id: str,
        invitation_data: InvitationCreate,
        invited_by_id: str,
    ) -> Invitation:
        """Send an invitation."""
        organization = await self.org_repo.get_by_id(org_id)
        if not organization:
            raise NotFoundError("Organization", org_id)

        # Cannot invite to personal orgs
        if organization.is_personal:
            raise BadRequestError("Cannot send invitations to a personal organization")

        # Require admin role
        await self._require_membership(invited_by_id, org_id, MembershipRole.ADMIN)

        email = invitation_data.email.lower()

        # Check if user is already a member (would need to look up user by email)
        # This is simplified - in production you'd query the users table
        existing_invitation = await self.invitation_repo.get_by_email_and_org(email, org_id)
        if existing_invitation:
            raise ConflictError(
                message=f"An invitation has already been sent to {email}",
                resource="Invitation",
                conflict_field="email",
            )

        # Generate unique token
        token = generate_invitation_token()
        while await self.invitation_repo.token_exists(token):
            token = generate_invitation_token()

        invitation = Invitation(
            id=str(uuid4()),
            org_id=org_id,
            email=email,
            role=invitation_data.role.value,
            token=token,
            expires_at=Invitation.default_expiry(),
            invited_by_id=invited_by_id,
        )

        invitation = await self.invitation_repo.create(invitation)

        self._publish_event(
            InvitationSent(
                org_id=org_id,
                user_id=invited_by_id,
                invitation_id=invitation.id,
                email=email,
                role=invitation.role,
                invited_by=invited_by_id,
                expires_at=invitation.expires_at.isoformat() if invitation.expires_at else None,
            )
        )

        return invitation

    async def get_invitation_by_token(self, token: str) -> Invitation:
        """Get invitation by token."""
        invitation = await self.invitation_repo.get_by_token(token)
        if not invitation:
            raise NotFoundError("Invitation", token, message="Invalid invitation token")
        return invitation

    async def accept_invitation(
        self,
        token: str,
        user_id: str,
        user_email: str,
    ) -> Membership:
        """Accept an invitation."""
        invitation = await self.invitation_repo.get_by_token(token)
        if not invitation:
            raise NotFoundError("Invitation", token, message="Invalid invitation token")

        # Check if expired
        if invitation.is_expired:
            raise BadRequestError("This invitation has expired")

        # Check if already accepted
        if invitation.is_accepted:
            raise BadRequestError("This invitation has already been accepted")

        # Verify email matches (case-insensitive)
        if invitation.email.lower() != user_email.lower():
            raise AuthorizationError(
                message="This invitation was sent to a different email address"
            )

        # Check if already a member
        if await self.membership_repo.exists(user_id, invitation.org_id):
            raise ConflictError(
                message="You are already a member of this organization",
                resource="Membership",
            )

        # Get default team
        default_team = await self.team_repo.get_default_team(invitation.org_id)
        team_id = default_team.id if default_team else None

        # Create membership
        membership = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=invitation.org_id,
            team_id=team_id,
            role=invitation.role,
            invited_by_id=invitation.invited_by_id,
        )

        membership = await self.membership_repo.create(membership)

        # Mark invitation as accepted
        await self.invitation_repo.mark_accepted(invitation)

        self._publish_event(
            InvitationAccepted(
                org_id=invitation.org_id,
                user_id=user_id,
                invitation_id=invitation.id,
                email=invitation.email,
                accepted_by_user_id=user_id,
                role=membership.role,
            )
        )

        self._publish_event(
            MemberAdded(
                org_id=invitation.org_id,
                user_id=user_id,
                member_user_id=user_id,
                role=membership.role,
                invited_by=invitation.invited_by_id,
                via_invitation=True,
            )
        )

        return membership

    async def cancel_invitation(
        self,
        org_id: str,
        invitation_id: str,
        cancelled_by_id: str,
    ) -> None:
        """Cancel an invitation."""
        # Require admin role
        await self._require_membership(cancelled_by_id, org_id, MembershipRole.ADMIN)

        invitation = await self.invitation_repo.get_by_id(invitation_id)
        if not invitation or invitation.org_id != org_id:
            raise NotFoundError("Invitation", invitation_id)

        if invitation.is_accepted:
            raise BadRequestError("Cannot cancel an already accepted invitation")

        email = invitation.email
        await self.invitation_repo.delete(invitation)

        self._publish_event(
            InvitationCancelled(
                org_id=org_id,
                user_id=cancelled_by_id,
                invitation_id=invitation_id,
                email=email,
                cancelled_by=cancelled_by_id,
            )
        )

    async def list_invitations(
        self,
        org_id: str,
        user_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Invitation], int]:
        """List pending invitations."""
        # Require admin role to view invitations
        await self._require_membership(user_id, org_id, MembershipRole.ADMIN)

        return await self.invitation_repo.list_pending_by_org(org_id, pagination)

    # ============== Ownership Transfer ==============

    async def transfer_ownership(
        self,
        org_id: str,
        new_owner_id: str,
        current_owner_id: str,
    ) -> Organization:
        """Transfer organization ownership."""
        organization = await self.org_repo.get_by_id(org_id)
        if not organization:
            raise NotFoundError("Organization", org_id)

        # Verify current user is owner
        current_membership = await self._require_membership(
            current_owner_id, org_id, MembershipRole.OWNER
        )

        # Verify new owner is a member
        new_owner_membership = await self.membership_repo.get_by_user_and_org(new_owner_id, org_id)
        if not new_owner_membership:
            raise NotFoundError("Membership", new_owner_id, message="New owner must be a member of the organization")

        return await self._transfer_ownership_internal(
            org_id, new_owner_id, current_owner_id, new_owner_membership
        )

    async def _transfer_ownership_internal(
        self,
        org_id: str,
        new_owner_id: str,
        current_owner_id: str,
        new_owner_membership: Membership,
    ) -> Membership:
        """Internal method to perform ownership transfer."""
        # Get current owner's membership
        current_membership = await self.membership_repo.get_by_user_and_org(current_owner_id, org_id)

        # Demote current owner to admin
        if current_membership:
            current_membership.role = MembershipRole.ADMIN.value
            await self.membership_repo.update(current_membership)

        # Promote new owner
        new_owner_membership.role = MembershipRole.OWNER.value
        new_owner_membership = await self.membership_repo.update(new_owner_membership)

        # Update organization owner_id
        organization = await self.org_repo.get_by_id(org_id)
        if organization:
            organization.owner_id = new_owner_id
            await self.org_repo.update(organization)

        self._publish_event(
            OwnershipTransferred(
                org_id=org_id,
                user_id=current_owner_id,
                old_owner_id=current_owner_id,
                new_owner_id=new_owner_id,
                transferred_by=current_owner_id,
            )
        )

        return new_owner_membership
