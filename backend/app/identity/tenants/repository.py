"""
Repository layer for the tenants module.

Provides data access abstractions for Organization, Team, Membership,
and Invitation models. All database operations are encapsulated here
for clean separation of concerns.
"""

from typing import Optional, List, Tuple, Protocol
from datetime import datetime, timezone

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from sqlalchemy import select, update, delete, or_, and_, func

from app.identity.tenants.models import (
    Organization,
    Team,
    Membership,
    Invitation,
    MembershipRole,
)
from app.platform.utils.pagination import PaginationParams


# ============== Organization Repository ==============


class IOrganizationRepository(Protocol):
    """Protocol defining the organization repository interface."""

    async def create(self, organization: Organization) -> Organization:
        """Create a new organization."""
        ...

    async def get_by_id(
        self,
        org_id: str,
        include_deleted: bool = False,
    ) -> Optional[Organization]:
        """Get organization by ID."""
        ...

    async def get_by_slug(
        self,
        slug: str,
        include_deleted: bool = False,
    ) -> Optional[Organization]:
        """Get organization by slug."""
        ...

    async def update(self, organization: Organization) -> Organization:
        """Update an existing organization."""
        ...

    async def soft_delete(
        self,
        organization: Organization,
        deleted_by_id: Optional[str] = None,
    ) -> Organization:
        """Soft delete an organization."""
        ...

    async def list_by_user_id(
        self,
        user_id: str,
        pagination: PaginationParams,
        include_deleted: bool = False,
    ) -> Tuple[List[Organization], int]:
        """List organizations for a user."""
        ...

    async def count_members(self, org_id: str) -> int:
        """Count members in an organization."""
        ...

    async def slug_exists(self, slug: str, exclude_id: Optional[str] = None) -> bool:
        """Check if a slug already exists."""
        ...


class OrganizationRepository:
    """
    Repository for Organization model operations.

    Handles all database interactions for organizations with proper
    filtering for soft-deleted records.
    """

    def __init__(self, db: AsyncSession):
        """Initialize the repository."""
        self.db = db

    async def create(self, organization: Organization) -> Organization:
        """Create a new organization."""
        self.db.add(organization)
        await self.db.flush()
        await self.db.refresh(organization)
        return organization

    async def get_by_id(
        self,
        org_id: str,
        include_deleted: bool = False,
    ) -> Optional[Organization]:
        """Get organization by ID."""
        stmt = select(Organization).where(Organization.id == org_id)
        if not include_deleted:
            stmt = stmt.where(Organization.is_deleted == False)  # noqa: E712
        result = await self.db.execute(stmt)
        return result.scalars().first()

    async def get_by_slug(
        self,
        slug: str,
        include_deleted: bool = False,
    ) -> Optional[Organization]:
        """Get organization by slug (case-insensitive)."""
        stmt = select(Organization).where(Organization.slug.ilike(slug))
        if not include_deleted:
            stmt = stmt.where(Organization.is_deleted == False)  # noqa: E712
        result = await self.db.execute(stmt)
        return result.scalars().first()

    async def update(self, organization: Organization) -> Organization:
        """Update an existing organization."""
        await self.db.flush()
        await self.db.refresh(organization)
        return organization

    async def soft_delete(
        self,
        organization: Organization,
        deleted_by_id: Optional[str] = None,
    ) -> Organization:
        """Soft delete an organization."""
        organization.soft_delete(deleted_by_id)
        await self.db.flush()
        await self.db.refresh(organization)
        return organization

    async def list_by_user_id(
        self,
        user_id: str,
        pagination: PaginationParams,
        include_deleted: bool = False,
    ) -> Tuple[List[Organization], int]:
        """List organizations that a user is a member of."""
        # Base filter
        stmt = (
            select(Organization)
            .join(Membership, Membership.org_id == Organization.id)
            .where(Membership.user_id == user_id)
        )

        if not include_deleted:
            stmt = stmt.where(Organization.is_deleted == False)  # noqa: E712

        # Get total count
        count_result = await self.db.execute(
            select(func.count()).select_from(stmt.subquery())
        )
        total = count_result.scalar() or 0

        # Apply pagination
        result = await self.db.execute(
            stmt
            .order_by(Organization.created_at.desc())
            .offset(pagination.offset)
            .limit(pagination.limit)
        )
        organizations = result.scalars().all()

        return list(organizations), total

    async def count_members(self, org_id: str) -> int:
        """Count members in an organization."""
        result = await self.db.execute(
            select(func.count())
            .select_from(Membership)
            .where(Membership.org_id == org_id)
        )
        return result.scalar() or 0

    async def slug_exists(self, slug: str, exclude_id: Optional[str] = None) -> bool:
        """Check if a slug already exists."""
        stmt = (
            select(func.count())
            .select_from(Organization)
            .where(Organization.slug.ilike(slug))
            .where(Organization.is_deleted == False)  # noqa: E712
        )
        if exclude_id:
            stmt = stmt.where(Organization.id != exclude_id)
        result = await self.db.execute(stmt)
        return (result.scalar() or 0) > 0


# ============== Team Repository ==============


class ITeamRepository(Protocol):
    """Protocol defining the team repository interface."""

    async def create(self, team: Team) -> Team:
        """Create a new team."""
        ...

    async def get_by_id(self, team_id: str) -> Optional[Team]:
        """Get team by ID."""
        ...

    async def get_default_team(self, org_id: str) -> Optional[Team]:
        """Get the default team for an organization."""
        ...

    async def list_by_org_id(
        self,
        org_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Team], int]:
        """List teams in an organization."""
        ...

    async def update(self, team: Team) -> Team:
        """Update a team."""
        ...

    async def delete(self, team: Team) -> bool:
        """Delete a team."""
        ...

    async def name_exists_in_org(
        self,
        org_id: str,
        name: str,
        exclude_id: Optional[str] = None,
    ) -> bool:
        """Check if team name exists in organization."""
        ...

    async def count_members(self, team_id: str) -> int:
        """Count members in a team."""
        ...


class TeamRepository:
    """Repository for Team model operations."""

    def __init__(self, db: AsyncSession):
        """Initialize the repository."""
        self.db = db

    async def create(self, team: Team) -> Team:
        """Create a new team."""
        self.db.add(team)
        await self.db.flush()
        await self.db.refresh(team)
        return team

    async def get_by_id(self, team_id: str) -> Optional[Team]:
        """Get team by ID."""
        result = await self.db.execute(
            select(Team).where(Team.id == team_id)
        )
        return result.scalars().first()

    async def get_default_team(self, org_id: str) -> Optional[Team]:
        """Get the default team for an organization."""
        result = await self.db.execute(
            select(Team)
            .where(Team.org_id == org_id)
            .where(Team.is_default == True)  # noqa: E712
        )
        return result.scalars().first()

    async def list_by_org_id(
        self,
        org_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Team], int]:
        """List teams in an organization."""
        base_stmt = select(Team).where(Team.org_id == org_id)

        # Get total count
        count_result = await self.db.execute(
            select(func.count()).select_from(base_stmt.subquery())
        )
        total = count_result.scalar() or 0

        # Apply pagination
        result = await self.db.execute(
            base_stmt
            .order_by(Team.is_default.desc(), Team.created_at.desc())
            .offset(pagination.offset)
            .limit(pagination.limit)
        )
        teams = result.scalars().all()

        return list(teams), total

    async def update(self, team: Team) -> Team:
        """Update a team."""
        await self.db.flush()
        await self.db.refresh(team)
        return team

    async def delete(self, team: Team) -> bool:
        """Delete a team (hard delete)."""
        await self.db.delete(team)
        await self.db.flush()
        return True

    async def name_exists_in_org(
        self,
        org_id: str,
        name: str,
        exclude_id: Optional[str] = None,
    ) -> bool:
        """Check if team name exists in organization."""
        stmt = (
            select(func.count())
            .select_from(Team)
            .where(Team.org_id == org_id)
            .where(Team.name.ilike(name))
        )
        if exclude_id:
            stmt = stmt.where(Team.id != exclude_id)
        result = await self.db.execute(stmt)
        return (result.scalar() or 0) > 0

    async def count_members(self, team_id: str) -> int:
        """Count members in a team."""
        result = await self.db.execute(
            select(func.count())
            .select_from(Membership)
            .where(Membership.team_id == team_id)
        )
        return result.scalar() or 0


# ============== Membership Repository ==============


class IMembershipRepository(Protocol):
    """Protocol defining the membership repository interface."""

    async def create(self, membership: Membership) -> Membership:
        """Create a new membership."""
        ...

    async def get_by_id(self, membership_id: str) -> Optional[Membership]:
        """Get membership by ID."""
        ...

    async def get_by_user_and_org(
        self,
        user_id: str,
        org_id: str,
    ) -> Optional[Membership]:
        """Get membership by user and organization."""
        ...

    async def list_by_org_id(
        self,
        org_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Membership], int]:
        """List memberships in an organization."""
        ...

    async def list_by_user_id(
        self,
        user_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Membership], int]:
        """List memberships for a user."""
        ...

    async def update(self, membership: Membership) -> Membership:
        """Update a membership."""
        ...

    async def delete(self, membership: Membership) -> bool:
        """Delete a membership."""
        ...

    async def count_by_role(self, org_id: str, role: str) -> int:
        """Count memberships by role in an organization."""
        ...

    async def exists(self, user_id: str, org_id: str) -> bool:
        """Check if a membership exists."""
        ...


class MembershipRepository:
    """Repository for Membership model operations."""

    def __init__(self, db: AsyncSession):
        """Initialize the repository."""
        self.db = db

    async def create(self, membership: Membership) -> Membership:
        """Create a new membership."""
        self.db.add(membership)
        await self.db.flush()
        await self.db.refresh(membership)
        return membership

    async def get_by_id(self, membership_id: str) -> Optional[Membership]:
        """Get membership by ID."""
        result = await self.db.execute(
            select(Membership).where(Membership.id == membership_id)
        )
        return result.scalars().first()

    async def get_by_user_and_org(
        self,
        user_id: str,
        org_id: str,
    ) -> Optional[Membership]:
        """Get membership by user and organization."""
        result = await self.db.execute(
            select(Membership)
            .where(Membership.user_id == user_id)
            .where(Membership.org_id == org_id)
        )
        return result.scalars().first()

    async def list_by_org_id(
        self,
        org_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Membership], int]:
        """List memberships in an organization."""
        base_stmt = select(Membership).where(Membership.org_id == org_id)

        # Get total count
        count_result = await self.db.execute(
            select(func.count()).select_from(base_stmt.subquery())
        )
        total = count_result.scalar() or 0

        # Apply pagination with eager loading of user relationship
        result = await self.db.execute(
            base_stmt
            .options(selectinload(Membership.user))
            .order_by(Membership.joined_at.desc())
            .offset(pagination.offset)
            .limit(pagination.limit)
        )
        memberships = result.scalars().all()

        return list(memberships), total

    async def list_by_user_id(
        self,
        user_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Membership], int]:
        """List memberships for a user."""
        base_stmt = select(Membership).where(Membership.user_id == user_id)

        # Get total count
        count_result = await self.db.execute(
            select(func.count()).select_from(base_stmt.subquery())
        )
        total = count_result.scalar() or 0

        # Apply pagination
        result = await self.db.execute(
            base_stmt
            .order_by(Membership.created_at.desc())
            .offset(pagination.offset)
            .limit(pagination.limit)
        )
        memberships = result.scalars().all()

        return list(memberships), total

    async def update(self, membership: Membership) -> Membership:
        """Update a membership."""
        await self.db.flush()
        await self.db.refresh(membership)
        return membership

    async def delete(self, membership: Membership) -> bool:
        """Delete a membership."""
        await self.db.delete(membership)
        await self.db.flush()
        return True

    async def count_by_role(self, org_id: str, role: str) -> int:
        """Count memberships by role in an organization."""
        result = await self.db.execute(
            select(func.count())
            .select_from(Membership)
            .where(Membership.org_id == org_id)
            .where(Membership.role == role)
        )
        return result.scalar() or 0

    async def exists(self, user_id: str, org_id: str) -> bool:
        """Check if a membership exists."""
        result = await self.db.execute(
            select(func.count())
            .select_from(Membership)
            .where(Membership.user_id == user_id)
            .where(Membership.org_id == org_id)
        )
        return (result.scalar() or 0) > 0

    async def reassign_team_members(
        self,
        from_team_id: str,
        to_team_id: str,
    ) -> int:
        """Reassign all members from one team to another."""
        result = await self.db.execute(
            update(Membership)
            .where(Membership.team_id == from_team_id)
            .values(team_id=to_team_id)
        )
        await self.db.flush()
        return result.rowcount


# ============== Invitation Repository ==============


class IInvitationRepository(Protocol):
    """Protocol defining the invitation repository interface."""

    async def create(self, invitation: Invitation) -> Invitation:
        """Create a new invitation."""
        ...

    async def get_by_id(self, invitation_id: str) -> Optional[Invitation]:
        """Get invitation by ID."""
        ...

    async def get_by_token(self, token: str) -> Optional[Invitation]:
        """Get invitation by token."""
        ...

    async def get_by_email_and_org(
        self,
        email: str,
        org_id: str,
    ) -> Optional[Invitation]:
        """Get pending invitation by email and organization."""
        ...

    async def list_pending_by_org(
        self,
        org_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Invitation], int]:
        """List pending invitations for an organization."""
        ...

    async def mark_accepted(self, invitation: Invitation) -> Invitation:
        """Mark an invitation as accepted."""
        ...

    async def delete(self, invitation: Invitation) -> bool:
        """Delete an invitation."""
        ...

    async def delete_expired(self, org_id: Optional[str] = None) -> int:
        """Delete expired invitations."""
        ...

    async def token_exists(self, token: str) -> bool:
        """Check if a token already exists."""
        ...


class InvitationRepository:
    """Repository for Invitation model operations."""

    def __init__(self, db: AsyncSession):
        """Initialize the repository."""
        self.db = db

    async def create(self, invitation: Invitation) -> Invitation:
        """Create a new invitation."""
        self.db.add(invitation)
        await self.db.flush()
        await self.db.refresh(invitation)
        return invitation

    async def get_by_id(self, invitation_id: str) -> Optional[Invitation]:
        """Get invitation by ID."""
        result = await self.db.execute(
            select(Invitation).where(Invitation.id == invitation_id)
        )
        return result.scalars().first()

    async def get_by_token(self, token: str) -> Optional[Invitation]:
        """Get invitation by token."""
        result = await self.db.execute(
            select(Invitation).where(Invitation.token == token)
        )
        return result.scalars().first()

    async def get_by_email_and_org(
        self,
        email: str,
        org_id: str,
    ) -> Optional[Invitation]:
        """Get pending invitation by email and organization."""
        now = datetime.now(timezone.utc)
        result = await self.db.execute(
            select(Invitation)
            .where(Invitation.email.ilike(email))
            .where(Invitation.org_id == org_id)
            .where(Invitation.accepted_at == None)  # noqa: E711
            .where(Invitation.expires_at > now)
        )
        return result.scalars().first()

    async def list_pending_by_org(
        self,
        org_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Invitation], int]:
        """List pending invitations for an organization."""
        now = datetime.now(timezone.utc)
        base_stmt = (
            select(Invitation)
            .where(Invitation.org_id == org_id)
            .where(Invitation.accepted_at == None)  # noqa: E711
            .where(Invitation.expires_at > now)
        )

        # Get total count
        count_result = await self.db.execute(
            select(func.count()).select_from(base_stmt.subquery())
        )
        total = count_result.scalar() or 0

        # Apply pagination
        result = await self.db.execute(
            base_stmt
            .order_by(Invitation.created_at.desc())
            .offset(pagination.offset)
            .limit(pagination.limit)
        )
        invitations = result.scalars().all()

        return list(invitations), total

    async def mark_accepted(self, invitation: Invitation) -> Invitation:
        """Mark an invitation as accepted."""
        invitation.mark_accepted()
        await self.db.flush()
        await self.db.refresh(invitation)
        return invitation

    async def delete(self, invitation: Invitation) -> bool:
        """Delete an invitation."""
        await self.db.delete(invitation)
        await self.db.flush()
        return True

    async def delete_expired(self, org_id: Optional[str] = None) -> int:
        """Delete expired invitations."""
        now = datetime.now(timezone.utc)
        stmt = (
            delete(Invitation)
            .where(Invitation.expires_at <= now)
            .where(Invitation.accepted_at == None)  # noqa: E711
        )
        if org_id:
            stmt = stmt.where(Invitation.org_id == org_id)

        result = await self.db.execute(stmt)
        await self.db.flush()
        return result.rowcount

    async def token_exists(self, token: str) -> bool:
        """Check if a token already exists."""
        result = await self.db.execute(
            select(func.count())
            .select_from(Invitation)
            .where(Invitation.token == token)
        )
        return (result.scalar() or 0) > 0
