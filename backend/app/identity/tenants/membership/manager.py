"""
Membership manager for handling membership-specific business logic.

Provides higher-level operations for membership management including
adding, removing, and updating member roles.
"""

from typing import List, Optional, Protocol, Tuple
from uuid import uuid4

from app.identity.tenants.models import Membership, MembershipRole
from app.identity.tenants.repository import IMembershipRepository
from app.platform.utils.pagination import PaginationParams


class IMembershipManager(Protocol):
    """Protocol defining the membership manager interface."""

    async def add_member(
        self,
        user_id: str,
        org_id: str,
        role: MembershipRole,
        team_id: Optional[str] = None,
        invited_by_id: Optional[str] = None,
    ) -> Membership:
        """Add a member to an organization."""
        ...

    async def remove_member(
        self, user_id: str, org_id: str
    ) -> bool:
        """Remove a member from an organization."""
        ...

    async def update_role(
        self, user_id: str, org_id: str, new_role: MembershipRole
    ) -> Optional[Membership]:
        """Update a member's role."""
        ...

    async def get_membership(
        self, user_id: str, org_id: str
    ) -> Optional[Membership]:
        """Get a user's membership in an organization."""
        ...

    async def list_by_org(
        self, org_id: str, pagination: PaginationParams
    ) -> Tuple[List[Membership], int]:
        """List memberships in an organization."""
        ...


class MembershipManager:
    """
    Manager for membership operations.

    Provides business logic for managing organization memberships
    including role validation and permission checks.
    """

    def __init__(self, repository: IMembershipRepository):
        """
        Initialize the manager.

        Args:
            repository: Membership repository for data access
        """
        self.repository = repository

    async def add_member(
        self,
        user_id: str,
        org_id: str,
        role: MembershipRole,
        team_id: Optional[str] = None,
        invited_by_id: Optional[str] = None,
    ) -> Membership:
        """
        Add a member to an organization.

        Args:
            user_id: User ID to add
            org_id: Organization ID
            role: Member role
            team_id: Optional team ID
            invited_by_id: ID of the user who invited this member

        Returns:
            The created membership

        Raises:
            ValueError: If user is already a member
        """
        # Check if already a member
        if await self.repository.exists(user_id, org_id):
            raise ValueError("User is already a member of this organization")

        membership = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=org_id,
            team_id=team_id,
            role=role.value,
            invited_by_id=invited_by_id,
        )

        return await self.repository.create(membership)

    async def remove_member(
        self, user_id: str, org_id: str
    ) -> bool:
        """
        Remove a member from an organization.

        Args:
            user_id: User ID to remove
            org_id: Organization ID

        Returns:
            True if removed, False if not found

        Raises:
            ValueError: If trying to remove the owner
        """
        membership = await self.repository.get_by_user_and_org(user_id, org_id)
        if not membership:
            return False

        if membership.role == MembershipRole.OWNER.value:
            raise ValueError("Cannot remove the organization owner")

        await self.repository.delete(membership)
        return True

    async def update_role(
        self, user_id: str, org_id: str, new_role: MembershipRole
    ) -> Optional[Membership]:
        """
        Update a member's role.

        Args:
            user_id: User ID
            org_id: Organization ID
            new_role: New role to assign

        Returns:
            Updated membership or None if not found

        Raises:
            ValueError: If trying to demote the last owner
        """
        membership = await self.repository.get_by_user_and_org(user_id, org_id)
        if not membership:
            return None

        old_role = membership.role

        # Prevent demoting the last owner
        if old_role == MembershipRole.OWNER.value and new_role != MembershipRole.OWNER:
            owner_count = await self.repository.count_by_role(
                org_id, MembershipRole.OWNER.value
            )
            if owner_count <= 1:
                raise ValueError("Cannot demote the last owner")

        membership.role = new_role.value
        return await self.repository.update(membership)

    async def update_team(
        self, user_id: str, org_id: str, new_team_id: str
    ) -> Optional[Membership]:
        """
        Update a member's team assignment.

        Args:
            user_id: User ID
            org_id: Organization ID
            new_team_id: New team ID

        Returns:
            Updated membership or None if not found
        """
        membership = await self.repository.get_by_user_and_org(user_id, org_id)
        if not membership:
            return None

        membership.team_id = new_team_id
        return await self.repository.update(membership)

    async def get_membership(
        self, user_id: str, org_id: str
    ) -> Optional[Membership]:
        """Get a user's membership in an organization."""
        return await self.repository.get_by_user_and_org(user_id, org_id)

    async def get_by_id(self, membership_id: str) -> Optional[Membership]:
        """Get a membership by ID."""
        return await self.repository.get_by_id(membership_id)

    async def list_by_org(
        self, org_id: str, pagination: PaginationParams
    ) -> Tuple[List[Membership], int]:
        """
        List memberships in an organization.

        Args:
            org_id: Organization ID
            pagination: Pagination parameters

        Returns:
            Tuple of (memberships, total_count)
        """
        return await self.repository.list_by_org_id(org_id, pagination)

    async def list_by_user(
        self, user_id: str, pagination: PaginationParams
    ) -> Tuple[List[Membership], int]:
        """
        List memberships for a user.

        Args:
            user_id: User ID
            pagination: Pagination parameters

        Returns:
            Tuple of (memberships, total_count)
        """
        return await self.repository.list_by_user_id(user_id, pagination)

    async def list_by_team(
        self, team_id: str, pagination: PaginationParams
    ) -> Tuple[List[Membership], int]:
        """
        List memberships for a team.

        Args:
            team_id: Team ID
            pagination: Pagination parameters

        Returns:
            Tuple of (memberships, total_count)
        """
        return await self.repository.list_by_team_id(team_id, pagination)

    async def count_by_org(self, org_id: str) -> int:
        """Count members in an organization."""
        return await self.repository.count_by_org(org_id)

    async def count_by_role(self, org_id: str, role: MembershipRole) -> int:
        """Count members with a specific role in an organization."""
        return await self.repository.count_by_role(org_id, role.value)

    async def get_owners(self, org_id: str) -> List[Membership]:
        """Get all owners of an organization."""
        return await self.repository.get_by_role(org_id, MembershipRole.OWNER.value)

    async def get_admins(self, org_id: str) -> List[Membership]:
        """Get all admins of an organization."""
        return await self.repository.get_by_role(org_id, MembershipRole.ADMIN.value)

    async def is_member(self, user_id: str, org_id: str) -> bool:
        """Check if a user is a member of an organization."""
        return await self.repository.exists(user_id, org_id)

    async def is_owner(self, user_id: str, org_id: str) -> bool:
        """Check if a user is an owner of an organization."""
        membership = await self.repository.get_by_user_and_org(user_id, org_id)
        return membership is not None and membership.role == MembershipRole.OWNER.value

    async def is_admin_or_owner(self, user_id: str, org_id: str) -> bool:
        """Check if a user is an admin or owner of an organization."""
        membership = await self.repository.get_by_user_and_org(user_id, org_id)
        if not membership:
            return False
        return membership.role in (MembershipRole.OWNER.value, MembershipRole.ADMIN.value)

    async def reassign_team_members(
        self, from_team_id: str, to_team_id: str
    ) -> int:
        """
        Reassign all members from one team to another.

        Args:
            from_team_id: Source team ID
            to_team_id: Destination team ID

        Returns:
            Number of members reassigned
        """
        return await self.repository.reassign_team_members(from_team_id, to_team_id)
