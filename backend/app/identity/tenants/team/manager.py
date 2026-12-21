"""
Team manager for handling team-specific business logic.

Provides higher-level operations for team management including
creation, updates, and member assignment.
"""

from typing import Any, Dict, List, Optional, Protocol, Tuple
from uuid import uuid4
import re

from app.identity.tenants.models import Team
from app.identity.tenants.repository import ITeamRepository
from app.platform.utils.pagination import PaginationParams


class ITeamManager(Protocol):
    """Protocol defining the team manager interface."""

    async def create(
        self,
        org_id: str,
        name: str,
        created_by_id: str,
        description: Optional[str] = None,
        is_default: bool = False,
    ) -> Team:
        """Create a new team."""
        ...

    async def get_by_id(self, team_id: str) -> Optional[Team]:
        """Get team by ID."""
        ...

    async def update(
        self, team_id: str, updates: Dict[str, Any]
    ) -> Optional[Team]:
        """Update team fields."""
        ...

    async def delete(self, team_id: str) -> bool:
        """Delete a team."""
        ...

    async def list_by_org(
        self, org_id: str, pagination: PaginationParams
    ) -> Tuple[List[Team], int]:
        """List teams in an organization."""
        ...


def validate_team_name(name: str) -> Tuple[bool, Optional[str]]:
    """
    Validate a team name.

    Args:
        name: The name to validate

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not name:
        return False, "Team name is required"

    if len(name) < 2:
        return False, "Team name must be at least 2 characters"

    if len(name) > 50:
        return False, "Team name cannot exceed 50 characters"

    # Check for valid characters
    if not re.match(r"^[\w\s\-'&.]+$", name):
        return False, "Team name contains invalid characters"

    return True, None


class TeamManager:
    """
    Manager for team operations.

    Provides business logic for creating, updating, and managing
    teams within organizations.
    """

    # Reserved team names
    RESERVED_NAMES = frozenset(
        {
            "general",
            "default",
            "everyone",
            "all",
            "admin",
            "admins",
            "owner",
            "owners",
        }
    )

    def __init__(self, repository: ITeamRepository):
        """
        Initialize the manager.

        Args:
            repository: Team repository for data access
        """
        self.repository = repository

    async def create(
        self,
        org_id: str,
        name: str,
        created_by_id: str,
        description: Optional[str] = None,
        is_default: bool = False,
    ) -> Team:
        """
        Create a new team.

        Args:
            org_id: Organization ID
            name: Team name
            created_by_id: ID of the user creating the team
            description: Optional team description
            is_default: Whether this is the default team

        Returns:
            The created team

        Raises:
            ValueError: If validation fails
        """
        # Validate name
        is_valid, error = validate_team_name(name)
        if not is_valid:
            raise ValueError(error)

        # Check reserved names (only for non-default teams)
        if not is_default and name.lower() in self.RESERVED_NAMES:
            raise ValueError(f"The team name '{name}' is reserved")

        # Check for duplicate name in organization
        if await self.repository.name_exists_in_org(org_id, name):
            raise ValueError(f"A team with name '{name}' already exists in this organization")

        team = Team(
            id=str(uuid4()),
            org_id=org_id,
            name=name,
            description=description,
            is_default=is_default,
            created_by_id=created_by_id,
        )

        return await self.repository.create(team)

    async def get_by_id(self, team_id: str) -> Optional[Team]:
        """Get team by ID."""
        return await self.repository.get_by_id(team_id)

    async def get_default_team(self, org_id: str) -> Optional[Team]:
        """Get the default team for an organization."""
        return await self.repository.get_default_team(org_id)

    async def update(
        self, team_id: str, updates: Dict[str, Any]
    ) -> Optional[Team]:
        """
        Update team fields.

        Args:
            team_id: Team ID
            updates: Dictionary of fields to update

        Returns:
            Updated team or None if not found

        Raises:
            ValueError: If validation fails
        """
        team = await self.repository.get_by_id(team_id)
        if not team:
            return None

        # Validate name if being updated
        if "name" in updates:
            is_valid, error = validate_team_name(updates["name"])
            if not is_valid:
                raise ValueError(error)

            # Check reserved names (only for non-default teams)
            if not team.is_default and updates["name"].lower() in self.RESERVED_NAMES:
                raise ValueError(f"The team name '{updates['name']}' is reserved")

            # Check for duplicate name
            if await self.repository.name_exists_in_org(
                team.org_id, updates["name"], exclude_id=team_id
            ):
                raise ValueError(f"A team with name '{updates['name']}' already exists")

        # Cannot change is_default
        if "is_default" in updates:
            raise ValueError("Cannot change the is_default status of a team")

        # Apply updates
        for field, value in updates.items():
            if hasattr(team, field) and field not in ("id", "org_id", "is_default"):
                setattr(team, field, value)

        return await self.repository.update(team)

    async def delete(self, team_id: str) -> bool:
        """
        Delete a team.

        Args:
            team_id: Team ID

        Returns:
            True if deleted, False if not found

        Raises:
            ValueError: If trying to delete the default team
        """
        team = await self.repository.get_by_id(team_id)
        if not team:
            return False

        if team.is_default:
            raise ValueError("Cannot delete the default team")

        await self.repository.delete(team)
        return True

    async def list_by_org(
        self, org_id: str, pagination: PaginationParams
    ) -> Tuple[List[Team], int]:
        """
        List teams in an organization.

        Args:
            org_id: Organization ID
            pagination: Pagination parameters

        Returns:
            Tuple of (teams, total_count)
        """
        return await self.repository.list_by_org_id(org_id, pagination)

    async def get_team_count(self, org_id: str) -> int:
        """
        Get the number of teams in an organization.

        Args:
            org_id: Organization ID

        Returns:
            Number of teams
        """
        return await self.repository.count_by_org(org_id)

    async def get_member_count(self, team_id: str) -> int:
        """
        Get the number of members in a team.

        Args:
            team_id: Team ID

        Returns:
            Number of members
        """
        return await self.repository.count_members(team_id)

    async def check_name_available(
        self, org_id: str, name: str, exclude_id: Optional[str] = None
    ) -> bool:
        """
        Check if a team name is available in an organization.

        Args:
            org_id: Organization ID
            name: Name to check
            exclude_id: Optional team ID to exclude from check

        Returns:
            True if available, False otherwise
        """
        if name.lower() in self.RESERVED_NAMES:
            return False
        return not await self.repository.name_exists_in_org(org_id, name, exclude_id)
