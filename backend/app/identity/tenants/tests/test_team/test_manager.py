"""
Tests for team manager module.
"""

import pytest
from unittest.mock import AsyncMock, Mock

from app.identity.tenants.team.manager import (
    TeamManager,
    validate_team_name,
)
from app.identity.tenants.models import Team


class TestValidateTeamName:
    """Tests for validate_team_name function."""

    def test_valid_name(self):
        """Test valid team name."""
        is_valid, error = validate_team_name("Engineering")
        assert is_valid is True
        assert error is None

    def test_empty_name_invalid(self):
        """Test that empty name is invalid."""
        is_valid, error = validate_team_name("")
        assert is_valid is False
        assert "required" in error.lower()

    def test_too_short_name_invalid(self):
        """Test that single character name is invalid."""
        is_valid, error = validate_team_name("A")
        assert is_valid is False
        assert "2 characters" in error.lower()

    def test_too_long_name_invalid(self):
        """Test that name over 50 chars is invalid."""
        is_valid, error = validate_team_name("A" * 51)
        assert is_valid is False
        assert "50 characters" in error.lower()

    def test_valid_with_spaces(self):
        """Test valid name with spaces."""
        is_valid, error = validate_team_name("Backend Team")
        assert is_valid is True

    def test_valid_with_hyphens(self):
        """Test valid name with hyphens."""
        is_valid, error = validate_team_name("Front-End")
        assert is_valid is True

    def test_invalid_special_chars(self):
        """Test invalid name with disallowed characters."""
        is_valid, error = validate_team_name("Team@123")
        assert is_valid is False


class TestTeamManager:
    """Tests for TeamManager class."""

    @pytest.fixture
    def mock_repository(self):
        """Create mock repository."""
        repo = Mock()
        repo.create = AsyncMock()
        repo.get_by_id = AsyncMock()
        repo.get_default_team = AsyncMock()
        repo.update = AsyncMock()
        repo.delete = AsyncMock()
        repo.list_by_org_id = AsyncMock()
        repo.name_exists_in_org = AsyncMock(return_value=False)
        repo.count_by_org = AsyncMock(return_value=5)
        repo.count_members = AsyncMock(return_value=10)
        return repo

    @pytest.fixture
    def manager(self, mock_repository):
        """Create manager with mock repository."""
        return TeamManager(repository=mock_repository)

    @pytest.mark.asyncio
    async def test_create_team(self, manager, mock_repository):
        """Test creating a team."""
        mock_team = Mock(spec=Team)
        mock_repository.create.return_value = mock_team

        result = await manager.create(
            org_id="org-123",
            name="Engineering",
            created_by_id="user-123",
        )

        assert result == mock_team
        mock_repository.create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_create_with_description(self, manager, mock_repository):
        """Test creating team with description."""
        mock_team = Mock(spec=Team)
        mock_repository.create.return_value = mock_team

        await manager.create(
            org_id="org-123",
            name="Engineering",
            created_by_id="user-123",
            description="The engineering team",
        )

        created_team = mock_repository.create.call_args[0][0]
        assert created_team.description == "The engineering team"

    @pytest.mark.asyncio
    async def test_create_rejects_reserved_name(self, manager):
        """Test that reserved names are rejected."""
        with pytest.raises(ValueError) as exc_info:
            await manager.create(
                org_id="org-123",
                name="admin",
                created_by_id="user-123",
            )
        assert "reserved" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_create_allows_reserved_name_for_default(self, manager, mock_repository):
        """Test that reserved names are allowed for default teams."""
        mock_team = Mock(spec=Team)
        mock_repository.create.return_value = mock_team

        await manager.create(
            org_id="org-123",
            name="general",
            created_by_id="user-123",
            is_default=True,
        )

        mock_repository.create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_create_rejects_duplicate_name(self, manager, mock_repository):
        """Test that duplicate names are rejected."""
        mock_repository.name_exists_in_org.return_value = True

        with pytest.raises(ValueError) as exc_info:
            await manager.create(
                org_id="org-123",
                name="Engineering",
                created_by_id="user-123",
            )
        assert "already exists" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_create_rejects_invalid_name(self, manager):
        """Test that invalid names are rejected."""
        with pytest.raises(ValueError):
            await manager.create(
                org_id="org-123",
                name="A",  # Too short
                created_by_id="user-123",
            )

    @pytest.mark.asyncio
    async def test_get_by_id(self, manager, mock_repository):
        """Test getting team by ID."""
        mock_team = Mock(spec=Team)
        mock_repository.get_by_id.return_value = mock_team

        result = await manager.get_by_id("team-123")

        assert result == mock_team
        mock_repository.get_by_id.assert_awaited_once_with("team-123")

    @pytest.mark.asyncio
    async def test_get_default_team(self, manager, mock_repository):
        """Test getting default team."""
        mock_team = Mock(spec=Team)
        mock_repository.get_default_team.return_value = mock_team

        result = await manager.get_default_team("org-123")

        assert result == mock_team
        mock_repository.get_default_team.assert_awaited_once_with("org-123")

    @pytest.mark.asyncio
    async def test_update_team(self, manager, mock_repository):
        """Test updating team."""
        mock_team = Mock(spec=Team)
        mock_team.org_id = "org-123"
        mock_team.is_default = False
        mock_repository.get_by_id.return_value = mock_team
        mock_repository.update.return_value = mock_team

        result = await manager.update("team-123", {"name": "New Name"})

        assert result == mock_team
        assert mock_team.name == "New Name"
        mock_repository.update.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_update_not_found(self, manager, mock_repository):
        """Test updating non-existent team."""
        mock_repository.get_by_id.return_value = None

        result = await manager.update("team-123", {"name": "New Name"})

        assert result is None

    @pytest.mark.asyncio
    async def test_update_cannot_change_is_default(self, manager, mock_repository):
        """Test that is_default cannot be changed."""
        mock_team = Mock(spec=Team)
        mock_team.is_default = False
        mock_repository.get_by_id.return_value = mock_team

        with pytest.raises(ValueError) as exc_info:
            await manager.update("team-123", {"is_default": True})

        assert "is_default" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_delete_team(self, manager, mock_repository):
        """Test deleting team."""
        mock_team = Mock(spec=Team)
        mock_team.is_default = False
        mock_repository.get_by_id.return_value = mock_team

        result = await manager.delete("team-123")

        assert result is True
        mock_repository.delete.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_delete_not_found(self, manager, mock_repository):
        """Test deleting non-existent team."""
        mock_repository.get_by_id.return_value = None

        result = await manager.delete("team-123")

        assert result is False

    @pytest.mark.asyncio
    async def test_delete_cannot_delete_default(self, manager, mock_repository):
        """Test that default team cannot be deleted."""
        mock_team = Mock(spec=Team)
        mock_team.is_default = True
        mock_repository.get_by_id.return_value = mock_team

        with pytest.raises(ValueError) as exc_info:
            await manager.delete("team-123")

        assert "default team" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_list_by_org(self, manager, mock_repository):
        """Test listing teams by organization."""
        from app.platform.utils.pagination import PaginationParams

        mock_teams = [Mock(spec=Team), Mock(spec=Team)]
        mock_repository.list_by_org_id.return_value = (mock_teams, 2)

        pagination = PaginationParams(page=1, per_page=20)
        teams, total = await manager.list_by_org("org-123", pagination)

        assert teams == mock_teams
        assert total == 2

    @pytest.mark.asyncio
    async def test_get_team_count(self, manager, mock_repository):
        """Test getting team count."""
        result = await manager.get_team_count("org-123")

        assert result == 5
        mock_repository.count_by_org.assert_awaited_once_with("org-123")

    @pytest.mark.asyncio
    async def test_get_member_count(self, manager, mock_repository):
        """Test getting member count."""
        result = await manager.get_member_count("team-123")

        assert result == 10
        mock_repository.count_members.assert_awaited_once_with("team-123")

    @pytest.mark.asyncio
    async def test_check_name_available(self, manager, mock_repository):
        """Test checking name availability."""
        mock_repository.name_exists_in_org.return_value = False

        result = await manager.check_name_available("org-123", "New Team")

        assert result is True

    @pytest.mark.asyncio
    async def test_check_reserved_name_unavailable(self, manager):
        """Test that reserved names are unavailable."""
        result = await manager.check_name_available("org-123", "admin")

        assert result is False
