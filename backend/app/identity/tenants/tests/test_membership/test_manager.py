"""
Tests for membership manager module.
"""

import pytest
from unittest.mock import AsyncMock, Mock

from app.identity.tenants.membership.manager import MembershipManager
from app.identity.tenants.models import Membership, MembershipRole


class TestMembershipManager:
    """Tests for MembershipManager class."""

    @pytest.fixture
    def mock_repository(self):
        """Create mock repository."""
        repo = Mock()
        repo.create = AsyncMock()
        repo.get_by_id = AsyncMock()
        repo.get_by_user_and_org = AsyncMock()
        repo.update = AsyncMock()
        repo.delete = AsyncMock()
        repo.exists = AsyncMock(return_value=False)
        repo.list_by_org_id = AsyncMock()
        repo.list_by_user_id = AsyncMock()
        repo.list_by_team_id = AsyncMock()
        repo.count_by_org = AsyncMock(return_value=10)
        repo.count_by_role = AsyncMock(return_value=2)
        repo.get_by_role = AsyncMock(return_value=[])
        repo.reassign_team_members = AsyncMock(return_value=5)
        return repo

    @pytest.fixture
    def manager(self, mock_repository):
        """Create manager with mock repository."""
        return MembershipManager(repository=mock_repository)

    @pytest.mark.asyncio
    async def test_add_member(self, manager, mock_repository):
        """Test adding a member."""
        mock_membership = Mock(spec=Membership)
        mock_repository.create.return_value = mock_membership

        result = await manager.add_member(
            user_id="user-123",
            org_id="org-123",
            role=MembershipRole.MEMBER,
        )

        assert result == mock_membership
        mock_repository.create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_add_member_with_team(self, manager, mock_repository):
        """Test adding member with team assignment."""
        mock_membership = Mock(spec=Membership)
        mock_repository.create.return_value = mock_membership

        await manager.add_member(
            user_id="user-123",
            org_id="org-123",
            role=MembershipRole.MEMBER,
            team_id="team-123",
        )

        created = mock_repository.create.call_args[0][0]
        assert created.team_id == "team-123"

    @pytest.mark.asyncio
    async def test_add_member_rejects_duplicate(self, manager, mock_repository):
        """Test that duplicate membership is rejected."""
        mock_repository.exists.return_value = True

        with pytest.raises(ValueError) as exc_info:
            await manager.add_member(
                user_id="user-123",
                org_id="org-123",
                role=MembershipRole.MEMBER,
            )

        assert "already a member" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_remove_member(self, manager, mock_repository):
        """Test removing a member."""
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.MEMBER.value
        mock_repository.get_by_user_and_org.return_value = mock_membership

        result = await manager.remove_member("user-123", "org-123")

        assert result is True
        mock_repository.delete.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_remove_member_not_found(self, manager, mock_repository):
        """Test removing non-existent member."""
        mock_repository.get_by_user_and_org.return_value = None

        result = await manager.remove_member("user-123", "org-123")

        assert result is False

    @pytest.mark.asyncio
    async def test_remove_member_rejects_owner(self, manager, mock_repository):
        """Test that owner cannot be removed."""
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.OWNER.value
        mock_repository.get_by_user_and_org.return_value = mock_membership

        with pytest.raises(ValueError) as exc_info:
            await manager.remove_member("user-123", "org-123")

        assert "owner" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_update_role(self, manager, mock_repository):
        """Test updating member role."""
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.MEMBER.value
        mock_repository.get_by_user_and_org.return_value = mock_membership
        mock_repository.update.return_value = mock_membership

        result = await manager.update_role(
            "user-123", "org-123", MembershipRole.ADMIN
        )

        assert result == mock_membership
        assert mock_membership.role == MembershipRole.ADMIN.value

    @pytest.mark.asyncio
    async def test_update_role_not_found(self, manager, mock_repository):
        """Test updating non-existent membership."""
        mock_repository.get_by_user_and_org.return_value = None

        result = await manager.update_role(
            "user-123", "org-123", MembershipRole.ADMIN
        )

        assert result is None

    @pytest.mark.asyncio
    async def test_update_role_prevents_demoting_last_owner(
        self, manager, mock_repository
    ):
        """Test that last owner cannot be demoted."""
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.OWNER.value
        mock_repository.get_by_user_and_org.return_value = mock_membership
        mock_repository.count_by_role.return_value = 1  # Only 1 owner

        with pytest.raises(ValueError) as exc_info:
            await manager.update_role(
                "user-123", "org-123", MembershipRole.ADMIN
            )

        assert "last owner" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_update_team(self, manager, mock_repository):
        """Test updating member team."""
        mock_membership = Mock(spec=Membership)
        mock_repository.get_by_user_and_org.return_value = mock_membership
        mock_repository.update.return_value = mock_membership

        result = await manager.update_team("user-123", "org-123", "team-456")

        assert result == mock_membership
        assert mock_membership.team_id == "team-456"

    @pytest.mark.asyncio
    async def test_get_membership(self, manager, mock_repository):
        """Test getting membership."""
        mock_membership = Mock(spec=Membership)
        mock_repository.get_by_user_and_org.return_value = mock_membership

        result = await manager.get_membership("user-123", "org-123")

        assert result == mock_membership

    @pytest.mark.asyncio
    async def test_is_member(self, manager, mock_repository):
        """Test checking membership."""
        mock_repository.exists.return_value = True

        result = await manager.is_member("user-123", "org-123")

        assert result is True

    @pytest.mark.asyncio
    async def test_is_owner(self, manager, mock_repository):
        """Test checking owner status."""
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.OWNER.value
        mock_repository.get_by_user_and_org.return_value = mock_membership

        result = await manager.is_owner("user-123", "org-123")

        assert result is True

    @pytest.mark.asyncio
    async def test_is_owner_false_for_admin(self, manager, mock_repository):
        """Test that admin is not owner."""
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.ADMIN.value
        mock_repository.get_by_user_and_org.return_value = mock_membership

        result = await manager.is_owner("user-123", "org-123")

        assert result is False

    @pytest.mark.asyncio
    async def test_is_admin_or_owner(self, manager, mock_repository):
        """Test checking admin or owner status."""
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.ADMIN.value
        mock_repository.get_by_user_and_org.return_value = mock_membership

        result = await manager.is_admin_or_owner("user-123", "org-123")

        assert result is True

    @pytest.mark.asyncio
    async def test_is_admin_or_owner_false_for_member(
        self, manager, mock_repository
    ):
        """Test that member is not admin or owner."""
        mock_membership = Mock(spec=Membership)
        mock_membership.role = MembershipRole.MEMBER.value
        mock_repository.get_by_user_and_org.return_value = mock_membership

        result = await manager.is_admin_or_owner("user-123", "org-123")

        assert result is False

    @pytest.mark.asyncio
    async def test_reassign_team_members(self, manager, mock_repository):
        """Test reassigning team members."""
        result = await manager.reassign_team_members("team-1", "team-2")

        assert result == 5
        mock_repository.reassign_team_members.assert_awaited_once_with(
            "team-1", "team-2"
        )

    @pytest.mark.asyncio
    async def test_count_by_org(self, manager):
        """Test counting members by org."""
        result = await manager.count_by_org("org-123")

        assert result == 10

    @pytest.mark.asyncio
    async def test_count_by_role(self, manager):
        """Test counting members by role."""
        result = await manager.count_by_role("org-123", MembershipRole.ADMIN)

        assert result == 2
