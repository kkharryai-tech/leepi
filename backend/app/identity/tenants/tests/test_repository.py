"""
Tests for tenant repositories.

Comprehensive tests for all repository classes in the tenants module.
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4

from sqlalchemy.exc import IntegrityError

from app.identity.tenants.models import (
    Organization,
    Team,
    Membership,
    Invitation,
    MembershipRole,
    SubscriptionTier,
)
from app.identity.tenants.repository import (
    OrganizationRepository,
    TeamRepository,
    MembershipRepository,
    InvitationRepository,
)
from app.platform.utils.pagination import PaginationParams


# ============== Organization Repository Tests ==============


class TestOrganizationRepository:
    """Tests for OrganizationRepository."""

    @pytest.mark.asyncio
    async def test_create_organization(self, db_session):
        """Test creating an organization."""
        repo = OrganizationRepository(db_session)
        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="test-org",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )

        created = await repo.create(org)

        assert created.id == org.id
        assert created.name == "Test Org"
        assert created.slug == "test-org"

    @pytest.mark.asyncio
    async def test_get_by_id(self, db_session):
        """Test getting organization by ID."""
        repo = OrganizationRepository(db_session)
        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="test-org-get",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await repo.create(org)

        found = await repo.get_by_id(org.id)

        assert found is not None
        assert found.id == org.id

    @pytest.mark.asyncio
    async def test_get_by_id_not_found_returns_none(self, db_session):
        """Test getting non-existent organization returns None."""
        repo = OrganizationRepository(db_session)

        found = await repo.get_by_id("non-existent-id")

        assert found is None

    @pytest.mark.asyncio
    async def test_get_by_slug(self, db_session):
        """Test getting organization by slug."""
        repo = OrganizationRepository(db_session)
        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="unique-slug",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await repo.create(org)

        found = await repo.get_by_slug("unique-slug")

        assert found is not None
        assert found.slug == "unique-slug"

    @pytest.mark.asyncio
    async def test_get_by_slug_not_found_returns_none(self, db_session):
        """Test getting non-existent slug returns None."""
        repo = OrganizationRepository(db_session)

        found = await repo.get_by_slug("non-existent-slug")

        assert found is None

    @pytest.mark.asyncio
    async def test_slug_unique_constraint(self, db_session):
        """Test slug uniqueness constraint."""
        repo = OrganizationRepository(db_session)
        org1 = Organization(
            id=str(uuid4()),
            name="Test Org 1",
            slug="duplicate-slug",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await repo.create(org1)

        org2 = Organization(
            id=str(uuid4()),
            name="Test Org 2",
            slug="duplicate-slug",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )

        with pytest.raises(IntegrityError):
            await repo.create(org2)

    @pytest.mark.asyncio
    async def test_list_by_user_id(self, db_session):
        """Test listing organizations for a user."""
        repo = OrganizationRepository(db_session)
        membership_repo = MembershipRepository(db_session)
        user_id = str(uuid4())

        # Create organizations
        org1 = Organization(
            id=str(uuid4()),
            name="Org 1",
            slug="org-1",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        org2 = Organization(
            id=str(uuid4()),
            name="Org 2",
            slug="org-2",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await repo.create(org1)
        await repo.create(org2)

        # Create memberships
        mem1 = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=org1.id,
            role=MembershipRole.OWNER.value,
        )
        mem2 = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=org2.id,
            role=MembershipRole.MEMBER.value,
        )
        await membership_repo.create(mem1)
        await membership_repo.create(mem2)

        pagination = PaginationParams(page=1, per_page=10)
        orgs, total = await repo.list_by_user_id(user_id, pagination)

        assert total == 2
        assert len(orgs) == 2

    @pytest.mark.asyncio
    async def test_list_by_user_id_excludes_deleted(self, db_session):
        """Test listing excludes soft-deleted organizations."""
        repo = OrganizationRepository(db_session)
        membership_repo = MembershipRepository(db_session)
        user_id = str(uuid4())

        org = Organization(
            id=str(uuid4()),
            name="Deleted Org",
            slug="deleted-org",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
            is_deleted=True,
        )
        await repo.create(org)

        mem = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=org.id,
            role=MembershipRole.OWNER.value,
        )
        await membership_repo.create(mem)

        pagination = PaginationParams(page=1, per_page=10)
        orgs, total = await repo.list_by_user_id(user_id, pagination)

        assert total == 0
        assert len(orgs) == 0

    @pytest.mark.asyncio
    async def test_list_by_user_id_pagination(self, db_session):
        """Test pagination in list_by_user_id."""
        repo = OrganizationRepository(db_session)
        membership_repo = MembershipRepository(db_session)
        user_id = str(uuid4())

        # Create 5 organizations
        for i in range(5):
            org = Organization(
                id=str(uuid4()),
                name=f"Org {i}",
                slug=f"org-{i}-{uuid4()}",
                subscription_tier=SubscriptionTier.FREE.value,
                is_personal=False,
            )
            await repo.create(org)
            mem = Membership(
                id=str(uuid4()),
                user_id=user_id,
                org_id=org.id,
                role=MembershipRole.MEMBER.value,
            )
            await membership_repo.create(mem)

        pagination = PaginationParams(page=1, per_page=2)
        orgs, total = await repo.list_by_user_id(user_id, pagination)

        assert total == 5
        assert len(orgs) == 2

    @pytest.mark.asyncio
    async def test_update_organization(self, db_session):
        """Test updating an organization."""
        repo = OrganizationRepository(db_session)
        org = Organization(
            id=str(uuid4()),
            name="Original Name",
            slug="update-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await repo.create(org)

        org.name = "Updated Name"
        updated = await repo.update(org)

        assert updated.name == "Updated Name"

    @pytest.mark.asyncio
    async def test_soft_delete(self, db_session):
        """Test soft deleting an organization."""
        repo = OrganizationRepository(db_session)
        org = Organization(
            id=str(uuid4()),
            name="To Delete",
            slug="soft-delete-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await repo.create(org)

        deleted = await repo.soft_delete(org, "user-123")

        assert deleted.is_deleted is True
        assert deleted.deleted_at is not None

    @pytest.mark.asyncio
    async def test_get_by_id_excludes_deleted(self, db_session):
        """Test get_by_id excludes soft-deleted by default."""
        repo = OrganizationRepository(db_session)
        org = Organization(
            id=str(uuid4()),
            name="Deleted",
            slug="get-deleted-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
            is_deleted=True,
        )
        await repo.create(org)

        found = await repo.get_by_id(org.id)
        assert found is None

        found_with_deleted = await repo.get_by_id(org.id, include_deleted=True)
        assert found_with_deleted is not None

    @pytest.mark.asyncio
    async def test_count_members(self, db_session):
        """Test counting members in an organization."""
        repo = OrganizationRepository(db_session)
        membership_repo = MembershipRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Count Test",
            slug="count-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await repo.create(org)

        # Add 3 members
        for i in range(3):
            mem = Membership(
                id=str(uuid4()),
                user_id=str(uuid4()),
                org_id=org.id,
                role=MembershipRole.MEMBER.value,
            )
            await membership_repo.create(mem)

        count = await repo.count_members(org.id)
        assert count == 3

    @pytest.mark.asyncio
    async def test_slug_exists(self, db_session):
        """Test slug existence check."""
        repo = OrganizationRepository(db_session)
        org = Organization(
            id=str(uuid4()),
            name="Test",
            slug="exists-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await repo.create(org)

        assert await repo.slug_exists("exists-test") is True
        assert await repo.slug_exists("does-not-exist") is False


# ============== Team Repository Tests ==============


class TestTeamRepository:
    """Tests for TeamRepository."""

    @pytest.mark.asyncio
    async def test_create_team(self, db_session):
        """Test creating a team."""
        org_repo = OrganizationRepository(db_session)
        team_repo = TeamRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="team-create-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        team = Team(
            id=str(uuid4()),
            org_id=org.id,
            name="Engineering",
            description="Engineering team",
            is_default=False,
        )
        created = await team_repo.create(team)

        assert created.id == team.id
        assert created.name == "Engineering"

    @pytest.mark.asyncio
    async def test_get_by_id(self, db_session):
        """Test getting team by ID."""
        org_repo = OrganizationRepository(db_session)
        team_repo = TeamRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="team-get-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        team = Team(
            id=str(uuid4()),
            org_id=org.id,
            name="Test Team",
            is_default=False,
        )
        await team_repo.create(team)

        found = await team_repo.get_by_id(team.id)
        assert found is not None
        assert found.id == team.id

    @pytest.mark.asyncio
    async def test_list_by_org_id(self, db_session):
        """Test listing teams by organization."""
        org_repo = OrganizationRepository(db_session)
        team_repo = TeamRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="team-list-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        for i in range(3):
            team = Team(
                id=str(uuid4()),
                org_id=org.id,
                name=f"Team {i}",
                is_default=i == 0,
            )
            await team_repo.create(team)

        pagination = PaginationParams(page=1, per_page=10)
        teams, total = await team_repo.list_by_org_id(org.id, pagination)

        assert total == 3
        assert len(teams) == 3

    @pytest.mark.asyncio
    async def test_get_default_team(self, db_session):
        """Test getting default team for organization."""
        org_repo = OrganizationRepository(db_session)
        team_repo = TeamRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="default-team-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        default_team = Team(
            id=str(uuid4()),
            org_id=org.id,
            name="General",
            is_default=True,
        )
        other_team = Team(
            id=str(uuid4()),
            org_id=org.id,
            name="Other",
            is_default=False,
        )
        await team_repo.create(default_team)
        await team_repo.create(other_team)

        found = await team_repo.get_default_team(org.id)
        assert found is not None
        assert found.is_default is True
        assert found.name == "General"

    @pytest.mark.asyncio
    async def test_update_team(self, db_session):
        """Test updating a team."""
        org_repo = OrganizationRepository(db_session)
        team_repo = TeamRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="team-update-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        team = Team(
            id=str(uuid4()),
            org_id=org.id,
            name="Original",
            is_default=False,
        )
        await team_repo.create(team)

        team.name = "Updated"
        updated = await team_repo.update(team)

        assert updated.name == "Updated"

    @pytest.mark.asyncio
    async def test_delete_team(self, db_session):
        """Test deleting a team."""
        org_repo = OrganizationRepository(db_session)
        team_repo = TeamRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="team-delete-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        team = Team(
            id=str(uuid4()),
            org_id=org.id,
            name="To Delete",
            is_default=False,
        )
        await team_repo.create(team)

        result = await team_repo.delete(team)
        assert result is True

        found = await team_repo.get_by_id(team.id)
        assert found is None

    @pytest.mark.asyncio
    async def test_team_name_unique_per_org(self, db_session):
        """Test team name uniqueness within organization."""
        org_repo = OrganizationRepository(db_session)
        team_repo = TeamRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="team-unique-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        team1 = Team(
            id=str(uuid4()),
            org_id=org.id,
            name="Duplicate",
            is_default=False,
        )
        await team_repo.create(team1)

        team2 = Team(
            id=str(uuid4()),
            org_id=org.id,
            name="Duplicate",
            is_default=False,
        )

        with pytest.raises(IntegrityError):
            await team_repo.create(team2)


# ============== Membership Repository Tests ==============


class TestMembershipRepository:
    """Tests for MembershipRepository."""

    @pytest.mark.asyncio
    async def test_create_membership(self, db_session):
        """Test creating a membership."""
        org_repo = OrganizationRepository(db_session)
        membership_repo = MembershipRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="membership-create-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        membership = Membership(
            id=str(uuid4()),
            user_id=str(uuid4()),
            org_id=org.id,
            role=MembershipRole.MEMBER.value,
        )
        created = await membership_repo.create(membership)

        assert created.id == membership.id
        assert created.role == MembershipRole.MEMBER.value

    @pytest.mark.asyncio
    async def test_get_by_user_and_org(self, db_session):
        """Test getting membership by user and org."""
        org_repo = OrganizationRepository(db_session)
        membership_repo = MembershipRepository(db_session)
        user_id = str(uuid4())

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="membership-get-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        membership = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=org.id,
            role=MembershipRole.OWNER.value,
        )
        await membership_repo.create(membership)

        found = await membership_repo.get_by_user_and_org(user_id, org.id)
        assert found is not None
        assert found.user_id == user_id

    @pytest.mark.asyncio
    async def test_list_by_org_id(self, db_session):
        """Test listing memberships by organization."""
        org_repo = OrganizationRepository(db_session)
        membership_repo = MembershipRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="membership-list-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        for i in range(3):
            membership = Membership(
                id=str(uuid4()),
                user_id=str(uuid4()),
                org_id=org.id,
                role=MembershipRole.MEMBER.value,
            )
            await membership_repo.create(membership)

        pagination = PaginationParams(page=1, per_page=10)
        memberships, total = await membership_repo.list_by_org_id(org.id, pagination)

        assert total == 3
        assert len(memberships) == 3

    @pytest.mark.asyncio
    async def test_list_by_org_id_pagination(self, db_session):
        """Test pagination in list_by_org_id."""
        org_repo = OrganizationRepository(db_session)
        membership_repo = MembershipRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="membership-page-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        for i in range(5):
            membership = Membership(
                id=str(uuid4()),
                user_id=str(uuid4()),
                org_id=org.id,
                role=MembershipRole.MEMBER.value,
            )
            await membership_repo.create(membership)

        pagination = PaginationParams(page=1, per_page=2)
        memberships, total = await membership_repo.list_by_org_id(org.id, pagination)

        assert total == 5
        assert len(memberships) == 2

    @pytest.mark.asyncio
    async def test_list_by_user_id(self, db_session):
        """Test listing memberships by user."""
        org_repo = OrganizationRepository(db_session)
        membership_repo = MembershipRepository(db_session)
        user_id = str(uuid4())

        for i in range(3):
            org = Organization(
                id=str(uuid4()),
                name=f"Org {i}",
                slug=f"user-mem-test-{i}",
                subscription_tier=SubscriptionTier.FREE.value,
                is_personal=False,
            )
            await org_repo.create(org)

            membership = Membership(
                id=str(uuid4()),
                user_id=user_id,
                org_id=org.id,
                role=MembershipRole.MEMBER.value,
            )
            await membership_repo.create(membership)

        pagination = PaginationParams(page=1, per_page=10)
        memberships, total = await membership_repo.list_by_user_id(user_id, pagination)

        assert total == 3
        assert len(memberships) == 3

    @pytest.mark.asyncio
    async def test_update_role(self, db_session):
        """Test updating membership role."""
        org_repo = OrganizationRepository(db_session)
        membership_repo = MembershipRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="role-update-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        membership = Membership(
            id=str(uuid4()),
            user_id=str(uuid4()),
            org_id=org.id,
            role=MembershipRole.MEMBER.value,
        )
        await membership_repo.create(membership)

        membership.role = MembershipRole.ADMIN.value
        updated = await membership_repo.update(membership)

        assert updated.role == MembershipRole.ADMIN.value

    @pytest.mark.asyncio
    async def test_delete_membership(self, db_session):
        """Test deleting a membership."""
        org_repo = OrganizationRepository(db_session)
        membership_repo = MembershipRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="membership-delete-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        membership = Membership(
            id=str(uuid4()),
            user_id=str(uuid4()),
            org_id=org.id,
            role=MembershipRole.MEMBER.value,
        )
        await membership_repo.create(membership)

        result = await membership_repo.delete(membership)
        assert result is True

    @pytest.mark.asyncio
    async def test_count_by_role(self, db_session):
        """Test counting memberships by role."""
        org_repo = OrganizationRepository(db_session)
        membership_repo = MembershipRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="count-role-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        # Create 1 owner, 2 admins, 3 members
        roles = [MembershipRole.OWNER.value] + [MembershipRole.ADMIN.value] * 2 + [MembershipRole.MEMBER.value] * 3
        for role in roles:
            membership = Membership(
                id=str(uuid4()),
                user_id=str(uuid4()),
                org_id=org.id,
                role=role,
            )
            await membership_repo.create(membership)

        assert await membership_repo.count_by_role(org.id, MembershipRole.OWNER.value) == 1
        assert await membership_repo.count_by_role(org.id, MembershipRole.ADMIN.value) == 2
        assert await membership_repo.count_by_role(org.id, MembershipRole.MEMBER.value) == 3

    @pytest.mark.asyncio
    async def test_user_org_unique_constraint(self, db_session):
        """Test user-org uniqueness constraint."""
        org_repo = OrganizationRepository(db_session)
        membership_repo = MembershipRepository(db_session)
        user_id = str(uuid4())

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="unique-constraint-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        membership1 = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=org.id,
            role=MembershipRole.MEMBER.value,
        )
        await membership_repo.create(membership1)

        membership2 = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=org.id,
            role=MembershipRole.ADMIN.value,
        )

        with pytest.raises(IntegrityError):
            await membership_repo.create(membership2)


# ============== Invitation Repository Tests ==============


class TestInvitationRepository:
    """Tests for InvitationRepository."""

    @pytest.mark.asyncio
    async def test_create_invitation(self, db_session):
        """Test creating an invitation."""
        org_repo = OrganizationRepository(db_session)
        invitation_repo = InvitationRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="invitation-create-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        invitation = Invitation(
            id=str(uuid4()),
            org_id=org.id,
            email="test@example.com",
            role=MembershipRole.MEMBER.value,
            token="test-token-123",
            expires_at=Invitation.default_expiry(),
        )
        created = await invitation_repo.create(invitation)

        assert created.id == invitation.id
        assert created.email == "test@example.com"

    @pytest.mark.asyncio
    async def test_get_by_token(self, db_session):
        """Test getting invitation by token."""
        org_repo = OrganizationRepository(db_session)
        invitation_repo = InvitationRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="invitation-token-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        invitation = Invitation(
            id=str(uuid4()),
            org_id=org.id,
            email="test@example.com",
            role=MembershipRole.MEMBER.value,
            token="unique-token-456",
            expires_at=Invitation.default_expiry(),
        )
        await invitation_repo.create(invitation)

        found = await invitation_repo.get_by_token("unique-token-456")
        assert found is not None
        assert found.token == "unique-token-456"

    @pytest.mark.asyncio
    async def test_get_by_email_and_org(self, db_session):
        """Test getting pending invitation by email and org."""
        org_repo = OrganizationRepository(db_session)
        invitation_repo = InvitationRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="invitation-email-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        invitation = Invitation(
            id=str(uuid4()),
            org_id=org.id,
            email="pending@example.com",
            role=MembershipRole.MEMBER.value,
            token="pending-token",
            expires_at=Invitation.default_expiry(),
        )
        await invitation_repo.create(invitation)

        found = await invitation_repo.get_by_email_and_org("pending@example.com", org.id)
        assert found is not None
        assert found.email == "pending@example.com"

    @pytest.mark.asyncio
    async def test_list_pending_by_org(self, db_session):
        """Test listing pending invitations."""
        org_repo = OrganizationRepository(db_session)
        invitation_repo = InvitationRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="invitation-list-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        for i in range(3):
            invitation = Invitation(
                id=str(uuid4()),
                org_id=org.id,
                email=f"user{i}@example.com",
                role=MembershipRole.MEMBER.value,
                token=f"token-{i}",
                expires_at=Invitation.default_expiry(),
            )
            await invitation_repo.create(invitation)

        pagination = PaginationParams(page=1, per_page=10)
        invitations, total = await invitation_repo.list_pending_by_org(org.id, pagination)

        assert total == 3
        assert len(invitations) == 3

    @pytest.mark.asyncio
    async def test_list_excludes_expired(self, db_session):
        """Test list excludes expired invitations."""
        org_repo = OrganizationRepository(db_session)
        invitation_repo = InvitationRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="invitation-expired-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        expired = Invitation(
            id=str(uuid4()),
            org_id=org.id,
            email="expired@example.com",
            role=MembershipRole.MEMBER.value,
            token="expired-token",
            expires_at=datetime.utcnow() - timedelta(days=1),
        )
        await invitation_repo.create(expired)

        pagination = PaginationParams(page=1, per_page=10)
        invitations, total = await invitation_repo.list_pending_by_org(org.id, pagination)

        assert total == 0

    @pytest.mark.asyncio
    async def test_list_excludes_accepted(self, db_session):
        """Test list excludes accepted invitations."""
        org_repo = OrganizationRepository(db_session)
        invitation_repo = InvitationRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="invitation-accepted-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        accepted = Invitation(
            id=str(uuid4()),
            org_id=org.id,
            email="accepted@example.com",
            role=MembershipRole.MEMBER.value,
            token="accepted-token",
            expires_at=Invitation.default_expiry(),
            accepted_at=datetime.utcnow(),
        )
        await invitation_repo.create(accepted)

        pagination = PaginationParams(page=1, per_page=10)
        invitations, total = await invitation_repo.list_pending_by_org(org.id, pagination)

        assert total == 0

    @pytest.mark.asyncio
    async def test_mark_accepted(self, db_session):
        """Test marking invitation as accepted."""
        org_repo = OrganizationRepository(db_session)
        invitation_repo = InvitationRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="invitation-mark-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        invitation = Invitation(
            id=str(uuid4()),
            org_id=org.id,
            email="toaccept@example.com",
            role=MembershipRole.MEMBER.value,
            token="to-accept-token",
            expires_at=Invitation.default_expiry(),
        )
        await invitation_repo.create(invitation)

        updated = await invitation_repo.mark_accepted(invitation)
        assert updated.accepted_at is not None
        assert updated.is_accepted is True

    @pytest.mark.asyncio
    async def test_delete_invitation(self, db_session):
        """Test deleting an invitation."""
        org_repo = OrganizationRepository(db_session)
        invitation_repo = InvitationRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="invitation-delete-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        invitation = Invitation(
            id=str(uuid4()),
            org_id=org.id,
            email="todelete@example.com",
            role=MembershipRole.MEMBER.value,
            token="to-delete-token",
            expires_at=Invitation.default_expiry(),
        )
        await invitation_repo.create(invitation)

        result = await invitation_repo.delete(invitation)
        assert result is True

    @pytest.mark.asyncio
    async def test_token_unique_constraint(self, db_session):
        """Test token uniqueness constraint."""
        org_repo = OrganizationRepository(db_session)
        invitation_repo = InvitationRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="token-unique-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        invitation1 = Invitation(
            id=str(uuid4()),
            org_id=org.id,
            email="user1@example.com",
            role=MembershipRole.MEMBER.value,
            token="duplicate-token",
            expires_at=Invitation.default_expiry(),
        )
        await invitation_repo.create(invitation1)

        invitation2 = Invitation(
            id=str(uuid4()),
            org_id=org.id,
            email="user2@example.com",
            role=MembershipRole.MEMBER.value,
            token="duplicate-token",
            expires_at=Invitation.default_expiry(),
        )

        with pytest.raises(IntegrityError):
            await invitation_repo.create(invitation2)

    @pytest.mark.asyncio
    async def test_get_by_id(self, db_session):
        """Test getting invitation by ID."""
        org_repo = OrganizationRepository(db_session)
        invitation_repo = InvitationRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="invitation-get-id-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        invitation = Invitation(
            id=str(uuid4()),
            org_id=org.id,
            email="getbyid@example.com",
            role=MembershipRole.MEMBER.value,
            token="get-by-id-token",
            expires_at=Invitation.default_expiry(),
        )
        await invitation_repo.create(invitation)

        found = await invitation_repo.get_by_id(invitation.id)
        assert found is not None
        assert found.id == invitation.id

    @pytest.mark.asyncio
    async def test_get_by_id_not_found(self, db_session):
        """Test get_by_id returns None for non-existent ID."""
        invitation_repo = InvitationRepository(db_session)

        found = await invitation_repo.get_by_id("non-existent-id")
        assert found is None

    @pytest.mark.asyncio
    async def test_get_by_token_not_found(self, db_session):
        """Test get_by_token returns None when token doesn't exist."""
        invitation_repo = InvitationRepository(db_session)

        found = await invitation_repo.get_by_token("non-existent-token")
        assert found is None

    @pytest.mark.asyncio
    async def test_org_email_unique_constraint(self, db_session):
        """Test org-email uniqueness constraint prevents duplicate invites."""
        org_repo = OrganizationRepository(db_session)
        invitation_repo = InvitationRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="org-email-unique-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        invitation1 = Invitation(
            id=str(uuid4()),
            org_id=org.id,
            email="duplicate@example.com",
            role=MembershipRole.MEMBER.value,
            token="first-token",
            expires_at=Invitation.default_expiry(),
        )
        await invitation_repo.create(invitation1)

        invitation2 = Invitation(
            id=str(uuid4()),
            org_id=org.id,
            email="duplicate@example.com",
            role=MembershipRole.ADMIN.value,
            token="second-token",
            expires_at=Invitation.default_expiry(),
        )

        with pytest.raises(IntegrityError):
            await invitation_repo.create(invitation2)


# ============== Additional Organization Repository Tests ==============


class TestOrganizationRepositoryAdvanced:
    """Additional tests for OrganizationRepository."""

    @pytest.mark.asyncio
    async def test_restore_soft_deleted_organization(self, db_session):
        """Test restoring a soft-deleted organization."""
        repo = OrganizationRepository(db_session)
        org = Organization(
            id=str(uuid4()),
            name="Restore Test",
            slug="restore-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await repo.create(org)

        # Soft delete
        await repo.soft_delete(org, "user-123")
        assert org.is_deleted is True

        # Restore
        org.restore()
        restored = await repo.update(org)

        assert restored.is_deleted is False
        assert restored.deleted_at is None
        assert restored.deleted_by_id is None

    @pytest.mark.asyncio
    async def test_list_by_user_id_with_include_deleted(self, db_session):
        """Test listing organizations includes deleted when specified."""
        repo = OrganizationRepository(db_session)
        membership_repo = MembershipRepository(db_session)
        user_id = str(uuid4())

        # Create deleted org
        org = Organization(
            id=str(uuid4()),
            name="Deleted Org",
            slug="include-deleted-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
            is_deleted=True,
            deleted_at=datetime.utcnow(),
        )
        await repo.create(org)

        mem = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=org.id,
            role=MembershipRole.OWNER.value,
        )
        await membership_repo.create(mem)

        pagination = PaginationParams(page=1, per_page=10)

        # Without include_deleted
        orgs, total = await repo.list_by_user_id(user_id, pagination)
        assert total == 0

        # With include_deleted
        orgs_with_deleted, total_with_deleted = await repo.list_by_user_id(
            user_id, pagination, include_deleted=True
        )
        assert total_with_deleted == 1

    @pytest.mark.asyncio
    async def test_get_by_slug_excludes_deleted(self, db_session):
        """Test get_by_slug excludes soft-deleted by default."""
        repo = OrganizationRepository(db_session)
        org = Organization(
            id=str(uuid4()),
            name="Deleted Slug Test",
            slug="deleted-slug-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
            is_deleted=True,
        )
        await repo.create(org)

        found = await repo.get_by_slug("deleted-slug-test")
        assert found is None

    @pytest.mark.asyncio
    async def test_update_organization_settings(self, db_session):
        """Test updating organization settings JSON."""
        repo = OrganizationRepository(db_session)
        org = Organization(
            id=str(uuid4()),
            name="Settings Test",
            slug="settings-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
            settings={"theme": "light"},
        )
        await repo.create(org)

        org.settings = {"theme": "dark", "language": "en"}
        updated = await repo.update(org)

        assert updated.settings == {"theme": "dark", "language": "en"}

    @pytest.mark.asyncio
    async def test_update_subscription_tier(self, db_session):
        """Test updating organization subscription tier."""
        repo = OrganizationRepository(db_session)
        org = Organization(
            id=str(uuid4()),
            name="Tier Test",
            slug="tier-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await repo.create(org)

        org.subscription_tier = SubscriptionTier.PRO.value
        updated = await repo.update(org)

        assert updated.subscription_tier == SubscriptionTier.PRO.value


# ============== Additional Team Repository Tests ==============


class TestTeamRepositoryAdvanced:
    """Additional tests for TeamRepository."""

    @pytest.mark.asyncio
    async def test_get_by_id_not_found(self, db_session):
        """Test get_by_id returns None for non-existent team."""
        team_repo = TeamRepository(db_session)

        found = await team_repo.get_by_id("non-existent-team-id")
        assert found is None

    @pytest.mark.asyncio
    async def test_list_by_org_id_pagination(self, db_session):
        """Test pagination in list_by_org_id."""
        org_repo = OrganizationRepository(db_session)
        team_repo = TeamRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="team-pagination-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        # Create 5 teams
        for i in range(5):
            team = Team(
                id=str(uuid4()),
                org_id=org.id,
                name=f"Team {i}",
                is_default=False,
            )
            await team_repo.create(team)

        pagination = PaginationParams(page=1, per_page=2)
        teams, total = await team_repo.list_by_org_id(org.id, pagination)

        assert total == 5
        assert len(teams) == 2

    @pytest.mark.asyncio
    async def test_get_default_team_not_found(self, db_session):
        """Test get_default_team returns None when no default exists."""
        org_repo = OrganizationRepository(db_session)
        team_repo = TeamRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="no-default-team-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        # Create non-default team only
        team = Team(
            id=str(uuid4()),
            org_id=org.id,
            name="Non Default",
            is_default=False,
        )
        await team_repo.create(team)

        found = await team_repo.get_default_team(org.id)
        assert found is None

    @pytest.mark.asyncio
    async def test_update_team_description(self, db_session):
        """Test updating team description."""
        org_repo = OrganizationRepository(db_session)
        team_repo = TeamRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="team-desc-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        team = Team(
            id=str(uuid4()),
            org_id=org.id,
            name="Engineering",
            description="Original description",
            is_default=False,
        )
        await team_repo.create(team)

        team.description = "Updated engineering team description"
        updated = await team_repo.update(team)

        assert updated.description == "Updated engineering team description"


# ============== Additional Membership Repository Tests ==============


class TestMembershipRepositoryAdvanced:
    """Additional tests for MembershipRepository."""

    @pytest.mark.asyncio
    async def test_get_by_user_and_org_not_found(self, db_session):
        """Test get_by_user_and_org returns None when not found."""
        membership_repo = MembershipRepository(db_session)

        found = await membership_repo.get_by_user_and_org("user-123", "org-456")
        assert found is None

    @pytest.mark.asyncio
    async def test_get_by_id(self, db_session):
        """Test getting membership by ID."""
        org_repo = OrganizationRepository(db_session)
        membership_repo = MembershipRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="membership-getid-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        membership = Membership(
            id=str(uuid4()),
            user_id=str(uuid4()),
            org_id=org.id,
            role=MembershipRole.MEMBER.value,
        )
        await membership_repo.create(membership)

        found = await membership_repo.get_by_id(membership.id)
        assert found is not None
        assert found.id == membership.id

    @pytest.mark.asyncio
    async def test_get_by_id_not_found(self, db_session):
        """Test get_by_id returns None for non-existent membership."""
        membership_repo = MembershipRepository(db_session)

        found = await membership_repo.get_by_id("non-existent-id")
        assert found is None

    @pytest.mark.asyncio
    async def test_list_by_user_id_pagination(self, db_session):
        """Test pagination in list_by_user_id."""
        org_repo = OrganizationRepository(db_session)
        membership_repo = MembershipRepository(db_session)
        user_id = str(uuid4())

        # Create 5 organizations with memberships
        for i in range(5):
            org = Organization(
                id=str(uuid4()),
                name=f"Org {i}",
                slug=f"user-pagination-test-{i}",
                subscription_tier=SubscriptionTier.FREE.value,
                is_personal=False,
            )
            await org_repo.create(org)

            membership = Membership(
                id=str(uuid4()),
                user_id=user_id,
                org_id=org.id,
                role=MembershipRole.MEMBER.value,
            )
            await membership_repo.create(membership)

        pagination = PaginationParams(page=1, per_page=2)
        memberships, total = await membership_repo.list_by_user_id(user_id, pagination)

        assert total == 5
        assert len(memberships) == 2

    @pytest.mark.asyncio
    async def test_update_team_assignment(self, db_session):
        """Test updating membership team assignment."""
        org_repo = OrganizationRepository(db_session)
        team_repo = TeamRepository(db_session)
        membership_repo = MembershipRepository(db_session)

        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="team-assign-test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
        )
        await org_repo.create(org)

        team1 = Team(
            id=str(uuid4()),
            org_id=org.id,
            name="Team 1",
            is_default=True,
        )
        team2 = Team(
            id=str(uuid4()),
            org_id=org.id,
            name="Team 2",
            is_default=False,
        )
        await team_repo.create(team1)
        await team_repo.create(team2)

        membership = Membership(
            id=str(uuid4()),
            user_id=str(uuid4()),
            org_id=org.id,
            team_id=team1.id,
            role=MembershipRole.MEMBER.value,
        )
        await membership_repo.create(membership)

        # Move to team2
        membership.team_id = team2.id
        updated = await membership_repo.update(membership)

        assert updated.team_id == team2.id
