"""
Tests for TenantService.

Comprehensive unit tests for the tenant service layer with mocked dependencies.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime, timedelta
from uuid import uuid4

from app.identity.tenants.service import TenantService, generate_slug, generate_invitation_token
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
    OwnershipTransferred,
)
from app.platform.exceptions import (
    NotFoundError,
    ValidationError,
    ConflictError,
    AuthorizationError,
    BadRequestError,
)
from app.platform.utils.pagination import PaginationParams


class TestGenerateSlug:
    """Tests for slug generation utility."""

    def test_basic_slug_generation(self):
        """Test basic slug generation."""
        assert generate_slug("Test Organization") == "test-organization"

    def test_slug_removes_special_chars(self):
        """Test slug removes special characters."""
        assert generate_slug("Test!@#$Organization") == "testorganization"

    def test_slug_replaces_spaces(self):
        """Test slug replaces spaces with hyphens."""
        assert generate_slug("Test   Organization") == "test-organization"

    def test_slug_lowercase(self):
        """Test slug is lowercase."""
        assert generate_slug("TEST ORGANIZATION") == "test-organization"

    def test_slug_removes_consecutive_hyphens(self):
        """Test slug removes consecutive hyphens."""
        assert generate_slug("Test - - Organization") == "test-organization"

    def test_slug_strips_leading_trailing_hyphens(self):
        """Test slug strips leading/trailing hyphens."""
        assert generate_slug("-Test Organization-") == "test-organization"

    def test_slug_max_length(self):
        """Test slug is limited to 50 characters."""
        long_name = "a" * 100
        assert len(generate_slug(long_name)) <= 50


class TestGenerateInvitationToken:
    """Tests for invitation token generation."""

    def test_token_is_generated(self):
        """Test token is generated."""
        token = generate_invitation_token()
        assert token is not None
        assert len(token) > 0

    def test_tokens_are_unique(self):
        """Test generated tokens are unique."""
        tokens = [generate_invitation_token() for _ in range(100)]
        assert len(set(tokens)) == 100


# ============== Organization Service Tests ==============


class TestCreateOrganization:
    """Tests for create_organization method."""

    @pytest.mark.asyncio
    async def test_create_organization_success(
        self,
        tenant_service,
        mock_org_repo,
        mock_team_repo,
        mock_membership_repo,
        mock_event_bus,
    ):
        """Test successful organization creation."""
        user_id = str(uuid4())
        org_data = OrganizationCreate(name="Test Organization")

        mock_org_repo.slug_exists.return_value = False
        mock_org_repo.create.return_value = Organization(
            id=str(uuid4()),
            name="Test Organization",
            slug="test-organization",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
            owner_id=user_id,
            created_at=datetime.utcnow(),
        )
        mock_team_repo.create.return_value = Team(
            id=str(uuid4()),
            org_id=str(uuid4()),
            name="General",
            is_default=True,
            created_at=datetime.utcnow(),
        )
        mock_membership_repo.create.return_value = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=str(uuid4()),
            role=MembershipRole.OWNER.value,
            created_at=datetime.utcnow(),
            joined_at=datetime.utcnow(),
        )

        org = await tenant_service.create_organization(user_id, org_data)

        assert org.name == "Test Organization"
        mock_org_repo.create.assert_called_once()
        mock_team_repo.create.assert_called_once()
        mock_membership_repo.create.assert_called_once()
        mock_event_bus.publish.assert_called()

    @pytest.mark.asyncio
    async def test_create_sets_owner_as_member(
        self,
        tenant_service,
        mock_org_repo,
        mock_team_repo,
        mock_membership_repo,
        mock_event_bus,
    ):
        """Test owner is added as a member."""
        user_id = str(uuid4())
        org_id = str(uuid4())
        team_id = str(uuid4())
        org_data = OrganizationCreate(name="Test")

        mock_org_repo.slug_exists.return_value = False
        mock_org_repo.create.return_value = Organization(
            id=org_id,
            name="Test",
            slug="test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
            owner_id=user_id,
            created_at=datetime.utcnow(),
        )
        mock_team_repo.create.return_value = Team(
            id=team_id,
            org_id=org_id,
            name="General",
            is_default=True,
            created_at=datetime.utcnow(),
        )
        mock_membership_repo.create.return_value = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=org_id,
            role=MembershipRole.OWNER.value,
            team_id=team_id,
            created_at=datetime.utcnow(),
            joined_at=datetime.utcnow(),
        )

        await tenant_service.create_organization(user_id, org_data)

        # Verify membership was created with owner role
        call_args = mock_membership_repo.create.call_args
        membership = call_args[0][0]
        assert membership.role == MembershipRole.OWNER.value
        assert membership.user_id == user_id

    @pytest.mark.asyncio
    async def test_create_creates_default_team(
        self,
        tenant_service,
        mock_org_repo,
        mock_team_repo,
        mock_membership_repo,
        mock_event_bus,
    ):
        """Test default team is created."""
        user_id = str(uuid4())
        org_data = OrganizationCreate(name="Test")

        mock_org_repo.slug_exists.return_value = False
        mock_org_repo.create.return_value = Organization(
            id=str(uuid4()),
            name="Test",
            slug="test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
            created_at=datetime.utcnow(),
        )
        mock_team_repo.create.return_value = Team(
            id=str(uuid4()),
            org_id=str(uuid4()),
            name="General",
            is_default=True,
            created_at=datetime.utcnow(),
        )
        mock_membership_repo.create.return_value = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=str(uuid4()),
            role=MembershipRole.OWNER.value,
            created_at=datetime.utcnow(),
            joined_at=datetime.utcnow(),
        )

        await tenant_service.create_organization(user_id, org_data)

        # Verify team was created
        call_args = mock_team_repo.create.call_args
        team = call_args[0][0]
        assert team.name == "General"
        assert team.is_default is True

    @pytest.mark.asyncio
    async def test_create_generates_unique_slug(
        self,
        tenant_service,
        mock_org_repo,
        mock_team_repo,
        mock_membership_repo,
        mock_event_bus,
    ):
        """Test slug generation with collision handling."""
        user_id = str(uuid4())
        org_data = OrganizationCreate(name="Test")

        # First slug exists, second doesn't
        mock_org_repo.slug_exists.side_effect = [True, False]
        mock_org_repo.create.return_value = Organization(
            id=str(uuid4()),
            name="Test",
            slug="test-1",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
            created_at=datetime.utcnow(),
        )
        mock_team_repo.create.return_value = Team(
            id=str(uuid4()),
            org_id=str(uuid4()),
            name="General",
            is_default=True,
            created_at=datetime.utcnow(),
        )
        mock_membership_repo.create.return_value = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=str(uuid4()),
            role=MembershipRole.OWNER.value,
            created_at=datetime.utcnow(),
            joined_at=datetime.utcnow(),
        )

        await tenant_service.create_organization(user_id, org_data)

        assert mock_org_repo.slug_exists.call_count == 2

    @pytest.mark.asyncio
    async def test_create_emits_organization_created_event(
        self,
        tenant_service,
        mock_org_repo,
        mock_team_repo,
        mock_membership_repo,
        mock_event_bus,
    ):
        """Test OrganizationCreated event is emitted."""
        user_id = str(uuid4())
        org_data = OrganizationCreate(name="Test")

        mock_org_repo.slug_exists.return_value = False
        mock_org_repo.create.return_value = Organization(
            id=str(uuid4()),
            name="Test",
            slug="test",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=False,
            created_at=datetime.utcnow(),
        )
        mock_team_repo.create.return_value = Team(
            id=str(uuid4()),
            org_id=str(uuid4()),
            name="General",
            is_default=True,
            created_at=datetime.utcnow(),
        )
        mock_membership_repo.create.return_value = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=str(uuid4()),
            role=MembershipRole.OWNER.value,
            created_at=datetime.utcnow(),
            joined_at=datetime.utcnow(),
        )

        await tenant_service.create_organization(user_id, org_data)

        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, OrganizationCreated)

    @pytest.mark.asyncio
    async def test_create_personal_org_sets_is_personal_true(
        self,
        tenant_service,
        mock_org_repo,
        mock_team_repo,
        mock_membership_repo,
        mock_event_bus,
    ):
        """Test personal organization flag is set."""
        user_id = str(uuid4())
        org_data = OrganizationCreate(name="Personal", is_personal=True)

        mock_org_repo.slug_exists.return_value = False
        mock_org_repo.create.return_value = Organization(
            id=str(uuid4()),
            name="Personal",
            slug="personal",
            subscription_tier=SubscriptionTier.FREE.value,
            is_personal=True,
            created_at=datetime.utcnow(),
        )
        mock_team_repo.create.return_value = Team(
            id=str(uuid4()),
            org_id=str(uuid4()),
            name="General",
            is_default=True,
            created_at=datetime.utcnow(),
        )
        mock_membership_repo.create.return_value = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=str(uuid4()),
            role=MembershipRole.OWNER.value,
            created_at=datetime.utcnow(),
            joined_at=datetime.utcnow(),
        )

        org = await tenant_service.create_organization(user_id, org_data)

        assert org.is_personal is True


class TestGetOrganization:
    """Tests for get_organization method."""

    @pytest.mark.asyncio
    async def test_get_by_id_success(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_organization,
    ):
        """Test successful organization retrieval."""
        mock_org_repo.get_by_id.return_value = sample_organization

        org = await tenant_service.get_organization(sample_organization.id)

        assert org.id == sample_organization.id
        mock_org_repo.get_by_id.assert_called_once_with(sample_organization.id)

    @pytest.mark.asyncio
    async def test_get_by_id_not_found_raises(
        self,
        tenant_service,
        mock_org_repo,
    ):
        """Test NotFoundError when organization doesn't exist."""
        mock_org_repo.get_by_id.return_value = None

        with pytest.raises(NotFoundError) as exc_info:
            await tenant_service.get_organization("non-existent")

        assert "Organization" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_get_by_id_deleted_raises_not_found(
        self,
        tenant_service,
        mock_org_repo,
    ):
        """Test get returns None for deleted organizations (repo handles filtering)."""
        mock_org_repo.get_by_id.return_value = None

        with pytest.raises(NotFoundError):
            await tenant_service.get_organization("deleted-org-id")

    @pytest.mark.asyncio
    async def test_get_by_slug_success(
        self,
        tenant_service,
        mock_org_repo,
        sample_organization,
    ):
        """Test successful organization retrieval by slug."""
        mock_org_repo.get_by_slug.return_value = sample_organization

        org = await tenant_service.get_organization_by_slug(sample_organization.slug)

        assert org.slug == sample_organization.slug

    @pytest.mark.asyncio
    async def test_get_requires_membership(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_organization,
    ):
        """Test get with user_id requires membership."""
        user_id = str(uuid4())
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = None

        with pytest.raises(AuthorizationError):
            await tenant_service.get_organization(sample_organization.id, user_id)

    @pytest.mark.asyncio
    async def test_get_by_slug_not_found_raises(
        self,
        tenant_service,
        mock_org_repo,
    ):
        """Test NotFoundError when slug doesn't exist."""
        mock_org_repo.get_by_slug.return_value = None

        with pytest.raises(NotFoundError):
            await tenant_service.get_organization_by_slug("non-existent")


class TestUpdateOrganization:
    """Tests for update_organization method."""

    @pytest.mark.asyncio
    async def test_update_name_success(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_owner_membership,
    ):
        """Test successful name update."""
        user_id = sample_owner_membership.user_id
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_org_repo.update.return_value = sample_organization

        org_data = OrganizationUpdate(name="New Name")
        org = await tenant_service.update_organization(
            sample_organization.id, org_data, user_id
        )

        mock_org_repo.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_update_requires_admin_role(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_organization,
        sample_viewer_membership,
    ):
        """Test update requires at least admin role."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_viewer_membership

        org_data = OrganizationUpdate(name="New Name")

        with pytest.raises(AuthorizationError):
            await tenant_service.update_organization(
                sample_organization.id, org_data, sample_viewer_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_update_viewer_forbidden(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_organization,
        sample_viewer_membership,
    ):
        """Test viewer cannot update organization."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_viewer_membership

        org_data = OrganizationUpdate(name="New Name")

        with pytest.raises(AuthorizationError):
            await tenant_service.update_organization(
                sample_organization.id, org_data, sample_viewer_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_update_member_forbidden(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_organization,
        sample_member_membership,
    ):
        """Test member cannot update organization."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_member_membership

        org_data = OrganizationUpdate(name="New Name")

        with pytest.raises(AuthorizationError):
            await tenant_service.update_organization(
                sample_organization.id, org_data, sample_member_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_update_not_found_raises(
        self,
        tenant_service,
        mock_org_repo,
    ):
        """Test NotFoundError when updating non-existent org."""
        mock_org_repo.get_by_id.return_value = None
        user_id = str(uuid4())
        org_data = OrganizationUpdate(name="New Name")

        with pytest.raises(NotFoundError):
            await tenant_service.update_organization("non-existent", org_data, user_id)

    @pytest.mark.asyncio
    async def test_update_emits_organization_updated_event(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_owner_membership,
    ):
        """Test OrganizationUpdated event is emitted."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_org_repo.update.return_value = sample_organization

        org_data = OrganizationUpdate(name="New Name")
        await tenant_service.update_organization(
            sample_organization.id, org_data, sample_owner_membership.user_id
        )

        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, OrganizationUpdated)


class TestDeleteOrganization:
    """Tests for delete_organization method."""

    @pytest.mark.asyncio
    async def test_delete_success(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_owner_membership,
    ):
        """Test successful organization deletion."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_org_repo.soft_delete.return_value = sample_organization

        await tenant_service.delete_organization(
            sample_organization.id, sample_owner_membership.user_id
        )

        mock_org_repo.soft_delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_requires_owner_role(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_organization,
        sample_admin_membership,
    ):
        """Test delete requires owner role."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_admin_membership

        with pytest.raises(AuthorizationError):
            await tenant_service.delete_organization(
                sample_organization.id, sample_admin_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_delete_admin_forbidden(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_organization,
        sample_admin_membership,
    ):
        """Test admin cannot delete organization."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_admin_membership

        with pytest.raises(AuthorizationError):
            await tenant_service.delete_organization(
                sample_organization.id, sample_admin_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_delete_soft_deletes(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_owner_membership,
    ):
        """Test delete is a soft delete."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_org_repo.soft_delete.return_value = sample_organization

        await tenant_service.delete_organization(
            sample_organization.id, sample_owner_membership.user_id
        )

        mock_org_repo.soft_delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_emits_organization_deleted_event(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_owner_membership,
    ):
        """Test OrganizationDeleted event is emitted."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_org_repo.soft_delete.return_value = sample_organization

        await tenant_service.delete_organization(
            sample_organization.id, sample_owner_membership.user_id
        )

        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, OrganizationDeleted)


class TestListOrganizations:
    """Tests for list_user_organizations method."""

    @pytest.mark.asyncio
    async def test_list_returns_user_orgs(
        self,
        tenant_service,
        mock_org_repo,
        sample_organization,
    ):
        """Test listing returns user's organizations."""
        user_id = str(uuid4())
        mock_org_repo.list_by_user_id.return_value = ([sample_organization], 1)

        pagination = PaginationParams(page=1, per_page=10)
        orgs, total = await tenant_service.list_user_organizations(user_id, pagination)

        assert total == 1
        assert len(orgs) == 1
        mock_org_repo.list_by_user_id.assert_called_once_with(user_id, pagination)

    @pytest.mark.asyncio
    async def test_list_excludes_deleted(
        self,
        tenant_service,
        mock_org_repo,
    ):
        """Test listing excludes deleted organizations."""
        user_id = str(uuid4())
        mock_org_repo.list_by_user_id.return_value = ([], 0)

        pagination = PaginationParams(page=1, per_page=10)
        orgs, total = await tenant_service.list_user_organizations(user_id, pagination)

        assert total == 0

    @pytest.mark.asyncio
    async def test_list_pagination(
        self,
        tenant_service,
        mock_org_repo,
        sample_organization,
    ):
        """Test pagination is passed correctly."""
        user_id = str(uuid4())
        mock_org_repo.list_by_user_id.return_value = ([sample_organization], 5)

        pagination = PaginationParams(page=2, per_page=2)
        await tenant_service.list_user_organizations(user_id, pagination)

        mock_org_repo.list_by_user_id.assert_called_once_with(user_id, pagination)

    @pytest.mark.asyncio
    async def test_list_empty_for_new_user(
        self,
        tenant_service,
        mock_org_repo,
    ):
        """Test listing returns empty for new user."""
        user_id = str(uuid4())
        mock_org_repo.list_by_user_id.return_value = ([], 0)

        pagination = PaginationParams(page=1, per_page=10)
        orgs, total = await tenant_service.list_user_organizations(user_id, pagination)

        assert total == 0
        assert len(orgs) == 0


# ============== Team Service Tests ==============


class TestCreateTeam:
    """Tests for create_team method."""

    @pytest.mark.asyncio
    async def test_create_team_success(
        self,
        tenant_service,
        mock_org_repo,
        mock_team_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_owner_membership,
    ):
        """Test successful team creation."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_team_repo.name_exists_in_org.return_value = False
        mock_team_repo.create.return_value = Team(
            id=str(uuid4()),
            org_id=sample_organization.id,
            name="Engineering",
            is_default=False,
            created_at=datetime.utcnow(),
        )

        team_data = TeamCreate(name="Engineering")
        team = await tenant_service.create_team(
            sample_organization.id, team_data, sample_owner_membership.user_id
        )

        assert team.name == "Engineering"
        mock_team_repo.create.assert_called_once()

    @pytest.mark.asyncio
    async def test_create_team_requires_admin_role(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_organization,
        sample_member_membership,
    ):
        """Test team creation requires admin role."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_member_membership

        team_data = TeamCreate(name="Engineering")

        with pytest.raises(AuthorizationError):
            await tenant_service.create_team(
                sample_organization.id, team_data, sample_member_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_create_team_member_forbidden(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_organization,
        sample_member_membership,
    ):
        """Test member cannot create team."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_member_membership

        team_data = TeamCreate(name="Engineering")

        with pytest.raises(AuthorizationError):
            await tenant_service.create_team(
                sample_organization.id, team_data, sample_member_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_create_team_emits_event(
        self,
        tenant_service,
        mock_org_repo,
        mock_team_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_owner_membership,
    ):
        """Test TeamCreated event is emitted."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_team_repo.name_exists_in_org.return_value = False
        mock_team_repo.create.return_value = Team(
            id=str(uuid4()),
            org_id=sample_organization.id,
            name="Engineering",
            is_default=False,
            created_at=datetime.utcnow(),
        )

        team_data = TeamCreate(name="Engineering")
        await tenant_service.create_team(
            sample_organization.id, team_data, sample_owner_membership.user_id
        )

        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, TeamCreated)

    @pytest.mark.asyncio
    async def test_create_team_in_personal_org_forbidden(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_personal_organization,
        sample_owner_membership,
    ):
        """Test cannot create team in personal organization."""
        mock_org_repo.get_by_id.return_value = sample_personal_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership

        team_data = TeamCreate(name="Engineering")

        with pytest.raises(BadRequestError):
            await tenant_service.create_team(
                sample_personal_organization.id, team_data, sample_owner_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_create_team_duplicate_name_raises(
        self,
        tenant_service,
        mock_org_repo,
        mock_team_repo,
        mock_membership_repo,
        sample_organization,
        sample_owner_membership,
    ):
        """Test duplicate team name raises ConflictError."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_team_repo.name_exists_in_org.return_value = True

        team_data = TeamCreate(name="Existing Team")

        with pytest.raises(ConflictError):
            await tenant_service.create_team(
                sample_organization.id, team_data, sample_owner_membership.user_id
            )


class TestUpdateTeam:
    """Tests for update_team method."""

    @pytest.mark.asyncio
    async def test_update_team_success(
        self,
        tenant_service,
        mock_org_repo,
        mock_team_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_team,
        sample_owner_membership,
    ):
        """Test successful team update."""
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_team_repo.get_by_id.return_value = sample_team
        mock_team_repo.name_exists_in_org.return_value = False
        mock_team_repo.update.return_value = sample_team

        team_data = TeamUpdate(name="New Name")
        await tenant_service.update_team(
            sample_organization.id, sample_team.id, team_data, sample_owner_membership.user_id
        )

        mock_team_repo.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_update_team_requires_admin(
        self,
        tenant_service,
        mock_membership_repo,
        sample_organization,
        sample_team,
        sample_member_membership,
    ):
        """Test team update requires admin role."""
        mock_membership_repo.get_by_user_and_org.return_value = sample_member_membership

        team_data = TeamUpdate(name="New Name")

        with pytest.raises(AuthorizationError):
            await tenant_service.update_team(
                sample_organization.id, sample_team.id, team_data, sample_member_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_update_team_emits_event(
        self,
        tenant_service,
        mock_team_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_team,
        sample_owner_membership,
    ):
        """Test TeamUpdated event is emitted."""
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_team_repo.get_by_id.return_value = sample_team
        mock_team_repo.name_exists_in_org.return_value = False
        mock_team_repo.update.return_value = sample_team

        team_data = TeamUpdate(name="New Name")
        await tenant_service.update_team(
            sample_organization.id, sample_team.id, team_data, sample_owner_membership.user_id
        )

        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, TeamUpdated)


class TestDeleteTeam:
    """Tests for delete_team method."""

    @pytest.mark.asyncio
    async def test_delete_team_success(
        self,
        tenant_service,
        mock_team_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_team,
        sample_default_team,
        sample_owner_membership,
    ):
        """Test successful team deletion."""
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_team_repo.get_by_id.return_value = sample_team
        mock_team_repo.get_default_team.return_value = sample_default_team
        mock_membership_repo.reassign_team_members.return_value = 5
        mock_team_repo.delete.return_value = True

        await tenant_service.delete_team(
            sample_organization.id, sample_team.id, sample_owner_membership.user_id
        )

        mock_team_repo.delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_default_team_forbidden(
        self,
        tenant_service,
        mock_team_repo,
        mock_membership_repo,
        sample_organization,
        sample_default_team,
        sample_owner_membership,
    ):
        """Test cannot delete default team."""
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_team_repo.get_by_id.return_value = sample_default_team

        with pytest.raises(BadRequestError):
            await tenant_service.delete_team(
                sample_organization.id, sample_default_team.id, sample_owner_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_delete_team_requires_admin(
        self,
        tenant_service,
        mock_membership_repo,
        sample_organization,
        sample_team,
        sample_member_membership,
    ):
        """Test team deletion requires admin role."""
        mock_membership_repo.get_by_user_and_org.return_value = sample_member_membership

        with pytest.raises(AuthorizationError):
            await tenant_service.delete_team(
                sample_organization.id, sample_team.id, sample_member_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_delete_team_emits_event(
        self,
        tenant_service,
        mock_team_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_team,
        sample_default_team,
        sample_owner_membership,
    ):
        """Test TeamDeleted event is emitted."""
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_team_repo.get_by_id.return_value = sample_team
        mock_team_repo.get_default_team.return_value = sample_default_team
        mock_membership_repo.reassign_team_members.return_value = 0
        mock_team_repo.delete.return_value = True

        await tenant_service.delete_team(
            sample_organization.id, sample_team.id, sample_owner_membership.user_id
        )

        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, TeamDeleted)

    @pytest.mark.asyncio
    async def test_delete_team_reassigns_members_to_default(
        self,
        tenant_service,
        mock_team_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_team,
        sample_default_team,
        sample_owner_membership,
    ):
        """Test team deletion reassigns members."""
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_team_repo.get_by_id.return_value = sample_team
        mock_team_repo.get_default_team.return_value = sample_default_team
        mock_membership_repo.reassign_team_members.return_value = 5
        mock_team_repo.delete.return_value = True

        await tenant_service.delete_team(
            sample_organization.id, sample_team.id, sample_owner_membership.user_id
        )

        mock_membership_repo.reassign_team_members.assert_called_once_with(
            sample_team.id, sample_default_team.id
        )


# ============== Membership Service Tests ==============


class TestAddMember:
    """Tests for add_member method."""

    @pytest.mark.asyncio
    async def test_add_member_success(
        self,
        tenant_service,
        mock_org_repo,
        mock_team_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_default_team,
        sample_owner_membership,
    ):
        """Test successful member addition."""
        new_user_id = str(uuid4())
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_membership_repo.exists.return_value = False
        mock_team_repo.get_default_team.return_value = sample_default_team
        mock_membership_repo.create.return_value = Membership(
            id=str(uuid4()),
            user_id=new_user_id,
            org_id=sample_organization.id,
            role=MembershipRole.MEMBER.value,
            created_at=datetime.utcnow(),
            joined_at=datetime.utcnow(),
        )

        member_data = MembershipCreate(user_id=new_user_id, role=MembershipRole.MEMBER)
        await tenant_service.add_member(
            sample_organization.id, member_data, sample_owner_membership.user_id
        )

        mock_membership_repo.create.assert_called_once()

    @pytest.mark.asyncio
    async def test_add_member_requires_admin(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_organization,
        sample_member_membership,
    ):
        """Test adding member requires admin role."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_member_membership

        member_data = MembershipCreate(user_id=str(uuid4()), role=MembershipRole.MEMBER)

        with pytest.raises(AuthorizationError):
            await tenant_service.add_member(
                sample_organization.id, member_data, sample_member_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_add_member_to_personal_org_forbidden(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_personal_organization,
        sample_owner_membership,
    ):
        """Test cannot add member to personal organization."""
        mock_org_repo.get_by_id.return_value = sample_personal_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership

        member_data = MembershipCreate(user_id=str(uuid4()), role=MembershipRole.MEMBER)

        with pytest.raises(BadRequestError):
            await tenant_service.add_member(
                sample_personal_organization.id, member_data, sample_owner_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_add_duplicate_member_raises(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_organization,
        sample_owner_membership,
    ):
        """Test adding duplicate member raises ConflictError."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_membership_repo.exists.return_value = True

        member_data = MembershipCreate(user_id=str(uuid4()), role=MembershipRole.MEMBER)

        with pytest.raises(ConflictError):
            await tenant_service.add_member(
                sample_organization.id, member_data, sample_owner_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_add_member_emits_event(
        self,
        tenant_service,
        mock_org_repo,
        mock_team_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_default_team,
        sample_owner_membership,
    ):
        """Test MemberAdded event is emitted."""
        new_user_id = str(uuid4())
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_membership_repo.exists.return_value = False
        mock_team_repo.get_default_team.return_value = sample_default_team
        mock_membership_repo.create.return_value = Membership(
            id=str(uuid4()),
            user_id=new_user_id,
            org_id=sample_organization.id,
            role=MembershipRole.MEMBER.value,
            created_at=datetime.utcnow(),
            joined_at=datetime.utcnow(),
        )

        member_data = MembershipCreate(user_id=new_user_id, role=MembershipRole.MEMBER)
        await tenant_service.add_member(
            sample_organization.id, member_data, sample_owner_membership.user_id
        )

        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, MemberAdded)


class TestRemoveMember:
    """Tests for remove_member method."""

    @pytest.mark.asyncio
    async def test_remove_member_success(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_member_membership,
        sample_owner_membership,
    ):
        """Test successful member removal."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.side_effect = [
            sample_member_membership,  # For the member being removed
            sample_owner_membership,   # For the remover
        ]
        mock_membership_repo.delete.return_value = True

        await tenant_service.remove_member(
            sample_organization.id,
            sample_member_membership.user_id,
            sample_owner_membership.user_id
        )

        mock_membership_repo.delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_remove_member_requires_admin(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_organization,
        sample_member_membership,
    ):
        """Test removing member requires admin role (for others)."""
        other_member = Membership(
            id=str(uuid4()),
            user_id=str(uuid4()),
            org_id=sample_organization.id,
            role=MembershipRole.MEMBER.value,
            created_at=datetime.utcnow(),
            joined_at=datetime.utcnow(),
        )
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.side_effect = [
            other_member,               # For the member being removed
            sample_member_membership,   # For the remover (not admin)
        ]

        with pytest.raises(AuthorizationError):
            await tenant_service.remove_member(
                sample_organization.id, other_member.user_id, sample_member_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_remove_owner_forbidden(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_organization,
        sample_owner_membership,
    ):
        """Test cannot remove owner."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership

        with pytest.raises(BadRequestError):
            await tenant_service.remove_member(
                sample_organization.id,
                sample_owner_membership.user_id,
                sample_owner_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_remove_self_allowed(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_member_membership,
    ):
        """Test member can remove themselves."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_member_membership
        mock_membership_repo.delete.return_value = True

        # Member removes themselves - should work without admin check
        await tenant_service.remove_member(
            sample_organization.id,
            sample_member_membership.user_id,
            sample_member_membership.user_id  # Same user
        )

        mock_membership_repo.delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_remove_member_emits_event(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_member_membership,
        sample_owner_membership,
    ):
        """Test MemberRemoved event is emitted."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.side_effect = [
            sample_member_membership,
            sample_owner_membership,
        ]
        mock_membership_repo.delete.return_value = True

        await tenant_service.remove_member(
            sample_organization.id,
            sample_member_membership.user_id,
            sample_owner_membership.user_id
        )

        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, MemberRemoved)


class TestUpdateMemberRole:
    """Tests for update_member_role method."""

    @pytest.mark.asyncio
    async def test_update_role_success(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_member_membership,
        sample_owner_membership,
    ):
        """Test successful role update."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.side_effect = [
            sample_member_membership,  # For the member being updated
            sample_owner_membership,   # For the updater (owner check)
        ]
        mock_membership_repo.update.return_value = sample_member_membership

        member_data = MembershipUpdate(role=MembershipRole.ADMIN)
        await tenant_service.update_member_role(
            sample_organization.id,
            sample_member_membership.user_id,
            member_data,
            sample_owner_membership.user_id
        )

        mock_membership_repo.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_update_role_requires_owner(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_organization,
        sample_member_membership,
        sample_admin_membership,
    ):
        """Test role update requires owner role."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.side_effect = [
            sample_member_membership,
            sample_admin_membership,  # Admin trying to change roles
        ]

        member_data = MembershipUpdate(role=MembershipRole.ADMIN)

        with pytest.raises(AuthorizationError):
            await tenant_service.update_member_role(
                sample_organization.id,
                sample_member_membership.user_id,
                member_data,
                sample_admin_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_update_own_role_forbidden(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_organization,
        sample_owner_membership,
    ):
        """Test cannot change own role."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.side_effect = [
            sample_owner_membership,
            sample_owner_membership,
        ]

        member_data = MembershipUpdate(role=MembershipRole.ADMIN)

        with pytest.raises(BadRequestError):
            await tenant_service.update_member_role(
                sample_organization.id,
                sample_owner_membership.user_id,
                member_data,
                sample_owner_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_demote_last_owner_forbidden(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_organization,
        sample_member_membership,
        sample_owner_membership,
    ):
        """Test cannot demote last owner."""
        # Create a second owner that we'll try to demote
        other_owner = Membership(
            id=str(uuid4()),
            user_id=str(uuid4()),
            org_id=sample_organization.id,
            role=MembershipRole.OWNER.value,
            created_at=datetime.utcnow(),
            joined_at=datetime.utcnow(),
        )
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.side_effect = [
            other_owner,
            sample_owner_membership,
        ]
        mock_membership_repo.count_by_role.return_value = 1  # Only one owner

        member_data = MembershipUpdate(role=MembershipRole.ADMIN)

        with pytest.raises(BadRequestError):
            await tenant_service.update_member_role(
                sample_organization.id,
                other_owner.user_id,
                member_data,
                sample_owner_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_update_role_emits_event(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_member_membership,
        sample_owner_membership,
    ):
        """Test MemberRoleChanged event is emitted."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.side_effect = [
            sample_member_membership,
            sample_owner_membership,
        ]
        mock_membership_repo.update.return_value = sample_member_membership

        member_data = MembershipUpdate(role=MembershipRole.ADMIN)
        await tenant_service.update_member_role(
            sample_organization.id,
            sample_member_membership.user_id,
            member_data,
            sample_owner_membership.user_id
        )

        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, MemberRoleChanged)


# ============== Invitation Service Tests ==============


class TestSendInvitation:
    """Tests for send_invitation method."""

    @pytest.mark.asyncio
    async def test_send_invitation_success(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        mock_invitation_repo,
        mock_event_bus,
        sample_organization,
        sample_owner_membership,
    ):
        """Test successful invitation sending."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_invitation_repo.get_by_email_and_org.return_value = None
        mock_invitation_repo.token_exists.return_value = False
        mock_invitation_repo.create.return_value = Invitation(
            id=str(uuid4()),
            org_id=sample_organization.id,
            email="new@example.com",
            role=MembershipRole.MEMBER.value,
            token="test-token",
            expires_at=Invitation.default_expiry(),
            created_at=datetime.utcnow(),
        )

        invitation_data = InvitationCreate(email="new@example.com", role=MembershipRole.MEMBER)
        await tenant_service.send_invitation(
            sample_organization.id, invitation_data, sample_owner_membership.user_id
        )

        mock_invitation_repo.create.assert_called_once()

    @pytest.mark.asyncio
    async def test_send_invitation_requires_admin(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_organization,
        sample_member_membership,
    ):
        """Test sending invitation requires admin role."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_member_membership

        invitation_data = InvitationCreate(email="new@example.com", role=MembershipRole.MEMBER)

        with pytest.raises(AuthorizationError):
            await tenant_service.send_invitation(
                sample_organization.id, invitation_data, sample_member_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_send_invitation_to_personal_org_forbidden(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_personal_organization,
        sample_owner_membership,
    ):
        """Test cannot send invitation to personal organization."""
        mock_org_repo.get_by_id.return_value = sample_personal_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership

        invitation_data = InvitationCreate(email="new@example.com", role=MembershipRole.MEMBER)

        with pytest.raises(BadRequestError):
            await tenant_service.send_invitation(
                sample_personal_organization.id, invitation_data, sample_owner_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_send_duplicate_invitation_raises(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        mock_invitation_repo,
        sample_organization,
        sample_owner_membership,
        sample_invitation,
    ):
        """Test sending duplicate invitation raises ConflictError."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_invitation_repo.get_by_email_and_org.return_value = sample_invitation

        invitation_data = InvitationCreate(email="invitee@example.com", role=MembershipRole.MEMBER)

        with pytest.raises(ConflictError):
            await tenant_service.send_invitation(
                sample_organization.id, invitation_data, sample_owner_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_send_invitation_emits_event(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        mock_invitation_repo,
        mock_event_bus,
        sample_organization,
        sample_owner_membership,
    ):
        """Test InvitationSent event is emitted."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_invitation_repo.get_by_email_and_org.return_value = None
        mock_invitation_repo.token_exists.return_value = False
        mock_invitation_repo.create.return_value = Invitation(
            id=str(uuid4()),
            org_id=sample_organization.id,
            email="new@example.com",
            role=MembershipRole.MEMBER.value,
            token="test-token",
            expires_at=Invitation.default_expiry(),
            created_at=datetime.utcnow(),
        )

        invitation_data = InvitationCreate(email="new@example.com", role=MembershipRole.MEMBER)
        await tenant_service.send_invitation(
            sample_organization.id, invitation_data, sample_owner_membership.user_id
        )

        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, InvitationSent)


class TestAcceptInvitation:
    """Tests for accept_invitation method."""

    @pytest.mark.asyncio
    async def test_accept_invitation_success(
        self,
        tenant_service,
        mock_team_repo,
        mock_membership_repo,
        mock_invitation_repo,
        mock_event_bus,
        sample_invitation,
        sample_default_team,
    ):
        """Test successful invitation acceptance."""
        user_id = str(uuid4())
        mock_invitation_repo.get_by_token.return_value = sample_invitation
        mock_membership_repo.exists.return_value = False
        mock_team_repo.get_default_team.return_value = sample_default_team
        mock_membership_repo.create.return_value = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=sample_invitation.org_id,
            role=sample_invitation.role,
            created_at=datetime.utcnow(),
            joined_at=datetime.utcnow(),
        )
        mock_invitation_repo.mark_accepted.return_value = sample_invitation

        membership = await tenant_service.accept_invitation(
            sample_invitation.token, user_id, sample_invitation.email
        )

        assert membership is not None
        mock_membership_repo.create.assert_called_once()
        mock_invitation_repo.mark_accepted.assert_called_once()

    @pytest.mark.asyncio
    async def test_accept_creates_membership(
        self,
        tenant_service,
        mock_team_repo,
        mock_membership_repo,
        mock_invitation_repo,
        mock_event_bus,
        sample_invitation,
        sample_default_team,
    ):
        """Test accepting invitation creates membership."""
        user_id = str(uuid4())
        mock_invitation_repo.get_by_token.return_value = sample_invitation
        mock_membership_repo.exists.return_value = False
        mock_team_repo.get_default_team.return_value = sample_default_team
        mock_membership_repo.create.return_value = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=sample_invitation.org_id,
            role=sample_invitation.role,
            created_at=datetime.utcnow(),
            joined_at=datetime.utcnow(),
        )
        mock_invitation_repo.mark_accepted.return_value = sample_invitation

        await tenant_service.accept_invitation(
            sample_invitation.token, user_id, sample_invitation.email
        )

        mock_membership_repo.create.assert_called_once()

    @pytest.mark.asyncio
    async def test_accept_expired_invitation_raises(
        self,
        tenant_service,
        mock_invitation_repo,
        sample_expired_invitation,
    ):
        """Test accepting expired invitation raises error."""
        mock_invitation_repo.get_by_token.return_value = sample_expired_invitation

        with pytest.raises(BadRequestError):
            await tenant_service.accept_invitation(
                sample_expired_invitation.token, str(uuid4()), sample_expired_invitation.email
            )

    @pytest.mark.asyncio
    async def test_accept_already_accepted_raises(
        self,
        tenant_service,
        mock_invitation_repo,
        sample_accepted_invitation,
    ):
        """Test accepting already accepted invitation raises error."""
        mock_invitation_repo.get_by_token.return_value = sample_accepted_invitation

        with pytest.raises(BadRequestError):
            await tenant_service.accept_invitation(
                sample_accepted_invitation.token, str(uuid4()), sample_accepted_invitation.email
            )

    @pytest.mark.asyncio
    async def test_accept_invalid_token_raises(
        self,
        tenant_service,
        mock_invitation_repo,
    ):
        """Test accepting with invalid token raises NotFoundError."""
        mock_invitation_repo.get_by_token.return_value = None

        with pytest.raises(NotFoundError):
            await tenant_service.accept_invitation("invalid-token", str(uuid4()), "test@example.com")

    @pytest.mark.asyncio
    async def test_accept_emits_event(
        self,
        tenant_service,
        mock_team_repo,
        mock_membership_repo,
        mock_invitation_repo,
        mock_event_bus,
        sample_invitation,
        sample_default_team,
    ):
        """Test InvitationAccepted event is emitted."""
        user_id = str(uuid4())
        mock_invitation_repo.get_by_token.return_value = sample_invitation
        mock_membership_repo.exists.return_value = False
        mock_team_repo.get_default_team.return_value = sample_default_team
        mock_membership_repo.create.return_value = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=sample_invitation.org_id,
            role=sample_invitation.role,
            created_at=datetime.utcnow(),
            joined_at=datetime.utcnow(),
        )
        mock_invitation_repo.mark_accepted.return_value = sample_invitation

        await tenant_service.accept_invitation(
            sample_invitation.token, user_id, sample_invitation.email
        )

        mock_event_bus.publish.assert_called()
        # Check both events are emitted (InvitationAccepted and MemberAdded)
        call_args = [call[0][0] for call in mock_event_bus.publish.call_args_list]
        assert any(isinstance(e, InvitationAccepted) for e in call_args)

    @pytest.mark.asyncio
    async def test_accept_by_different_email_raises(
        self,
        tenant_service,
        mock_invitation_repo,
        sample_invitation,
    ):
        """Test accepting with different email raises AuthorizationError."""
        mock_invitation_repo.get_by_token.return_value = sample_invitation

        with pytest.raises(AuthorizationError):
            await tenant_service.accept_invitation(
                sample_invitation.token, str(uuid4()), "different@example.com"
            )


class TestCancelInvitation:
    """Tests for cancel_invitation method."""

    @pytest.mark.asyncio
    async def test_cancel_invitation_success(
        self,
        tenant_service,
        mock_membership_repo,
        mock_invitation_repo,
        mock_event_bus,
        sample_organization,
        sample_invitation,
        sample_owner_membership,
    ):
        """Test successful invitation cancellation."""
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_invitation_repo.get_by_id.return_value = sample_invitation
        mock_invitation_repo.delete.return_value = True

        await tenant_service.cancel_invitation(
            sample_organization.id, sample_invitation.id, sample_owner_membership.user_id
        )

        mock_invitation_repo.delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_cancel_requires_admin(
        self,
        tenant_service,
        mock_membership_repo,
        sample_organization,
        sample_invitation,
        sample_member_membership,
    ):
        """Test cancellation requires admin role."""
        mock_membership_repo.get_by_user_and_org.return_value = sample_member_membership

        with pytest.raises(AuthorizationError):
            await tenant_service.cancel_invitation(
                sample_organization.id, sample_invitation.id, sample_member_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_cancel_already_accepted_raises(
        self,
        tenant_service,
        mock_membership_repo,
        mock_invitation_repo,
        sample_organization,
        sample_accepted_invitation,
        sample_owner_membership,
    ):
        """Test cancelling accepted invitation raises error."""
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_invitation_repo.get_by_id.return_value = sample_accepted_invitation

        with pytest.raises(BadRequestError):
            await tenant_service.cancel_invitation(
                sample_organization.id, sample_accepted_invitation.id, sample_owner_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_cancel_emits_event(
        self,
        tenant_service,
        mock_membership_repo,
        mock_invitation_repo,
        mock_event_bus,
        sample_organization,
        sample_invitation,
        sample_owner_membership,
    ):
        """Test InvitationCancelled event is emitted."""
        mock_membership_repo.get_by_user_and_org.return_value = sample_owner_membership
        mock_invitation_repo.get_by_id.return_value = sample_invitation
        mock_invitation_repo.delete.return_value = True

        await tenant_service.cancel_invitation(
            sample_organization.id, sample_invitation.id, sample_owner_membership.user_id
        )

        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, InvitationCancelled)


# ============== Ownership Transfer Tests ==============


class TestTransferOwnership:
    """Tests for transfer_ownership method."""

    @pytest.mark.asyncio
    async def test_transfer_ownership_success(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_owner_membership,
        sample_admin_membership,
    ):
        """Test successful ownership transfer."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.side_effect = [
            sample_owner_membership,   # Current owner check
            sample_admin_membership,   # New owner (member check)
            sample_owner_membership,   # For internal transfer
        ]
        mock_membership_repo.update.return_value = sample_admin_membership
        mock_org_repo.update.return_value = sample_organization

        await tenant_service.transfer_ownership(
            sample_organization.id,
            sample_admin_membership.user_id,
            sample_owner_membership.user_id
        )

        mock_membership_repo.update.assert_called()

    @pytest.mark.asyncio
    async def test_transfer_requires_current_owner(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_organization,
        sample_admin_membership,
    ):
        """Test transfer requires current owner role."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.return_value = sample_admin_membership

        with pytest.raises(AuthorizationError):
            await tenant_service.transfer_ownership(
                sample_organization.id,
                str(uuid4()),
                sample_admin_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_transfer_to_non_member_raises(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        sample_organization,
        sample_owner_membership,
    ):
        """Test transfer to non-member raises NotFoundError."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.side_effect = [
            sample_owner_membership,  # Current owner check
            None,                     # New owner not found
        ]

        with pytest.raises(NotFoundError):
            await tenant_service.transfer_ownership(
                sample_organization.id,
                str(uuid4()),
                sample_owner_membership.user_id
            )

    @pytest.mark.asyncio
    async def test_transfer_emits_events(
        self,
        tenant_service,
        mock_org_repo,
        mock_membership_repo,
        mock_event_bus,
        sample_organization,
        sample_owner_membership,
        sample_admin_membership,
    ):
        """Test OwnershipTransferred event is emitted."""
        mock_org_repo.get_by_id.return_value = sample_organization
        mock_membership_repo.get_by_user_and_org.side_effect = [
            sample_owner_membership,
            sample_admin_membership,
            sample_owner_membership,
        ]
        mock_membership_repo.update.return_value = sample_admin_membership
        mock_org_repo.update.return_value = sample_organization

        await tenant_service.transfer_ownership(
            sample_organization.id,
            sample_admin_membership.user_id,
            sample_owner_membership.user_id
        )

        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, OwnershipTransferred)
