"""
Tests for tenant schemas.

Comprehensive validation tests for all Pydantic schemas in the tenants module.
"""

import pytest
from datetime import datetime
from pydantic import ValidationError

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
    MembershipRole,
    SubscriptionTier,
    OwnershipTransferRequest,
)


class TestOrganizationCreateSchema:
    """Tests for OrganizationCreate schema."""

    def test_valid_organization_create(self):
        """Test creating organization with valid data."""
        data = OrganizationCreate(name="Test Organization")
        assert data.name == "Test Organization"
        assert data.slug is None
        assert data.logo_url is None
        assert data.subscription_tier == SubscriptionTier.FREE
        assert data.is_personal is False

    def test_name_required(self):
        """Test that name is required."""
        with pytest.raises(ValidationError) as exc_info:
            OrganizationCreate()
        assert "name" in str(exc_info.value)

    def test_name_max_length_100(self):
        """Test name max length validation."""
        with pytest.raises(ValidationError):
            OrganizationCreate(name="x" * 101)

    def test_name_min_length_1(self):
        """Test name min length validation."""
        with pytest.raises(ValidationError):
            OrganizationCreate(name="")

    def test_slug_auto_generated_from_name_is_none(self):
        """Test that slug is None when not provided."""
        data = OrganizationCreate(name="Test Organization")
        assert data.slug is None

    def test_slug_custom_value(self):
        """Test custom slug value."""
        data = OrganizationCreate(name="Test", slug="custom-slug")
        assert data.slug == "custom-slug"

    def test_slug_lowercase_only(self):
        """Test slug is converted to lowercase."""
        data = OrganizationCreate(name="Test", slug="UPPERCASE")
        assert data.slug == "uppercase"

    def test_slug_alphanumeric_and_hyphens_only(self):
        """Test slug validation for alphanumeric and hyphens."""
        with pytest.raises(ValidationError) as exc_info:
            OrganizationCreate(name="Test", slug="invalid_slug!")
        assert "lowercase letters, numbers, and hyphens" in str(exc_info.value)

    def test_slug_max_length_50(self):
        """Test slug max length validation."""
        with pytest.raises(ValidationError):
            OrganizationCreate(name="Test", slug="x" * 51)

    def test_slug_no_consecutive_hyphens(self):
        """Test slug rejects consecutive hyphens."""
        with pytest.raises(ValidationError) as exc_info:
            OrganizationCreate(name="Test", slug="test--slug")
        assert "consecutive hyphens" in str(exc_info.value)

    def test_slug_no_leading_trailing_hyphens(self):
        """Test slug rejects leading/trailing hyphens."""
        with pytest.raises(ValidationError) as exc_info:
            OrganizationCreate(name="Test", slug="-test-slug")
        assert "start or end with a hyphen" in str(exc_info.value)

        with pytest.raises(ValidationError) as exc_info:
            OrganizationCreate(name="Test", slug="test-slug-")
        assert "start or end with a hyphen" in str(exc_info.value)

    def test_logo_url_valid_url(self):
        """Test valid logo URL."""
        data = OrganizationCreate(
            name="Test",
            logo_url="https://example.com/logo.png"
        )
        assert data.logo_url == "https://example.com/logo.png"

    def test_logo_url_invalid_url_rejected(self):
        """Test invalid logo URL is rejected."""
        with pytest.raises(ValidationError) as exc_info:
            OrganizationCreate(name="Test", logo_url="not-a-url")
        assert "valid HTTP/HTTPS URL" in str(exc_info.value)

    def test_logo_url_optional(self):
        """Test logo URL is optional."""
        data = OrganizationCreate(name="Test")
        assert data.logo_url is None

    def test_subscription_tier_default_free(self):
        """Test subscription tier defaults to free."""
        data = OrganizationCreate(name="Test")
        assert data.subscription_tier == SubscriptionTier.FREE

    def test_subscription_tier_valid_values(self):
        """Test all valid subscription tier values."""
        for tier in SubscriptionTier:
            data = OrganizationCreate(name="Test", subscription_tier=tier)
            assert data.subscription_tier == tier

    def test_subscription_tier_invalid_rejected(self):
        """Test invalid subscription tier is rejected."""
        with pytest.raises(ValidationError):
            OrganizationCreate(name="Test", subscription_tier="invalid")

    def test_is_personal_default_false(self):
        """Test is_personal defaults to False."""
        data = OrganizationCreate(name="Test")
        assert data.is_personal is False

    def test_forbids_extra_fields(self):
        """Test extra fields are forbidden."""
        with pytest.raises(ValidationError):
            OrganizationCreate(name="Test", extra_field="value")


class TestOrganizationUpdateSchema:
    """Tests for OrganizationUpdate schema."""

    def test_partial_update_name_only(self):
        """Test partial update with name only."""
        data = OrganizationUpdate(name="New Name")
        assert data.name == "New Name"
        assert data.logo_url is None
        assert data.settings is None

    def test_partial_update_logo_only(self):
        """Test partial update with logo only."""
        data = OrganizationUpdate(logo_url="https://example.com/new-logo.png")
        assert data.name is None
        assert data.logo_url == "https://example.com/new-logo.png"

    def test_all_fields_optional(self):
        """Test all fields are optional."""
        data = OrganizationUpdate()
        assert data.name is None
        assert data.logo_url is None
        assert data.settings is None

    def test_empty_update_allowed(self):
        """Test empty update is allowed."""
        data = OrganizationUpdate()
        dump = data.model_dump(exclude_unset=True)
        assert dump == {}

    def test_forbids_extra_fields(self):
        """Test extra fields are forbidden."""
        with pytest.raises(ValidationError):
            OrganizationUpdate(slug="new-slug")  # slug cannot be updated


class TestTeamCreateSchema:
    """Tests for TeamCreate schema."""

    def test_valid_team_create(self):
        """Test creating team with valid data."""
        data = TeamCreate(name="Engineering")
        assert data.name == "Engineering"
        assert data.description is None

    def test_name_required(self):
        """Test that name is required."""
        with pytest.raises(ValidationError):
            TeamCreate()

    def test_name_max_length_100(self):
        """Test name max length validation."""
        with pytest.raises(ValidationError):
            TeamCreate(name="x" * 101)

    def test_description_optional(self):
        """Test description is optional."""
        data = TeamCreate(name="Team")
        assert data.description is None

    def test_description_max_length_500(self):
        """Test description max length validation."""
        with pytest.raises(ValidationError):
            TeamCreate(name="Team", description="x" * 501)

    def test_forbids_extra_fields(self):
        """Test extra fields are forbidden."""
        with pytest.raises(ValidationError):
            TeamCreate(name="Team", is_default=True)


class TestTeamUpdateSchema:
    """Tests for TeamUpdate schema."""

    def test_partial_update_name_only(self):
        """Test partial update with name only."""
        data = TeamUpdate(name="New Team Name")
        assert data.name == "New Team Name"

    def test_partial_update_description_only(self):
        """Test partial update with description only."""
        data = TeamUpdate(description="New description")
        assert data.description == "New description"

    def test_all_fields_optional(self):
        """Test all fields are optional."""
        data = TeamUpdate()
        assert data.name is None
        assert data.description is None


class TestMembershipRoleEnum:
    """Tests for MembershipRole enum."""

    def test_owner_role(self):
        """Test owner role."""
        assert MembershipRole.OWNER.value == "owner"

    def test_admin_role(self):
        """Test admin role."""
        assert MembershipRole.ADMIN.value == "admin"

    def test_member_role(self):
        """Test member role."""
        assert MembershipRole.MEMBER.value == "member"

    def test_viewer_role(self):
        """Test viewer role."""
        assert MembershipRole.VIEWER.value == "viewer"

    def test_invalid_role_rejected(self):
        """Test invalid role is rejected."""
        with pytest.raises(ValueError):
            MembershipRole("invalid")

    def test_role_values(self):
        """Test all role values."""
        roles = [r.value for r in MembershipRole]
        assert "owner" in roles
        assert "admin" in roles
        assert "member" in roles
        assert "viewer" in roles


class TestMembershipCreateSchema:
    """Tests for MembershipCreate schema."""

    def test_valid_membership_create(self):
        """Test creating membership with valid data."""
        data = MembershipCreate(user_id="user-123")
        assert data.user_id == "user-123"
        assert data.role == MembershipRole.MEMBER
        assert data.team_id is None

    def test_user_id_required(self):
        """Test that user_id is required."""
        with pytest.raises(ValidationError):
            MembershipCreate()

    def test_role_default_member(self):
        """Test role defaults to member."""
        data = MembershipCreate(user_id="user-123")
        assert data.role == MembershipRole.MEMBER

    def test_role_cannot_be_owner(self):
        """Test cannot directly add as owner."""
        with pytest.raises(ValidationError) as exc_info:
            MembershipCreate(user_id="user-123", role=MembershipRole.OWNER)
        assert "ownership transfer" in str(exc_info.value)

    def test_team_id_optional(self):
        """Test team_id is optional."""
        data = MembershipCreate(user_id="user-123")
        assert data.team_id is None

    def test_forbids_extra_fields(self):
        """Test extra fields are forbidden."""
        with pytest.raises(ValidationError):
            MembershipCreate(user_id="user-123", extra="field")


class TestMembershipUpdateSchema:
    """Tests for MembershipUpdate schema."""

    def test_partial_update_role_only(self):
        """Test partial update with role only."""
        data = MembershipUpdate(role=MembershipRole.ADMIN)
        assert data.role == MembershipRole.ADMIN
        assert data.team_id is None

    def test_partial_update_team_only(self):
        """Test partial update with team only."""
        data = MembershipUpdate(team_id="team-123")
        assert data.team_id == "team-123"
        assert data.role is None

    def test_all_fields_optional(self):
        """Test all fields are optional."""
        data = MembershipUpdate()
        assert data.role is None
        assert data.team_id is None


class TestInvitationCreateSchema:
    """Tests for InvitationCreate schema."""

    def test_valid_invitation(self):
        """Test creating invitation with valid data."""
        data = InvitationCreate(email="test@example.com")
        assert data.email == "test@example.com"
        assert data.role == MembershipRole.MEMBER

    def test_email_required(self):
        """Test that email is required."""
        with pytest.raises(ValidationError):
            InvitationCreate()

    def test_email_valid_format(self):
        """Test email format validation."""
        data = InvitationCreate(email="valid@example.com")
        assert "@" in data.email

    def test_email_invalid_rejected(self):
        """Test invalid email is rejected."""
        with pytest.raises(ValidationError):
            InvitationCreate(email="not-an-email")

    def test_role_required_default_member(self):
        """Test role defaults to member."""
        data = InvitationCreate(email="test@example.com")
        assert data.role == MembershipRole.MEMBER

    def test_role_cannot_be_owner(self):
        """Test cannot invite as owner."""
        with pytest.raises(ValidationError) as exc_info:
            InvitationCreate(email="test@example.com", role=MembershipRole.OWNER)
        assert "ownership transfer" in str(exc_info.value)

    def test_forbids_extra_fields(self):
        """Test extra fields are forbidden."""
        with pytest.raises(ValidationError):
            InvitationCreate(email="test@example.com", message="Hello")


class TestOrganizationResponseSchema:
    """Tests for OrganizationResponse schema."""

    def test_from_orm_model(self, sample_organization):
        """Test creating response from ORM model."""
        response = OrganizationResponse.model_validate(sample_organization)
        assert response.id == sample_organization.id
        assert response.name == sample_organization.name
        assert response.slug == sample_organization.slug

    def test_includes_member_count(self):
        """Test member_count field."""
        response = OrganizationResponse(
            id="org-123",
            name="Test",
            slug="test",
            subscription_tier="free",
            is_personal=False,
            created_at=datetime.utcnow(),
            member_count=5,
        )
        assert response.member_count == 5

    def test_includes_owner_info(self):
        """Test owner_id field."""
        response = OrganizationResponse(
            id="org-123",
            name="Test",
            slug="test",
            subscription_tier="free",
            is_personal=False,
            owner_id="user-123",
            created_at=datetime.utcnow(),
        )
        assert response.owner_id == "user-123"


class TestMembershipResponseSchema:
    """Tests for MembershipResponse schema."""

    def test_from_orm_model(self, sample_owner_membership):
        """Test creating response from ORM model."""
        response = MembershipResponse.model_validate(sample_owner_membership)
        assert response.id == sample_owner_membership.id
        assert response.user_id == sample_owner_membership.user_id
        assert response.role == sample_owner_membership.role

    def test_includes_user_info(self):
        """Test user info fields."""
        response = MembershipResponse(
            id="mem-123",
            user_id="user-123",
            org_id="org-123",
            role="member",
            joined_at=datetime.utcnow(),
            created_at=datetime.utcnow(),
            user_email="user@example.com",
            user_display_name="Test User",
        )
        assert response.user_email == "user@example.com"
        assert response.user_display_name == "Test User"

    def test_includes_role(self):
        """Test role field."""
        response = MembershipResponse(
            id="mem-123",
            user_id="user-123",
            org_id="org-123",
            role="admin",
            joined_at=datetime.utcnow(),
            created_at=datetime.utcnow(),
        )
        assert response.role == "admin"

    def test_includes_joined_at(self):
        """Test joined_at field."""
        now = datetime.utcnow()
        response = MembershipResponse(
            id="mem-123",
            user_id="user-123",
            org_id="org-123",
            role="member",
            joined_at=now,
            created_at=now,
        )
        assert response.joined_at == now


class TestOwnershipTransferRequestSchema:
    """Tests for OwnershipTransferRequest schema."""

    def test_valid_transfer_request(self):
        """Test valid ownership transfer request."""
        data = OwnershipTransferRequest(new_owner_id="user-456")
        assert data.new_owner_id == "user-456"

    def test_new_owner_id_required(self):
        """Test new_owner_id is required."""
        with pytest.raises(ValidationError):
            OwnershipTransferRequest()

    def test_forbids_extra_fields(self):
        """Test extra fields are forbidden."""
        with pytest.raises(ValidationError):
            OwnershipTransferRequest(new_owner_id="user-456", reason="transfer")


class TestInvitationResponseSchema:
    """Tests for InvitationResponse schema."""

    def test_from_orm_model(self, sample_invitation):
        """Test creating response from ORM model."""
        response = InvitationResponse.model_validate(sample_invitation)
        assert response.id == sample_invitation.id
        assert response.email == sample_invitation.email
        assert response.role == sample_invitation.role
        assert response.token == sample_invitation.token

    def test_includes_expiry_status(self, sample_invitation):
        """Test expiry status fields."""
        response = InvitationResponse.model_validate(sample_invitation)
        assert response.is_expired == sample_invitation.is_expired
        assert response.is_accepted == sample_invitation.is_accepted
        assert response.is_pending == sample_invitation.is_pending


class TestTeamResponseSchema:
    """Tests for TeamResponse schema."""

    def test_from_orm_model(self, sample_team):
        """Test creating response from ORM model."""
        response = TeamResponse.model_validate(sample_team)
        assert response.id == sample_team.id
        assert response.name == sample_team.name
        assert response.org_id == sample_team.org_id

    def test_includes_is_default(self, sample_default_team):
        """Test is_default field."""
        response = TeamResponse.model_validate(sample_default_team)
        assert response.is_default is True

    def test_includes_member_count(self):
        """Test member_count field."""
        response = TeamResponse(
            id="team-123",
            org_id="org-123",
            name="Engineering",
            is_default=False,
            created_at=datetime.utcnow(),
            member_count=10,
        )
        assert response.member_count == 10
