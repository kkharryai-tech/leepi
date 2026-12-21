"""
Unit tests for the tenants models.

Tests cover Organization, Team, Membership, Invitation models and
their helper methods, enums, and properties.
"""

from datetime import datetime, timedelta
from uuid import uuid4

from app.identity.tenants.models import (
    Organization,
    Team,
    Membership,
    Invitation,
    MembershipRole,
    SubscriptionTier,
)


class TestMembershipRoleEnum:
    """Tests for the MembershipRole enumeration."""

    def test_membership_role_values(self):
        """Test that MembershipRole has expected values."""
        assert MembershipRole.OWNER.value == "owner"
        assert MembershipRole.ADMIN.value == "admin"
        assert MembershipRole.MEMBER.value == "member"
        assert MembershipRole.VIEWER.value == "viewer"

    def test_membership_role_hierarchy(self):
        """Test role hierarchy ordering."""
        hierarchy = MembershipRole.hierarchy()
        assert hierarchy[MembershipRole.OWNER.value] == 4
        assert hierarchy[MembershipRole.ADMIN.value] == 3
        assert hierarchy[MembershipRole.MEMBER.value] == 2
        assert hierarchy[MembershipRole.VIEWER.value] == 1

    def test_can_manage_owner_manages_all(self):
        """Test that owner can manage all roles."""
        assert MembershipRole.OWNER.can_manage(MembershipRole.ADMIN) is True
        assert MembershipRole.OWNER.can_manage(MembershipRole.MEMBER) is True
        assert MembershipRole.OWNER.can_manage(MembershipRole.VIEWER) is True

    def test_can_manage_owner_cannot_manage_owner(self):
        """Test that owner cannot manage another owner."""
        assert MembershipRole.OWNER.can_manage(MembershipRole.OWNER) is False

    def test_can_manage_admin_manages_lower(self):
        """Test that admin can manage member and viewer."""
        assert MembershipRole.ADMIN.can_manage(MembershipRole.MEMBER) is True
        assert MembershipRole.ADMIN.can_manage(MembershipRole.VIEWER) is True

    def test_can_manage_admin_cannot_manage_admin_or_owner(self):
        """Test that admin cannot manage admin or owner."""
        assert MembershipRole.ADMIN.can_manage(MembershipRole.ADMIN) is False
        assert MembershipRole.ADMIN.can_manage(MembershipRole.OWNER) is False

    def test_can_manage_member_manages_viewer(self):
        """Test that member can manage viewer."""
        assert MembershipRole.MEMBER.can_manage(MembershipRole.VIEWER) is True

    def test_can_manage_member_cannot_manage_higher(self):
        """Test that member cannot manage higher roles."""
        assert MembershipRole.MEMBER.can_manage(MembershipRole.MEMBER) is False
        assert MembershipRole.MEMBER.can_manage(MembershipRole.ADMIN) is False
        assert MembershipRole.MEMBER.can_manage(MembershipRole.OWNER) is False

    def test_can_manage_viewer_cannot_manage_anyone(self):
        """Test that viewer cannot manage anyone."""
        assert MembershipRole.VIEWER.can_manage(MembershipRole.VIEWER) is False
        assert MembershipRole.VIEWER.can_manage(MembershipRole.MEMBER) is False
        assert MembershipRole.VIEWER.can_manage(MembershipRole.ADMIN) is False
        assert MembershipRole.VIEWER.can_manage(MembershipRole.OWNER) is False

    def test_is_at_least_owner(self):
        """Test is_at_least for owner role."""
        assert MembershipRole.OWNER.is_at_least(MembershipRole.OWNER) is True
        assert MembershipRole.OWNER.is_at_least(MembershipRole.ADMIN) is True
        assert MembershipRole.OWNER.is_at_least(MembershipRole.MEMBER) is True
        assert MembershipRole.OWNER.is_at_least(MembershipRole.VIEWER) is True

    def test_is_at_least_admin(self):
        """Test is_at_least for admin role."""
        assert MembershipRole.ADMIN.is_at_least(MembershipRole.OWNER) is False
        assert MembershipRole.ADMIN.is_at_least(MembershipRole.ADMIN) is True
        assert MembershipRole.ADMIN.is_at_least(MembershipRole.MEMBER) is True
        assert MembershipRole.ADMIN.is_at_least(MembershipRole.VIEWER) is True

    def test_is_at_least_member(self):
        """Test is_at_least for member role."""
        assert MembershipRole.MEMBER.is_at_least(MembershipRole.OWNER) is False
        assert MembershipRole.MEMBER.is_at_least(MembershipRole.ADMIN) is False
        assert MembershipRole.MEMBER.is_at_least(MembershipRole.MEMBER) is True
        assert MembershipRole.MEMBER.is_at_least(MembershipRole.VIEWER) is True

    def test_is_at_least_viewer(self):
        """Test is_at_least for viewer role."""
        assert MembershipRole.VIEWER.is_at_least(MembershipRole.OWNER) is False
        assert MembershipRole.VIEWER.is_at_least(MembershipRole.ADMIN) is False
        assert MembershipRole.VIEWER.is_at_least(MembershipRole.MEMBER) is False
        assert MembershipRole.VIEWER.is_at_least(MembershipRole.VIEWER) is True


class TestSubscriptionTierEnum:
    """Tests for the SubscriptionTier enumeration."""

    def test_subscription_tier_values(self):
        """Test that SubscriptionTier has expected values."""
        assert SubscriptionTier.FREE.value == "free"
        assert SubscriptionTier.STARTER.value == "starter"
        assert SubscriptionTier.PRO.value == "pro"
        assert SubscriptionTier.BUSINESS.value == "business"

    def test_subscription_tier_is_string_enum(self):
        """Test that SubscriptionTier is a string enum."""
        assert isinstance(SubscriptionTier.FREE.value, str)
        assert SubscriptionTier.FREE == "free"


class TestOrganizationModel:
    """Tests for the Organization model."""

    def test_organization_creation_with_defaults(self):
        """Test creating organization with default values.

        Note: SQLAlchemy defaults are applied at DB persistence time,
        not at object instantiation. We test explicit values here.
        """
        org = Organization(
            name="Test Org",
            slug="test-org",
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
        )
        assert org.name == "Test Org"
        assert org.slug == "test-org"
        assert org.is_deleted is False
        assert org.is_personal is False
        assert org.subscription_tier == SubscriptionTier.FREE.value

    def test_organization_creation_with_all_fields(self):
        """Test creating organization with all fields."""
        user_id = str(uuid4())
        org = Organization(
            id=str(uuid4()),
            name="Full Org",
            slug="full-org",
            logo_url="https://example.com/logo.png",
            settings={"feature_x": True},
            subscription_tier=SubscriptionTier.PRO.value,
            is_personal=True,
            owner_id=user_id,
        )
        assert org.name == "Full Org"
        assert org.slug == "full-org"
        assert org.logo_url == "https://example.com/logo.png"
        assert org.settings == {"feature_x": True}
        assert org.subscription_tier == SubscriptionTier.PRO.value
        assert org.is_personal is True
        assert org.owner_id == user_id

    def test_organization_soft_delete(self):
        """Test soft deleting an organization."""
        org = Organization(name="Test", slug="test")
        user_id = str(uuid4())

        org.soft_delete(user_id)

        assert org.is_deleted is True
        assert org.deleted_at is not None
        assert org.deleted_by_id == user_id

    def test_organization_soft_delete_without_user(self):
        """Test soft deleting without specifying user."""
        org = Organization(name="Test", slug="test")

        org.soft_delete()

        assert org.is_deleted is True
        assert org.deleted_at is not None
        assert org.deleted_by_id is None

    def test_organization_restore(self):
        """Test restoring a soft-deleted organization."""
        org = Organization(name="Test", slug="test")
        user_id = str(uuid4())
        org.soft_delete(user_id)

        org.restore()

        assert org.is_deleted is False
        assert org.deleted_at is None
        assert org.deleted_by_id is None

    def test_organization_to_dict(self):
        """Test converting organization to dictionary."""
        org_id = str(uuid4())
        user_id = str(uuid4())
        created = datetime.utcnow()
        org = Organization(
            id=org_id,
            name="Test Org",
            slug="test-org",
            logo_url="https://example.com/logo.png",
            settings={"key": "value"},
            subscription_tier=SubscriptionTier.PRO.value,
            is_personal=False,
            owner_id=user_id,
            is_deleted=False,
            created_at=created,
            updated_at=created,
        )

        result = org.to_dict()

        assert result["id"] == org_id
        assert result["name"] == "Test Org"
        assert result["slug"] == "test-org"
        assert result["logo_url"] == "https://example.com/logo.png"
        assert result["settings"] == {"key": "value"}
        assert result["subscription_tier"] == SubscriptionTier.PRO.value
        assert result["is_personal"] is False
        assert result["owner_id"] == user_id
        assert result["is_deleted"] is False
        assert "created_at" in result
        assert "updated_at" in result

    def test_organization_to_dict_handles_none_timestamps(self):
        """Test to_dict when timestamps are None."""
        org = Organization(
            name="Test",
            slug="test",
            created_at=None,
            updated_at=None,
        )

        result = org.to_dict()

        assert result["created_at"] is None
        assert result["updated_at"] is None

    def test_organization_repr(self):
        """Test organization string representation."""
        org_id = str(uuid4())
        org = Organization(
            id=org_id,
            name="Test Org",
            slug="test-org",
        )

        repr_str = repr(org)

        assert "Organization" in repr_str
        assert org_id in repr_str
        assert "Test Org" in repr_str
        assert "test-org" in repr_str


class TestTeamModel:
    """Tests for the Team model."""

    def test_team_creation_with_defaults(self):
        """Test creating team with default values.

        Note: SQLAlchemy defaults are applied at DB persistence time,
        not at object instantiation. We test explicit values here.
        """
        org_id = str(uuid4())
        team = Team(
            name="Engineering",
            org_id=org_id,
            is_default=False,
        )
        assert team.name == "Engineering"
        assert team.org_id == org_id
        assert team.is_default is False
        assert team.description is None

    def test_team_creation_with_all_fields(self):
        """Test creating team with all fields."""
        org_id = str(uuid4())
        user_id = str(uuid4())
        team = Team(
            id=str(uuid4()),
            name="Engineering",
            org_id=org_id,
            description="The engineering team",
            is_default=True,
            created_by_id=user_id,
        )
        assert team.name == "Engineering"
        assert team.org_id == org_id
        assert team.description == "The engineering team"
        assert team.is_default is True
        assert team.created_by_id == user_id

    def test_team_to_dict(self):
        """Test converting team to dictionary."""
        team_id = str(uuid4())
        org_id = str(uuid4())
        created = datetime.utcnow()
        team = Team(
            id=team_id,
            name="Engineering",
            org_id=org_id,
            description="The engineering team",
            is_default=False,
            created_at=created,
            updated_at=created,
        )

        result = team.to_dict()

        assert result["id"] == team_id
        assert result["name"] == "Engineering"
        assert result["org_id"] == org_id
        assert result["description"] == "The engineering team"
        assert result["is_default"] is False
        assert "created_at" in result
        assert "updated_at" in result

    def test_team_to_dict_handles_none_timestamps(self):
        """Test to_dict when timestamps are None."""
        team = Team(
            name="Test",
            org_id=str(uuid4()),
            created_at=None,
            updated_at=None,
        )

        result = team.to_dict()

        assert result["created_at"] is None
        assert result["updated_at"] is None

    def test_team_repr(self):
        """Test team string representation."""
        team_id = str(uuid4())
        org_id = str(uuid4())
        team = Team(
            id=team_id,
            name="Engineering",
            org_id=org_id,
        )

        repr_str = repr(team)

        assert "Team" in repr_str
        assert team_id in repr_str
        assert "Engineering" in repr_str
        assert org_id in repr_str


class TestMembershipModel:
    """Tests for the Membership model."""

    def test_membership_creation_with_defaults(self):
        """Test creating membership with default values.

        Note: SQLAlchemy defaults are applied at DB persistence time,
        not at object instantiation. We test explicit values here.
        """
        user_id = str(uuid4())
        org_id = str(uuid4())
        membership = Membership(
            user_id=user_id,
            org_id=org_id,
            role=MembershipRole.MEMBER.value,
        )
        assert membership.user_id == user_id
        assert membership.org_id == org_id
        assert membership.role == MembershipRole.MEMBER.value
        assert membership.team_id is None
        assert membership.invited_by_id is None

    def test_membership_creation_with_all_fields(self):
        """Test creating membership with all fields."""
        user_id = str(uuid4())
        org_id = str(uuid4())
        team_id = str(uuid4())
        inviter_id = str(uuid4())
        membership = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=org_id,
            team_id=team_id,
            role=MembershipRole.ADMIN.value,
            invited_by_id=inviter_id,
        )
        assert membership.user_id == user_id
        assert membership.org_id == org_id
        assert membership.team_id == team_id
        assert membership.role == MembershipRole.ADMIN.value
        assert membership.invited_by_id == inviter_id

    def test_membership_role_enum_property(self):
        """Test role_enum property returns MembershipRole enum."""
        membership = Membership(
            user_id=str(uuid4()),
            org_id=str(uuid4()),
            role=MembershipRole.ADMIN.value,
        )

        assert membership.role_enum == MembershipRole.ADMIN
        assert isinstance(membership.role_enum, MembershipRole)

    def test_membership_is_owner(self):
        """Test is_owner method."""
        owner = Membership(
            user_id=str(uuid4()),
            org_id=str(uuid4()),
            role=MembershipRole.OWNER.value,
        )
        admin = Membership(
            user_id=str(uuid4()),
            org_id=str(uuid4()),
            role=MembershipRole.ADMIN.value,
        )

        assert owner.is_owner() is True
        assert admin.is_owner() is False

    def test_membership_is_admin(self):
        """Test is_admin method (admin or higher)."""
        owner = Membership(
            user_id=str(uuid4()),
            org_id=str(uuid4()),
            role=MembershipRole.OWNER.value,
        )
        admin = Membership(
            user_id=str(uuid4()),
            org_id=str(uuid4()),
            role=MembershipRole.ADMIN.value,
        )
        member = Membership(
            user_id=str(uuid4()),
            org_id=str(uuid4()),
            role=MembershipRole.MEMBER.value,
        )

        assert owner.is_admin() is True
        assert admin.is_admin() is True
        assert member.is_admin() is False

    def test_membership_can_manage(self):
        """Test can_manage method."""
        admin = Membership(
            user_id=str(uuid4()),
            org_id=str(uuid4()),
            role=MembershipRole.ADMIN.value,
        )

        assert admin.can_manage(MembershipRole.MEMBER.value) is True
        assert admin.can_manage(MembershipRole.VIEWER.value) is True
        assert admin.can_manage(MembershipRole.ADMIN.value) is False
        assert admin.can_manage(MembershipRole.OWNER.value) is False

    def test_membership_to_dict(self):
        """Test converting membership to dictionary."""
        membership_id = str(uuid4())
        user_id = str(uuid4())
        org_id = str(uuid4())
        team_id = str(uuid4())
        inviter_id = str(uuid4())
        joined = datetime.utcnow()
        created = datetime.utcnow()
        membership = Membership(
            id=membership_id,
            user_id=user_id,
            org_id=org_id,
            team_id=team_id,
            role=MembershipRole.ADMIN.value,
            invited_by_id=inviter_id,
            joined_at=joined,
            created_at=created,
            updated_at=created,
        )

        result = membership.to_dict()

        assert result["id"] == membership_id
        assert result["user_id"] == user_id
        assert result["org_id"] == org_id
        assert result["team_id"] == team_id
        assert result["role"] == MembershipRole.ADMIN.value
        assert result["invited_by_id"] == inviter_id
        assert "joined_at" in result
        assert "created_at" in result
        assert "updated_at" in result

    def test_membership_to_dict_handles_none_timestamps(self):
        """Test to_dict when timestamps are None."""
        membership = Membership(
            user_id=str(uuid4()),
            org_id=str(uuid4()),
            joined_at=None,
            created_at=None,
            updated_at=None,
        )

        result = membership.to_dict()

        assert result["joined_at"] is None
        assert result["created_at"] is None
        assert result["updated_at"] is None

    def test_membership_repr(self):
        """Test membership string representation."""
        membership_id = str(uuid4())
        user_id = str(uuid4())
        org_id = str(uuid4())
        membership = Membership(
            id=membership_id,
            user_id=user_id,
            org_id=org_id,
            role=MembershipRole.ADMIN.value,
        )

        repr_str = repr(membership)

        assert "Membership" in repr_str
        assert membership_id in repr_str
        assert user_id in repr_str
        assert org_id in repr_str
        assert "admin" in repr_str


class TestInvitationModel:
    """Tests for the Invitation model."""

    def test_invitation_creation_with_defaults(self):
        """Test creating invitation with default values.

        Note: SQLAlchemy defaults are applied at DB persistence time,
        not at object instantiation. We test explicit values here.
        """
        org_id = str(uuid4())
        invitation = Invitation(
            org_id=org_id,
            email="test@example.com",
            token="test-token",
            expires_at=Invitation.default_expiry(),
            role=MembershipRole.MEMBER.value,
        )
        assert invitation.org_id == org_id
        assert invitation.email == "test@example.com"
        assert invitation.token == "test-token"
        assert invitation.role == MembershipRole.MEMBER.value
        assert invitation.accepted_at is None

    def test_invitation_creation_with_all_fields(self):
        """Test creating invitation with all fields."""
        org_id = str(uuid4())
        inviter_id = str(uuid4())
        expires = datetime.utcnow() + timedelta(days=14)
        invitation = Invitation(
            id=str(uuid4()),
            org_id=org_id,
            email="test@example.com",
            role=MembershipRole.ADMIN.value,
            token="test-token",
            expires_at=expires,
            invited_by_id=inviter_id,
        )
        assert invitation.email == "test@example.com"
        assert invitation.role == MembershipRole.ADMIN.value
        assert invitation.invited_by_id == inviter_id

    def test_invitation_default_expiry(self):
        """Test default expiry is 7 days from now."""
        before = datetime.utcnow()
        expiry = Invitation.default_expiry()
        after = datetime.utcnow()

        # Should be approximately 7 days from now
        assert (expiry - before) >= timedelta(days=6, hours=23)
        assert (expiry - after) <= timedelta(days=7, hours=1)

    def test_invitation_is_expired_false(self):
        """Test is_expired returns False for valid invitation."""
        invitation = Invitation(
            org_id=str(uuid4()),
            email="test@example.com",
            token="test-token",
            expires_at=datetime.utcnow() + timedelta(days=1),
        )

        assert invitation.is_expired is False

    def test_invitation_is_expired_true(self):
        """Test is_expired returns True for expired invitation."""
        invitation = Invitation(
            org_id=str(uuid4()),
            email="test@example.com",
            token="test-token",
            expires_at=datetime.utcnow() - timedelta(days=1),
        )

        assert invitation.is_expired is True

    def test_invitation_is_accepted_false(self):
        """Test is_accepted returns False for pending invitation."""
        invitation = Invitation(
            org_id=str(uuid4()),
            email="test@example.com",
            token="test-token",
            expires_at=Invitation.default_expiry(),
            accepted_at=None,
        )

        assert invitation.is_accepted is False

    def test_invitation_is_accepted_true(self):
        """Test is_accepted returns True for accepted invitation."""
        invitation = Invitation(
            org_id=str(uuid4()),
            email="test@example.com",
            token="test-token",
            expires_at=Invitation.default_expiry(),
            accepted_at=datetime.utcnow(),
        )

        assert invitation.is_accepted is True

    def test_invitation_is_pending_true(self):
        """Test is_pending returns True for valid, unaccepted invitation."""
        invitation = Invitation(
            org_id=str(uuid4()),
            email="test@example.com",
            token="test-token",
            expires_at=datetime.utcnow() + timedelta(days=1),
            accepted_at=None,
        )

        assert invitation.is_pending is True

    def test_invitation_is_pending_false_when_expired(self):
        """Test is_pending returns False for expired invitation."""
        invitation = Invitation(
            org_id=str(uuid4()),
            email="test@example.com",
            token="test-token",
            expires_at=datetime.utcnow() - timedelta(days=1),
            accepted_at=None,
        )

        assert invitation.is_pending is False

    def test_invitation_is_pending_false_when_accepted(self):
        """Test is_pending returns False for accepted invitation."""
        invitation = Invitation(
            org_id=str(uuid4()),
            email="test@example.com",
            token="test-token",
            expires_at=datetime.utcnow() + timedelta(days=1),
            accepted_at=datetime.utcnow(),
        )

        assert invitation.is_pending is False

    def test_invitation_mark_accepted(self):
        """Test mark_accepted method."""
        invitation = Invitation(
            org_id=str(uuid4()),
            email="test@example.com",
            token="test-token",
            expires_at=Invitation.default_expiry(),
        )

        assert invitation.accepted_at is None

        invitation.mark_accepted()

        assert invitation.accepted_at is not None
        assert invitation.is_accepted is True

    def test_invitation_to_dict(self):
        """Test converting invitation to dictionary."""
        invitation_id = str(uuid4())
        org_id = str(uuid4())
        inviter_id = str(uuid4())
        expires = datetime.utcnow() + timedelta(days=7)
        created = datetime.utcnow()
        invitation = Invitation(
            id=invitation_id,
            org_id=org_id,
            email="test@example.com",
            role=MembershipRole.ADMIN.value,
            token="test-token",
            expires_at=expires,
            invited_by_id=inviter_id,
            accepted_at=None,
            created_at=created,
        )

        result = invitation.to_dict()

        assert result["id"] == invitation_id
        assert result["org_id"] == org_id
        assert result["email"] == "test@example.com"
        assert result["role"] == MembershipRole.ADMIN.value
        assert result["token"] == "test-token"
        assert result["invited_by_id"] == inviter_id
        assert result["accepted_at"] is None
        assert result["is_expired"] is False
        assert result["is_accepted"] is False
        assert result["is_pending"] is True
        assert "expires_at" in result
        assert "created_at" in result

    def test_invitation_to_dict_handles_none_timestamps(self):
        """Test to_dict when timestamps are None."""
        invitation = Invitation(
            org_id=str(uuid4()),
            email="test@example.com",
            token="test-token",
            expires_at=datetime.utcnow() + timedelta(days=7),
            created_at=None,
        )

        result = invitation.to_dict()

        assert result["created_at"] is None

    def test_invitation_repr(self):
        """Test invitation string representation."""
        invitation_id = str(uuid4())
        org_id = str(uuid4())
        invitation = Invitation(
            id=invitation_id,
            org_id=org_id,
            email="test@example.com",
            token="test-token",
            expires_at=Invitation.default_expiry(),
        )

        repr_str = repr(invitation)

        assert "Invitation" in repr_str
        assert invitation_id in repr_str
        assert "test@example.com" in repr_str
        assert org_id in repr_str


class TestModelTableNames:
    """Tests for model table names."""

    def test_organization_table_name(self):
        """Test Organization has correct table name."""
        assert Organization.__tablename__ == "organizations"

    def test_team_table_name(self):
        """Test Team has correct table name."""
        assert Team.__tablename__ == "teams"

    def test_membership_table_name(self):
        """Test Membership has correct table name."""
        assert Membership.__tablename__ == "memberships"

    def test_invitation_table_name(self):
        """Test Invitation has correct table name."""
        assert Invitation.__tablename__ == "invitations"
