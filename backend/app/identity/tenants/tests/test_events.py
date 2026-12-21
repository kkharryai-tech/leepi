"""
Unit tests for the tenants domain events.

Tests cover all domain events emitted by the tenants module.
"""

from uuid import uuid4

from app.identity.tenants.events import (
    # Organization events
    OrganizationCreated,
    OrganizationUpdated,
    OrganizationDeleted,
    # Team events
    TeamCreated,
    TeamUpdated,
    TeamDeleted,
    # Member events
    MemberAdded,
    MemberRemoved,
    MemberRoleChanged,
    OwnershipTransferred,
    # Invitation events
    InvitationSent,
    InvitationAccepted,
    InvitationCancelled,
    InvitationExpired,
)


class TestOrganizationCreatedEvent:
    """Tests for the OrganizationCreated event."""

    def test_organization_created_event_type(self):
        """Test event type property."""
        event = OrganizationCreated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            name="Test Org",
            slug="test-org",
        )
        assert event.event_type == "organization.created"

    def test_organization_created_with_all_fields(self):
        """Test creating event with all fields."""
        org_id = str(uuid4())
        user_id = str(uuid4())
        event = OrganizationCreated(
            org_id=org_id,
            user_id=user_id,
            name="Test Org",
            slug="test-org",
            is_personal=True,
            subscription_tier="pro",
        )
        assert event.org_id == org_id
        assert event.user_id == user_id
        assert event.name == "Test Org"
        assert event.slug == "test-org"
        assert event.is_personal is True
        assert event.subscription_tier == "pro"

    def test_organization_created_default_values(self):
        """Test default values for optional fields."""
        event = OrganizationCreated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.name == ""
        assert event.slug == ""
        assert event.is_personal is False
        assert event.subscription_tier == "free"


class TestOrganizationUpdatedEvent:
    """Tests for the OrganizationUpdated event."""

    def test_organization_updated_event_type(self):
        """Test event type property."""
        event = OrganizationUpdated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.event_type == "organization.updated"

    def test_organization_updated_with_changes(self):
        """Test creating event with change tracking."""
        event = OrganizationUpdated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            changed_fields=["name", "logo_url"],
            old_values={"name": "Old Name", "logo_url": None},
            new_values={"name": "New Name", "logo_url": "https://example.com/logo.png"},
        )
        assert event.changed_fields == ["name", "logo_url"]
        assert event.old_values == {"name": "Old Name", "logo_url": None}
        assert event.new_values == {"name": "New Name", "logo_url": "https://example.com/logo.png"}

    def test_organization_updated_default_values(self):
        """Test default values for change tracking fields."""
        event = OrganizationUpdated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.changed_fields == []
        assert event.old_values == {}
        assert event.new_values == {}


class TestOrganizationDeletedEvent:
    """Tests for the OrganizationDeleted event."""

    def test_organization_deleted_event_type(self):
        """Test event type property."""
        event = OrganizationDeleted(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.event_type == "organization.deleted"

    def test_organization_deleted_with_all_fields(self):
        """Test creating event with all fields."""
        deleted_by = str(uuid4())
        event = OrganizationDeleted(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            name="Test Org",
            slug="test-org",
            deleted_by=deleted_by,
            deletion_reason="Account closed by user",
        )
        assert event.name == "Test Org"
        assert event.slug == "test-org"
        assert event.deleted_by == deleted_by
        assert event.deletion_reason == "Account closed by user"

    def test_organization_deleted_default_values(self):
        """Test default values for optional fields."""
        event = OrganizationDeleted(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.name == ""
        assert event.slug == ""
        assert event.deleted_by is None
        assert event.deletion_reason is None


class TestTeamCreatedEvent:
    """Tests for the TeamCreated event."""

    def test_team_created_event_type(self):
        """Test event type property."""
        event = TeamCreated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.event_type == "team.created"

    def test_team_created_with_all_fields(self):
        """Test creating event with all fields."""
        team_id = str(uuid4())
        event = TeamCreated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            team_id=team_id,
            name="Engineering",
            is_default=False,
        )
        assert event.team_id == team_id
        assert event.name == "Engineering"
        assert event.is_default is False

    def test_team_created_default_team(self):
        """Test creating event for default team."""
        event = TeamCreated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            team_id=str(uuid4()),
            name="General",
            is_default=True,
        )
        assert event.is_default is True

    def test_team_created_default_values(self):
        """Test default values for optional fields."""
        event = TeamCreated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.team_id == ""
        assert event.name == ""
        assert event.is_default is False


class TestTeamUpdatedEvent:
    """Tests for the TeamUpdated event."""

    def test_team_updated_event_type(self):
        """Test event type property."""
        event = TeamUpdated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.event_type == "team.updated"

    def test_team_updated_with_changes(self):
        """Test creating event with change tracking."""
        team_id = str(uuid4())
        event = TeamUpdated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            team_id=team_id,
            changed_fields=["name", "description"],
            old_values={"name": "Old Team", "description": None},
            new_values={"name": "New Team", "description": "A great team"},
        )
        assert event.team_id == team_id
        assert event.changed_fields == ["name", "description"]
        assert event.old_values == {"name": "Old Team", "description": None}
        assert event.new_values == {"name": "New Team", "description": "A great team"}

    def test_team_updated_default_values(self):
        """Test default values for change tracking fields."""
        event = TeamUpdated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.team_id == ""
        assert event.changed_fields == []
        assert event.old_values == {}
        assert event.new_values == {}


class TestTeamDeletedEvent:
    """Tests for the TeamDeleted event."""

    def test_team_deleted_event_type(self):
        """Test event type property."""
        event = TeamDeleted(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.event_type == "team.deleted"

    def test_team_deleted_with_all_fields(self):
        """Test creating event with all fields."""
        team_id = str(uuid4())
        event = TeamDeleted(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            team_id=team_id,
            name="Engineering",
            members_reassigned=5,
        )
        assert event.team_id == team_id
        assert event.name == "Engineering"
        assert event.members_reassigned == 5

    def test_team_deleted_default_values(self):
        """Test default values for optional fields."""
        event = TeamDeleted(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.team_id == ""
        assert event.name == ""
        assert event.members_reassigned == 0


class TestMemberAddedEvent:
    """Tests for the MemberAdded event."""

    def test_member_added_event_type(self):
        """Test event type property."""
        event = MemberAdded(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.event_type == "member.added"

    def test_member_added_with_all_fields(self):
        """Test creating event with all fields."""
        member_id = str(uuid4())
        inviter_id = str(uuid4())
        event = MemberAdded(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            member_user_id=member_id,
            role="admin",
            invited_by=inviter_id,
            via_invitation=True,
        )
        assert event.member_user_id == member_id
        assert event.role == "admin"
        assert event.invited_by == inviter_id
        assert event.via_invitation is True

    def test_member_added_direct_addition(self):
        """Test member added without invitation."""
        event = MemberAdded(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            member_user_id=str(uuid4()),
            role="member",
            via_invitation=False,
        )
        assert event.via_invitation is False

    def test_member_added_default_values(self):
        """Test default values for optional fields."""
        event = MemberAdded(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.member_user_id == ""
        assert event.role == "member"
        assert event.invited_by is None
        assert event.via_invitation is False


class TestMemberRemovedEvent:
    """Tests for the MemberRemoved event."""

    def test_member_removed_event_type(self):
        """Test event type property."""
        event = MemberRemoved(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.event_type == "member.removed"

    def test_member_removed_with_all_fields(self):
        """Test creating event with all fields."""
        member_id = str(uuid4())
        removed_by = str(uuid4())
        event = MemberRemoved(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            member_user_id=member_id,
            removed_by=removed_by,
            removal_reason="Left the company",
        )
        assert event.member_user_id == member_id
        assert event.removed_by == removed_by
        assert event.removal_reason == "Left the company"

    def test_member_removed_default_values(self):
        """Test default values for optional fields."""
        event = MemberRemoved(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.member_user_id == ""
        assert event.removed_by is None
        assert event.removal_reason is None


class TestMemberRoleChangedEvent:
    """Tests for the MemberRoleChanged event."""

    def test_member_role_changed_event_type(self):
        """Test event type property."""
        event = MemberRoleChanged(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.event_type == "member.role_changed"

    def test_member_role_changed_with_all_fields(self):
        """Test creating event with all fields."""
        member_id = str(uuid4())
        changed_by = str(uuid4())
        event = MemberRoleChanged(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            member_user_id=member_id,
            old_role="member",
            new_role="admin",
            changed_by=changed_by,
        )
        assert event.member_user_id == member_id
        assert event.old_role == "member"
        assert event.new_role == "admin"
        assert event.changed_by == changed_by

    def test_member_role_changed_promotion(self):
        """Test role promotion event."""
        event = MemberRoleChanged(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            member_user_id=str(uuid4()),
            old_role="viewer",
            new_role="member",
        )
        assert event.old_role == "viewer"
        assert event.new_role == "member"

    def test_member_role_changed_demotion(self):
        """Test role demotion event."""
        event = MemberRoleChanged(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            member_user_id=str(uuid4()),
            old_role="admin",
            new_role="member",
        )
        assert event.old_role == "admin"
        assert event.new_role == "member"

    def test_member_role_changed_default_values(self):
        """Test default values for optional fields."""
        event = MemberRoleChanged(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.member_user_id == ""
        assert event.old_role == ""
        assert event.new_role == ""
        assert event.changed_by is None


class TestOwnershipTransferredEvent:
    """Tests for the OwnershipTransferred event."""

    def test_ownership_transferred_event_type(self):
        """Test event type property."""
        event = OwnershipTransferred(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.event_type == "organization.ownership_transferred"

    def test_ownership_transferred_with_all_fields(self):
        """Test creating event with all fields."""
        old_owner = str(uuid4())
        new_owner = str(uuid4())
        transferred_by = str(uuid4())
        event = OwnershipTransferred(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            old_owner_id=old_owner,
            new_owner_id=new_owner,
            transferred_by=transferred_by,
        )
        assert event.old_owner_id == old_owner
        assert event.new_owner_id == new_owner
        assert event.transferred_by == transferred_by

    def test_ownership_transferred_default_values(self):
        """Test default values for optional fields."""
        event = OwnershipTransferred(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.old_owner_id == ""
        assert event.new_owner_id == ""
        assert event.transferred_by is None


class TestInvitationSentEvent:
    """Tests for the InvitationSent event."""

    def test_invitation_sent_event_type(self):
        """Test event type property."""
        event = InvitationSent(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.event_type == "invitation.sent"

    def test_invitation_sent_with_all_fields(self):
        """Test creating event with all fields."""
        invitation_id = str(uuid4())
        inviter_id = str(uuid4())
        event = InvitationSent(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            invitation_id=invitation_id,
            email="new@example.com",
            role="admin",
            invited_by=inviter_id,
            expires_at="2026-01-23T12:00:00Z",
        )
        assert event.invitation_id == invitation_id
        assert event.email == "new@example.com"
        assert event.role == "admin"
        assert event.invited_by == inviter_id
        assert event.expires_at == "2026-01-23T12:00:00Z"

    def test_invitation_sent_default_values(self):
        """Test default values for optional fields."""
        event = InvitationSent(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.invitation_id == ""
        assert event.email == ""
        assert event.role == "member"
        assert event.invited_by is None
        assert event.expires_at is None


class TestInvitationAcceptedEvent:
    """Tests for the InvitationAccepted event."""

    def test_invitation_accepted_event_type(self):
        """Test event type property."""
        event = InvitationAccepted(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.event_type == "invitation.accepted"

    def test_invitation_accepted_with_all_fields(self):
        """Test creating event with all fields."""
        invitation_id = str(uuid4())
        accepted_by = str(uuid4())
        event = InvitationAccepted(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            invitation_id=invitation_id,
            email="accepted@example.com",
            accepted_by_user_id=accepted_by,
            role="member",
        )
        assert event.invitation_id == invitation_id
        assert event.email == "accepted@example.com"
        assert event.accepted_by_user_id == accepted_by
        assert event.role == "member"

    def test_invitation_accepted_default_values(self):
        """Test default values for optional fields."""
        event = InvitationAccepted(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.invitation_id == ""
        assert event.email == ""
        assert event.accepted_by_user_id == ""
        assert event.role == ""


class TestInvitationCancelledEvent:
    """Tests for the InvitationCancelled event."""

    def test_invitation_cancelled_event_type(self):
        """Test event type property."""
        event = InvitationCancelled(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.event_type == "invitation.cancelled"

    def test_invitation_cancelled_with_all_fields(self):
        """Test creating event with all fields."""
        invitation_id = str(uuid4())
        cancelled_by = str(uuid4())
        event = InvitationCancelled(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            invitation_id=invitation_id,
            email="cancelled@example.com",
            cancelled_by=cancelled_by,
        )
        assert event.invitation_id == invitation_id
        assert event.email == "cancelled@example.com"
        assert event.cancelled_by == cancelled_by

    def test_invitation_cancelled_default_values(self):
        """Test default values for optional fields."""
        event = InvitationCancelled(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.invitation_id == ""
        assert event.email == ""
        assert event.cancelled_by is None


class TestInvitationExpiredEvent:
    """Tests for the InvitationExpired event."""

    def test_invitation_expired_event_type(self):
        """Test event type property."""
        event = InvitationExpired(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.event_type == "invitation.expired"

    def test_invitation_expired_with_all_fields(self):
        """Test creating event with all fields."""
        invitation_id = str(uuid4())
        event = InvitationExpired(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            invitation_id=invitation_id,
            email="expired@example.com",
        )
        assert event.invitation_id == invitation_id
        assert event.email == "expired@example.com"

    def test_invitation_expired_default_values(self):
        """Test default values for optional fields."""
        event = InvitationExpired(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )
        assert event.invitation_id == ""
        assert event.email == ""


class TestEventInheritance:
    """Tests for event inheritance and base class properties."""

    def test_all_events_have_org_id(self):
        """Test that all tenant events have org_id."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        events = [
            OrganizationCreated(org_id=org_id, user_id=user_id),
            OrganizationUpdated(org_id=org_id, user_id=user_id),
            OrganizationDeleted(org_id=org_id, user_id=user_id),
            TeamCreated(org_id=org_id, user_id=user_id),
            TeamUpdated(org_id=org_id, user_id=user_id),
            TeamDeleted(org_id=org_id, user_id=user_id),
            MemberAdded(org_id=org_id, user_id=user_id),
            MemberRemoved(org_id=org_id, user_id=user_id),
            MemberRoleChanged(org_id=org_id, user_id=user_id),
            OwnershipTransferred(org_id=org_id, user_id=user_id),
            InvitationSent(org_id=org_id, user_id=user_id),
            InvitationAccepted(org_id=org_id, user_id=user_id),
            InvitationCancelled(org_id=org_id, user_id=user_id),
            InvitationExpired(org_id=org_id, user_id=user_id),
        ]

        for event in events:
            assert event.org_id == org_id

    def test_all_events_have_user_id(self):
        """Test that all tenant events have user_id."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        events = [
            OrganizationCreated(org_id=org_id, user_id=user_id),
            OrganizationUpdated(org_id=org_id, user_id=user_id),
            OrganizationDeleted(org_id=org_id, user_id=user_id),
            TeamCreated(org_id=org_id, user_id=user_id),
            TeamUpdated(org_id=org_id, user_id=user_id),
            TeamDeleted(org_id=org_id, user_id=user_id),
            MemberAdded(org_id=org_id, user_id=user_id),
            MemberRemoved(org_id=org_id, user_id=user_id),
            MemberRoleChanged(org_id=org_id, user_id=user_id),
            OwnershipTransferred(org_id=org_id, user_id=user_id),
            InvitationSent(org_id=org_id, user_id=user_id),
            InvitationAccepted(org_id=org_id, user_id=user_id),
            InvitationCancelled(org_id=org_id, user_id=user_id),
            InvitationExpired(org_id=org_id, user_id=user_id),
        ]

        for event in events:
            assert event.user_id == user_id

    def test_all_events_have_event_type(self):
        """Test that all tenant events have unique event_type."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        events = [
            OrganizationCreated(org_id=org_id, user_id=user_id),
            OrganizationUpdated(org_id=org_id, user_id=user_id),
            OrganizationDeleted(org_id=org_id, user_id=user_id),
            TeamCreated(org_id=org_id, user_id=user_id),
            TeamUpdated(org_id=org_id, user_id=user_id),
            TeamDeleted(org_id=org_id, user_id=user_id),
            MemberAdded(org_id=org_id, user_id=user_id),
            MemberRemoved(org_id=org_id, user_id=user_id),
            MemberRoleChanged(org_id=org_id, user_id=user_id),
            OwnershipTransferred(org_id=org_id, user_id=user_id),
            InvitationSent(org_id=org_id, user_id=user_id),
            InvitationAccepted(org_id=org_id, user_id=user_id),
            InvitationCancelled(org_id=org_id, user_id=user_id),
            InvitationExpired(org_id=org_id, user_id=user_id),
        ]

        event_types = [event.event_type for event in events]

        # All event types should be unique
        assert len(event_types) == len(set(event_types))

        # All event types should be non-empty strings
        for event_type in event_types:
            assert isinstance(event_type, str)
            assert len(event_type) > 0

    def test_event_types_follow_naming_convention(self):
        """Test that event types follow resource.action naming convention."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        events = [
            OrganizationCreated(org_id=org_id, user_id=user_id),
            OrganizationUpdated(org_id=org_id, user_id=user_id),
            OrganizationDeleted(org_id=org_id, user_id=user_id),
            TeamCreated(org_id=org_id, user_id=user_id),
            TeamUpdated(org_id=org_id, user_id=user_id),
            TeamDeleted(org_id=org_id, user_id=user_id),
            MemberAdded(org_id=org_id, user_id=user_id),
            MemberRemoved(org_id=org_id, user_id=user_id),
            MemberRoleChanged(org_id=org_id, user_id=user_id),
            OwnershipTransferred(org_id=org_id, user_id=user_id),
            InvitationSent(org_id=org_id, user_id=user_id),
            InvitationAccepted(org_id=org_id, user_id=user_id),
            InvitationCancelled(org_id=org_id, user_id=user_id),
            InvitationExpired(org_id=org_id, user_id=user_id),
        ]

        for event in events:
            event_type = event.event_type
            # Should follow resource.action format (with possible underscore in action)
            assert "." in event_type, f"Event type {event_type} should contain a dot"
            parts = event_type.split(".")
            assert len(parts) >= 2, f"Event type {event_type} should have at least 2 parts"
