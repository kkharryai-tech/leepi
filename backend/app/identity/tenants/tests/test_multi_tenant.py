"""
Multi-tenant isolation tests for the tenants module.

Tests verify that data is properly isolated between organizations
and that users can only access data within their organization.
"""

import os
import tempfile
from datetime import datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.platform.database.connection import Base
from app.identity.tenants.models import (
    Organization,
    Team,
    Membership,
    Invitation,
    MembershipRole,
    SubscriptionTier,
)


@pytest.fixture(scope="function")
def db_engine():
    """Create test database engine with file-based SQLite."""
    fd, db_path = tempfile.mkstemp(suffix='.db')
    os.close(fd)

    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )

    # Import all models to ensure they're registered
    from app.identity.users.models import User  # noqa: F401

    Base.metadata.create_all(engine)
    yield engine
    Base.metadata.drop_all(engine)
    engine.dispose()

    try:
        os.unlink(db_path)
    except OSError:
        pass


@pytest.fixture(scope="function")
def db_session(db_engine):
    """Create test database session."""
    SessionLocal = sessionmaker(bind=db_engine)
    session = SessionLocal()
    yield session
    session.close()


class TestOrganizationIsolation:
    """Tests for organization-level data isolation."""

    def test_organizations_are_isolated(self, db_session):
        """Test that organizations cannot access each other's data."""
        # Create two organizations
        org1 = Organization(
            id=str(uuid4()),
            name="Organization 1",
            slug="org-1",
            owner_id=str(uuid4()),
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )
        org2 = Organization(
            id=str(uuid4()),
            name="Organization 2",
            slug="org-2",
            owner_id=str(uuid4()),
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )

        db_session.add(org1)
        db_session.add(org2)
        db_session.commit()

        # Verify each organization can only be accessed by its own ID
        retrieved_org1 = db_session.query(Organization).filter(
            Organization.id == org1.id
        ).first()
        retrieved_org2 = db_session.query(Organization).filter(
            Organization.id == org2.id
        ).first()

        assert retrieved_org1.id == org1.id
        assert retrieved_org2.id == org2.id
        assert retrieved_org1.id != retrieved_org2.id

    def test_slug_uniqueness_across_organizations(self, db_session):
        """Test that slugs are unique across all organizations."""
        org1 = Organization(
            id=str(uuid4()),
            name="Organization 1",
            slug="unique-slug",
            owner_id=str(uuid4()),
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )
        db_session.add(org1)
        db_session.commit()

        # Trying to create another org with the same slug should fail
        org2 = Organization(
            id=str(uuid4()),
            name="Organization 2",
            slug="unique-slug",  # Same slug
            owner_id=str(uuid4()),
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )

        db_session.add(org2)
        with pytest.raises(Exception):  # IntegrityError
            db_session.commit()

    def test_soft_deleted_organizations_filtering(self, db_session):
        """Test that soft-deleted organizations can be filtered."""
        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="test-org",
            owner_id=str(uuid4()),
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )
        db_session.add(org)
        db_session.commit()

        # Mark as deleted
        org.soft_delete(str(uuid4()))
        db_session.commit()

        # Verify it's excluded from active organization queries
        active_orgs = db_session.query(Organization).filter(
            Organization.is_deleted == False  # noqa: E712
        ).all()
        assert org.id not in [o.id for o in active_orgs]

        # But it can still be accessed if we include deleted
        all_orgs = db_session.query(Organization).all()
        assert org.id in [o.id for o in all_orgs]


class TestTeamIsolation:
    """Tests for team-level data isolation within organizations."""

    def test_teams_are_scoped_to_organization(self, db_session):
        """Test that teams belong to a single organization."""
        # Create two organizations
        org1 = Organization(
            id=str(uuid4()),
            name="Org 1",
            slug="org-1",
            owner_id=str(uuid4()),
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )
        org2 = Organization(
            id=str(uuid4()),
            name="Org 2",
            slug="org-2",
            owner_id=str(uuid4()),
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )
        db_session.add_all([org1, org2])
        db_session.commit()

        # Create teams in each organization
        team1 = Team(
            id=str(uuid4()),
            name="Engineering",
            org_id=org1.id,
            is_default=False,
            created_at=datetime.utcnow(),
        )
        team2 = Team(
            id=str(uuid4()),
            name="Engineering",  # Same name, different org
            org_id=org2.id,
            is_default=False,
            created_at=datetime.utcnow(),
        )
        db_session.add_all([team1, team2])
        db_session.commit()

        # Verify teams are isolated by org
        org1_teams = db_session.query(Team).filter(Team.org_id == org1.id).all()
        org2_teams = db_session.query(Team).filter(Team.org_id == org2.id).all()

        assert len(org1_teams) == 1
        assert len(org2_teams) == 1
        assert org1_teams[0].id == team1.id
        assert org2_teams[0].id == team2.id

    def test_team_names_unique_within_organization(self, db_session):
        """Test that team names must be unique within an organization."""
        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="test-org",
            owner_id=str(uuid4()),
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )
        db_session.add(org)
        db_session.commit()

        team1 = Team(
            id=str(uuid4()),
            name="Engineering",
            org_id=org.id,
            is_default=False,
            created_at=datetime.utcnow(),
        )
        db_session.add(team1)
        db_session.commit()

        # Try to create another team with same name in same org
        team2 = Team(
            id=str(uuid4()),
            name="Engineering",  # Same name
            org_id=org.id,
            is_default=False,
            created_at=datetime.utcnow(),
        )
        db_session.add(team2)

        with pytest.raises(Exception):  # IntegrityError
            db_session.commit()

    def test_team_cascade_delete_with_organization(self, db_session):
        """Test that teams are deleted when organization is deleted."""
        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="test-org",
            owner_id=str(uuid4()),
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )
        db_session.add(org)
        db_session.commit()

        team = Team(
            id=str(uuid4()),
            name="Engineering",
            org_id=org.id,
            is_default=False,
            created_at=datetime.utcnow(),
        )
        db_session.add(team)
        db_session.commit()

        team_id = team.id

        # Delete the organization
        db_session.delete(org)
        db_session.commit()

        # Verify team was cascade deleted
        deleted_team = db_session.query(Team).filter(Team.id == team_id).first()
        assert deleted_team is None


class TestMembershipIsolation:
    """Tests for membership-level data isolation."""

    def test_memberships_are_scoped_to_organization(self, db_session):
        """Test that memberships are scoped to their organization."""
        user_id = str(uuid4())

        # Create two organizations
        org1 = Organization(
            id=str(uuid4()),
            name="Org 1",
            slug="org-1",
            owner_id=user_id,
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )
        org2 = Organization(
            id=str(uuid4()),
            name="Org 2",
            slug="org-2",
            owner_id=str(uuid4()),
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )
        db_session.add_all([org1, org2])
        db_session.commit()

        # Create memberships
        membership1 = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=org1.id,
            role=MembershipRole.OWNER.value,
            joined_at=datetime.utcnow(),
            created_at=datetime.utcnow(),
        )
        membership2 = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=org2.id,
            role=MembershipRole.MEMBER.value,
            joined_at=datetime.utcnow(),
            created_at=datetime.utcnow(),
        )
        db_session.add_all([membership1, membership2])
        db_session.commit()

        # Verify memberships are isolated by org
        org1_members = db_session.query(Membership).filter(
            Membership.org_id == org1.id
        ).all()
        org2_members = db_session.query(Membership).filter(
            Membership.org_id == org2.id
        ).all()

        assert len(org1_members) == 1
        assert len(org2_members) == 1
        assert org1_members[0].role == MembershipRole.OWNER.value
        assert org2_members[0].role == MembershipRole.MEMBER.value

    def test_user_can_belong_to_multiple_organizations(self, db_session):
        """Test that a user can be a member of multiple organizations."""
        user_id = str(uuid4())

        # Create multiple organizations
        orgs = []
        for i in range(3):
            org = Organization(
                id=str(uuid4()),
                name=f"Org {i}",
                slug=f"org-{i}",
                owner_id=str(uuid4()),
                is_deleted=False,
                is_personal=False,
                subscription_tier=SubscriptionTier.FREE.value,
                created_at=datetime.utcnow(),
            )
            orgs.append(org)
        db_session.add_all(orgs)
        db_session.commit()

        # Add user to all organizations
        memberships = []
        for org in orgs:
            membership = Membership(
                id=str(uuid4()),
                user_id=user_id,
                org_id=org.id,
                role=MembershipRole.MEMBER.value,
                joined_at=datetime.utcnow(),
                created_at=datetime.utcnow(),
            )
            memberships.append(membership)
        db_session.add_all(memberships)
        db_session.commit()

        # Verify user's memberships
        user_memberships = db_session.query(Membership).filter(
            Membership.user_id == user_id
        ).all()
        assert len(user_memberships) == 3

    def test_unique_user_org_membership(self, db_session):
        """Test that a user can only have one membership per organization."""
        user_id = str(uuid4())
        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="test-org",
            owner_id=user_id,
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )
        db_session.add(org)
        db_session.commit()

        membership1 = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=org.id,
            role=MembershipRole.OWNER.value,
            joined_at=datetime.utcnow(),
            created_at=datetime.utcnow(),
        )
        db_session.add(membership1)
        db_session.commit()

        # Try to create another membership for same user in same org
        membership2 = Membership(
            id=str(uuid4()),
            user_id=user_id,  # Same user
            org_id=org.id,   # Same org
            role=MembershipRole.ADMIN.value,
            joined_at=datetime.utcnow(),
            created_at=datetime.utcnow(),
        )
        db_session.add(membership2)

        with pytest.raises(Exception):  # IntegrityError
            db_session.commit()


class TestInvitationIsolation:
    """Tests for invitation-level data isolation."""

    def test_invitations_are_scoped_to_organization(self, db_session):
        """Test that invitations are scoped to their organization."""
        # Create two organizations
        org1 = Organization(
            id=str(uuid4()),
            name="Org 1",
            slug="org-1",
            owner_id=str(uuid4()),
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )
        org2 = Organization(
            id=str(uuid4()),
            name="Org 2",
            slug="org-2",
            owner_id=str(uuid4()),
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )
        db_session.add_all([org1, org2])
        db_session.commit()

        # Create invitations
        invitation1 = Invitation(
            id=str(uuid4()),
            org_id=org1.id,
            email="user@example.com",
            role=MembershipRole.MEMBER.value,
            token="token-1",
            expires_at=datetime.utcnow() + timedelta(days=7),
            created_at=datetime.utcnow(),
        )
        invitation2 = Invitation(
            id=str(uuid4()),
            org_id=org2.id,
            email="user@example.com",  # Same email, different org
            role=MembershipRole.ADMIN.value,
            token="token-2",
            expires_at=datetime.utcnow() + timedelta(days=7),
            created_at=datetime.utcnow(),
        )
        db_session.add_all([invitation1, invitation2])
        db_session.commit()

        # Verify invitations are isolated by org
        org1_invites = db_session.query(Invitation).filter(
            Invitation.org_id == org1.id
        ).all()
        org2_invites = db_session.query(Invitation).filter(
            Invitation.org_id == org2.id
        ).all()

        assert len(org1_invites) == 1
        assert len(org2_invites) == 1
        assert org1_invites[0].role == MembershipRole.MEMBER.value
        assert org2_invites[0].role == MembershipRole.ADMIN.value

    def test_unique_email_per_organization_invitation(self, db_session):
        """Test that an email can only have one pending invitation per organization."""
        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="test-org",
            owner_id=str(uuid4()),
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )
        db_session.add(org)
        db_session.commit()

        invitation1 = Invitation(
            id=str(uuid4()),
            org_id=org.id,
            email="user@example.com",
            role=MembershipRole.MEMBER.value,
            token="token-1",
            expires_at=datetime.utcnow() + timedelta(days=7),
            created_at=datetime.utcnow(),
        )
        db_session.add(invitation1)
        db_session.commit()

        # Try to create another invitation for same email in same org
        invitation2 = Invitation(
            id=str(uuid4()),
            org_id=org.id,
            email="user@example.com",  # Same email
            role=MembershipRole.ADMIN.value,
            token="token-2",
            expires_at=datetime.utcnow() + timedelta(days=7),
            created_at=datetime.utcnow(),
        )
        db_session.add(invitation2)

        with pytest.raises(Exception):  # IntegrityError
            db_session.commit()

    def test_invitation_tokens_are_globally_unique(self, db_session):
        """Test that invitation tokens are globally unique."""
        org1 = Organization(
            id=str(uuid4()),
            name="Org 1",
            slug="org-1",
            owner_id=str(uuid4()),
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )
        org2 = Organization(
            id=str(uuid4()),
            name="Org 2",
            slug="org-2",
            owner_id=str(uuid4()),
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )
        db_session.add_all([org1, org2])
        db_session.commit()

        invitation1 = Invitation(
            id=str(uuid4()),
            org_id=org1.id,
            email="user1@example.com",
            role=MembershipRole.MEMBER.value,
            token="same-token",
            expires_at=datetime.utcnow() + timedelta(days=7),
            created_at=datetime.utcnow(),
        )
        db_session.add(invitation1)
        db_session.commit()

        # Try to create invitation in different org with same token
        invitation2 = Invitation(
            id=str(uuid4()),
            org_id=org2.id,
            email="user2@example.com",
            role=MembershipRole.MEMBER.value,
            token="same-token",  # Same token
            expires_at=datetime.utcnow() + timedelta(days=7),
            created_at=datetime.utcnow(),
        )
        db_session.add(invitation2)

        with pytest.raises(Exception):  # IntegrityError
            db_session.commit()


class TestPersonalOrganizations:
    """Tests for personal organization behavior."""

    def test_personal_organization_creation(self, db_session):
        """Test creating a personal organization."""
        user_id = str(uuid4())
        org = Organization(
            id=str(uuid4()),
            name="Personal Workspace",
            slug=f"personal-{user_id[:8]}",
            owner_id=user_id,
            is_personal=True,
            is_deleted=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )
        db_session.add(org)
        db_session.commit()

        retrieved = db_session.query(Organization).filter(
            Organization.id == org.id
        ).first()
        assert retrieved.is_personal is True
        assert retrieved.owner_id == user_id

    def test_personal_org_has_single_owner(self, db_session):
        """Test that personal org should ideally have only the owner."""
        user_id = str(uuid4())
        org = Organization(
            id=str(uuid4()),
            name="Personal Workspace",
            slug=f"personal-{user_id[:8]}",
            owner_id=user_id,
            is_personal=True,
            is_deleted=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )
        db_session.add(org)
        db_session.commit()

        # Add owner membership
        membership = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=org.id,
            role=MembershipRole.OWNER.value,
            joined_at=datetime.utcnow(),
            created_at=datetime.utcnow(),
        )
        db_session.add(membership)
        db_session.commit()

        members = db_session.query(Membership).filter(
            Membership.org_id == org.id
        ).all()
        assert len(members) == 1
        assert members[0].user_id == user_id
        assert members[0].role == MembershipRole.OWNER.value


class TestMembershipCascade:
    """Tests for membership cascade delete behavior."""

    def test_membership_cascade_delete_with_organization(self, db_session):
        """Test that memberships are deleted when organization is deleted."""
        user_id = str(uuid4())
        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="test-org",
            owner_id=user_id,
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )
        db_session.add(org)
        db_session.commit()

        membership = Membership(
            id=str(uuid4()),
            user_id=user_id,
            org_id=org.id,
            role=MembershipRole.OWNER.value,
            joined_at=datetime.utcnow(),
            created_at=datetime.utcnow(),
        )
        db_session.add(membership)
        db_session.commit()

        membership_id = membership.id

        # Delete the organization
        db_session.delete(org)
        db_session.commit()

        # Verify membership was cascade deleted
        deleted_membership = db_session.query(Membership).filter(
            Membership.id == membership_id
        ).first()
        assert deleted_membership is None


class TestInvitationCascade:
    """Tests for invitation cascade delete behavior."""

    def test_invitation_cascade_delete_with_organization(self, db_session):
        """Test that invitations are deleted when organization is deleted."""
        org = Organization(
            id=str(uuid4()),
            name="Test Org",
            slug="test-org",
            owner_id=str(uuid4()),
            is_deleted=False,
            is_personal=False,
            subscription_tier=SubscriptionTier.FREE.value,
            created_at=datetime.utcnow(),
        )
        db_session.add(org)
        db_session.commit()

        invitation = Invitation(
            id=str(uuid4()),
            org_id=org.id,
            email="test@example.com",
            role=MembershipRole.MEMBER.value,
            token="test-token",
            expires_at=datetime.utcnow() + timedelta(days=7),
            created_at=datetime.utcnow(),
        )
        db_session.add(invitation)
        db_session.commit()

        invitation_id = invitation.id

        # Delete the organization
        db_session.delete(org)
        db_session.commit()

        # Verify invitation was cascade deleted
        deleted_invitation = db_session.query(Invitation).filter(
            Invitation.id == invitation_id
        ).first()
        assert deleted_invitation is None
