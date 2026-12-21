"""
Pytest fixtures for the tenants module tests.

Provides common fixtures for models, mocks, and database setup.
"""

import pytest
import os
import tempfile
from unittest.mock import AsyncMock, MagicMock
from datetime import datetime, timedelta
from uuid import uuid4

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
from app.identity.tenants.service import TenantService
from app.identity.tenants.repository import (
    OrganizationRepository,
    TeamRepository,
    MembershipRepository,
    InvitationRepository,
)


# ============== Database Fixtures ==============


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


# ============== Mock Repository Fixtures ==============


@pytest.fixture
def mock_org_repo():
    """Create mocked organization repository."""
    return AsyncMock()


@pytest.fixture
def mock_team_repo():
    """Create mocked team repository."""
    return AsyncMock()


@pytest.fixture
def mock_membership_repo():
    """Create mocked membership repository."""
    return AsyncMock()


@pytest.fixture
def mock_invitation_repo():
    """Create mocked invitation repository."""
    return AsyncMock()


@pytest.fixture
def mock_event_bus():
    """Create mocked event bus."""
    return MagicMock()


# ============== Service Fixtures ==============


@pytest.fixture
def tenant_service(
    mock_org_repo,
    mock_team_repo,
    mock_membership_repo,
    mock_invitation_repo,
    mock_event_bus,
):
    """Create TenantService with mocked dependencies."""
    return TenantService(
        org_repo=mock_org_repo,
        team_repo=mock_team_repo,
        membership_repo=mock_membership_repo,
        invitation_repo=mock_invitation_repo,
        event_bus=mock_event_bus,
    )


@pytest.fixture
def tenant_service_with_db(db_session):
    """Create TenantService with real database repositories."""
    return TenantService(
        org_repo=OrganizationRepository(db_session),
        team_repo=TeamRepository(db_session),
        membership_repo=MembershipRepository(db_session),
        invitation_repo=InvitationRepository(db_session),
    )


# ============== Model Fixtures ==============


@pytest.fixture
def sample_user_id():
    """Generate a sample user ID."""
    return str(uuid4())


@pytest.fixture
def sample_organization(sample_user_id):
    """Create a sample organization model."""
    return Organization(
        id=str(uuid4()),
        name="Test Organization",
        slug="test-org",
        logo_url=None,
        settings={},
        subscription_tier=SubscriptionTier.FREE.value,
        is_personal=False,
        owner_id=sample_user_id,
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_personal_organization(sample_user_id):
    """Create a sample personal organization model."""
    return Organization(
        id=str(uuid4()),
        name="Personal Workspace",
        slug="personal-workspace",
        logo_url=None,
        settings={},
        subscription_tier=SubscriptionTier.FREE.value,
        is_personal=True,
        owner_id=sample_user_id,
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_team(sample_organization):
    """Create a sample team model."""
    return Team(
        id=str(uuid4()),
        org_id=sample_organization.id,
        name="Engineering",
        description="Engineering team",
        is_default=False,
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_default_team(sample_organization):
    """Create a sample default team model."""
    return Team(
        id=str(uuid4()),
        org_id=sample_organization.id,
        name="General",
        description="Default team",
        is_default=True,
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_owner_membership(sample_organization, sample_user_id, sample_default_team):
    """Create a sample owner membership model."""
    return Membership(
        id=str(uuid4()),
        user_id=sample_user_id,
        org_id=sample_organization.id,
        team_id=sample_default_team.id,
        role=MembershipRole.OWNER.value,
        invited_by_id=None,
        joined_at=datetime.utcnow(),
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_admin_membership(sample_organization, sample_default_team):
    """Create a sample admin membership model."""
    return Membership(
        id=str(uuid4()),
        user_id=str(uuid4()),
        org_id=sample_organization.id,
        team_id=sample_default_team.id,
        role=MembershipRole.ADMIN.value,
        invited_by_id=None,
        joined_at=datetime.utcnow(),
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_member_membership(sample_organization, sample_default_team):
    """Create a sample member membership model."""
    return Membership(
        id=str(uuid4()),
        user_id=str(uuid4()),
        org_id=sample_organization.id,
        team_id=sample_default_team.id,
        role=MembershipRole.MEMBER.value,
        invited_by_id=None,
        joined_at=datetime.utcnow(),
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_viewer_membership(sample_organization, sample_default_team):
    """Create a sample viewer membership model."""
    return Membership(
        id=str(uuid4()),
        user_id=str(uuid4()),
        org_id=sample_organization.id,
        team_id=sample_default_team.id,
        role=MembershipRole.VIEWER.value,
        invited_by_id=None,
        joined_at=datetime.utcnow(),
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_invitation(sample_organization, sample_user_id):
    """Create a sample invitation model."""
    return Invitation(
        id=str(uuid4()),
        org_id=sample_organization.id,
        email="invitee@example.com",
        role=MembershipRole.MEMBER.value,
        token="test-token-12345",
        expires_at=datetime.utcnow() + timedelta(days=7),
        invited_by_id=sample_user_id,
        accepted_at=None,
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_expired_invitation(sample_organization, sample_user_id):
    """Create a sample expired invitation model."""
    return Invitation(
        id=str(uuid4()),
        org_id=sample_organization.id,
        email="expired@example.com",
        role=MembershipRole.MEMBER.value,
        token="expired-token-12345",
        expires_at=datetime.utcnow() - timedelta(days=1),
        invited_by_id=sample_user_id,
        accepted_at=None,
        created_at=datetime.utcnow() - timedelta(days=8),
    )


@pytest.fixture
def sample_accepted_invitation(sample_organization, sample_user_id):
    """Create a sample accepted invitation model."""
    return Invitation(
        id=str(uuid4()),
        org_id=sample_organization.id,
        email="accepted@example.com",
        role=MembershipRole.MEMBER.value,
        token="accepted-token-12345",
        expires_at=datetime.utcnow() + timedelta(days=7),
        invited_by_id=sample_user_id,
        accepted_at=datetime.utcnow() - timedelta(hours=1),
        created_at=datetime.utcnow() - timedelta(days=2),
    )
