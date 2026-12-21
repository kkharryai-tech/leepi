"""
Test fixtures for the notifications module.
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4
from unittest.mock import AsyncMock, MagicMock
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from app.integrations.notifications.models import (
    Notification,
    NotificationType,
    NotificationPriority,
    Base,
)
from app.integrations.notifications.repository import NotificationRepository
from app.integrations.notifications.service import NotificationService
from app.integrations.notifications.email.service import EmailService, EmailConfig, EmailProvider


# ============== Database Fixtures ==============


@pytest.fixture(scope="function")
def db_engine():
    """Create a test database engine."""
    engine = create_engine(
        "sqlite:///./test_notifications.db",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)


@pytest.fixture(scope="function")
def db_session(db_engine) -> Session:
    """Create a test database session."""
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=db_engine)
    session = TestingSessionLocal()
    yield session
    session.close()


# ============== Mock Fixtures ==============


@pytest.fixture
def mock_notification_repo():
    """Create a mock notification repository."""
    repo = AsyncMock()
    repo.create = AsyncMock()
    repo.create_bulk = AsyncMock()
    repo.get_by_id = AsyncMock()
    repo.get_by_id_and_user = AsyncMock()
    repo.list_by_user = AsyncMock(return_value=([], 0))
    repo.count_unread = AsyncMock(return_value=0)
    repo.count_unread_by_type = AsyncMock(return_value={})
    repo.mark_as_read = AsyncMock()
    repo.mark_many_as_read = AsyncMock(return_value=0)
    repo.mark_all_as_read = AsyncMock(return_value=0)
    repo.soft_delete = AsyncMock()
    repo.soft_delete_many = AsyncMock(return_value=0)
    repo.delete_expired = AsyncMock(return_value=0)
    repo.exists_recent = AsyncMock(return_value=False)
    return repo


@pytest.fixture
def mock_email_service():
    """Create a mock email service."""
    service = AsyncMock()
    service.send = AsyncMock(return_value=True)
    service.send_invitation = AsyncMock(return_value=True)
    service.send_welcome = AsyncMock(return_value=True)
    service.send_member_removed = AsyncMock(return_value=True)
    service.send_ownership_transfer = AsyncMock(return_value=True)
    service.send_role_changed = AsyncMock(return_value=True)
    return service


@pytest.fixture
def mock_event_bus():
    """Create a mock event bus."""
    bus = MagicMock()
    bus.publish = MagicMock()
    return bus


# ============== Service Fixtures ==============


@pytest.fixture
def notification_service(mock_notification_repo, mock_event_bus):
    """Create a notification service with mocked dependencies."""
    return NotificationService(
        notification_repo=mock_notification_repo,
        event_bus=mock_event_bus,
    )


@pytest.fixture
def notification_service_with_db(db_session):
    """Create a notification service with real database."""
    repo = NotificationRepository(db_session)
    return NotificationService(notification_repo=repo)


@pytest.fixture
def email_service():
    """Create an email service in console mode."""
    config = EmailConfig(provider=EmailProvider.CONSOLE)
    return EmailService(config=config)


# ============== Model Fixtures ==============


@pytest.fixture
def sample_user_id() -> str:
    """Generate a sample user ID."""
    return str(uuid4())


@pytest.fixture
def sample_org_id() -> str:
    """Generate a sample organization ID."""
    return str(uuid4())


@pytest.fixture
def sample_notification(sample_user_id) -> Notification:
    """Create a sample notification."""
    return Notification(
        id=str(uuid4()),
        user_id=sample_user_id,
        type=NotificationType.WELCOME.value,
        title="Welcome!",
        message="Welcome to Leepi.ai",
        data={"org_name": "Test Org"},
        priority=NotificationPriority.NORMAL.value,
        is_read=False,
    )


@pytest.fixture
def sample_unread_notification(sample_user_id) -> Notification:
    """Create an unread notification."""
    return Notification(
        id=str(uuid4()),
        user_id=sample_user_id,
        type=NotificationType.INVITATION_RECEIVED.value,
        title="You're Invited!",
        message="Join Test Org",
        data={"org_id": str(uuid4()), "org_name": "Test Org"},
        priority=NotificationPriority.HIGH.value,
        is_read=False,
        action_url="/invitations/test-token",
    )


@pytest.fixture
def sample_read_notification(sample_user_id) -> Notification:
    """Create a read notification."""
    notification = Notification(
        id=str(uuid4()),
        user_id=sample_user_id,
        type=NotificationType.MEMBER_ADDED.value,
        title="New Member",
        message="John joined the team",
        data={},
        priority=NotificationPriority.NORMAL.value,
        is_read=True,
        read_at=datetime.utcnow(),
    )
    return notification


@pytest.fixture
def sample_expired_notification(sample_user_id) -> Notification:
    """Create an expired notification."""
    return Notification(
        id=str(uuid4()),
        user_id=sample_user_id,
        type=NotificationType.NUDGE_INVITE_TEAM.value,
        title="Invite Your Team",
        message="Add team members",
        data={},
        priority=NotificationPriority.LOW.value,
        is_read=False,
        expires_at=datetime.utcnow() - timedelta(days=1),
    )


@pytest.fixture
def sample_notifications(sample_user_id) -> list:
    """Create a list of sample notifications."""
    return [
        Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.WELCOME.value,
            title="Welcome!",
            message="Welcome to Leepi.ai",
            data={},
            priority=NotificationPriority.NORMAL.value,
            is_read=False,
        ),
        Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.INVITATION_RECEIVED.value,
            title="Invitation",
            message="You've been invited",
            data={},
            priority=NotificationPriority.HIGH.value,
            is_read=False,
        ),
        Notification(
            id=str(uuid4()),
            user_id=sample_user_id,
            type=NotificationType.MEMBER_ADDED.value,
            title="Member Added",
            message="New member joined",
            data={},
            priority=NotificationPriority.NORMAL.value,
            is_read=True,
            read_at=datetime.utcnow(),
        ),
    ]


# ============== Pagination Fixture ==============


@pytest.fixture
def pagination_params():
    """Create pagination parameters."""
    from app.platform.utils.pagination import PaginationParams
    return PaginationParams(page=1, per_page=20)
