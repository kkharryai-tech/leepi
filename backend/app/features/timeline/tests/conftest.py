"""
Pytest fixtures for timeline module tests.
"""

import pytest
from uuid import uuid4
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

from app.features.timeline.models import (
    DocumentVersion,
    DocumentSnapshot,
    TimelineEntry,
    VersionType,
    SnapshotType,
    TimelineEntryType,
)
from app.features.timeline.repository import (
    VersionRepository,
    SnapshotRepository,
    TimelineEntryRepository,
)
from app.features.timeline.service import TimelineService
from app.platform.events import EventBus


# =============================================================================
# Basic Fixtures
# =============================================================================


@pytest.fixture
def org_id():
    """Test organization ID."""
    return str(uuid4())


@pytest.fixture
def user_id():
    """Test user ID."""
    return str(uuid4())


@pytest.fixture
def document_id():
    """Test document ID."""
    return str(uuid4())


@pytest.fixture
def user_name():
    """Test user name."""
    return "Test User"


# =============================================================================
# Model Fixtures
# =============================================================================


@pytest.fixture
def sample_version(org_id, user_id, document_id):
    """Create a sample version for testing."""
    return DocumentVersion(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        document_id=document_id,
        version_number=1,
        version_type=VersionType.AUTO,
        content="Test content for version 1",
        content_hash="abc123hash",
        title="Test Document",
        file_size=1024,
        word_count=100,
        page_count=1,
        change_summary="Initial version",
        is_current=True,
        metadata_json={},
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_versions(org_id, user_id, document_id):
    """Create multiple sample versions for testing."""
    versions = []
    for i in range(1, 6):
        version = DocumentVersion(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_number=i,
            version_type=VersionType.AUTO,
            content=f"Test content for version {i}",
            content_hash=f"hash{i}",
            title=f"Test Document v{i}",
            file_size=1024 * i,
            word_count=100 * i,
            page_count=i,
            change_summary=f"Changes in version {i}",
            is_current=(i == 5),  # Only last one is current
            metadata_json={},
            created_at=datetime.utcnow() - timedelta(days=5 - i),
        )
        versions.append(version)
    return versions


@pytest.fixture
def sample_snapshot(org_id, user_id, document_id, sample_version):
    """Create a sample snapshot for testing."""
    return DocumentSnapshot(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        document_id=document_id,
        version_id=sample_version.id,
        name="Test Snapshot",
        description="A test snapshot",
        snapshot_type=SnapshotType.MANUAL,
        is_protected=False,
        metadata_json={},
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_snapshots(org_id, user_id, document_id, sample_versions):
    """Create multiple sample snapshots for testing."""
    snapshots = []
    for i, version in enumerate(sample_versions[:3]):
        snapshot = DocumentSnapshot(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_id=version.id,
            name=f"Snapshot {i + 1}",
            description=f"Snapshot for version {version.version_number}",
            snapshot_type=SnapshotType.MANUAL if i % 2 == 0 else SnapshotType.AUTO,
            is_protected=(i == 0),  # First one is protected
            metadata_json={},
            created_at=datetime.utcnow() - timedelta(days=3 - i),
        )
        snapshots.append(snapshot)
    return snapshots


@pytest.fixture
def sample_timeline_entry(org_id, user_id, document_id, sample_version):
    """Create a sample timeline entry for testing."""
    return TimelineEntry(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        document_id=document_id,
        entry_type=TimelineEntryType.CREATED,
        description="Document created",
        version_id=sample_version.id,
        user_name="Test User",
        user_avatar=None,
        metadata_json={},
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_timeline_entries(org_id, user_id, document_id, sample_versions):
    """Create multiple timeline entries for testing."""
    entries = []
    entry_types = [
        TimelineEntryType.CREATED,
        TimelineEntryType.UPDATED,
        TimelineEntryType.SNAPSHOT,
        TimelineEntryType.UPDATED,
        TimelineEntryType.RESTORED,
    ]

    for i, (version, entry_type) in enumerate(zip(sample_versions, entry_types)):
        entry = TimelineEntry(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            entry_type=entry_type,
            description=f"Entry {i + 1}: {entry_type}",
            version_id=version.id,
            user_name="Test User",
            user_avatar=None,
            metadata_json={},
            created_at=datetime.utcnow() - timedelta(days=5 - i),
        )
        entries.append(entry)
    return entries


# =============================================================================
# Mock Repository Fixtures
# =============================================================================


@pytest.fixture
def mock_version_repo():
    """Mock version repository."""
    repo = AsyncMock(spec=VersionRepository)
    return repo


@pytest.fixture
def mock_snapshot_repo():
    """Mock snapshot repository."""
    repo = AsyncMock(spec=SnapshotRepository)
    return repo


@pytest.fixture
def mock_timeline_repo():
    """Mock timeline entry repository."""
    repo = AsyncMock(spec=TimelineEntryRepository)
    return repo


@pytest.fixture
def mock_event_bus():
    """Mock event bus."""
    bus = AsyncMock(spec=EventBus)
    bus.publish = AsyncMock()
    return bus


# =============================================================================
# Service Fixtures
# =============================================================================


@pytest.fixture
def timeline_service(
    mock_version_repo,
    mock_snapshot_repo,
    mock_timeline_repo,
    mock_event_bus,
):
    """Create timeline service with mocked dependencies."""
    return TimelineService(
        version_repo=mock_version_repo,
        snapshot_repo=mock_snapshot_repo,
        timeline_repo=mock_timeline_repo,
        event_bus=mock_event_bus,
    )


# =============================================================================
# Database Session Fixtures (for integration tests)
# =============================================================================


@pytest.fixture
def mock_db_session():
    """Mock database session."""
    session = AsyncMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    session.execute = AsyncMock()
    session.scalar = AsyncMock()
    session.commit = AsyncMock()
    return session
