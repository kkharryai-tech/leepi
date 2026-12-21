"""
Tests for timeline router endpoints.
"""

import pytest
from datetime import datetime
from unittest.mock import AsyncMock, patch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.features.timeline.router import router
from app.features.timeline.models import (
    DocumentVersion,
    DocumentSnapshot,
    TimelineEntry,
    VersionType,
    SnapshotType,
    TimelineEntryType,
)
from app.features.timeline.schemas import RestoreResultResponse, DocumentVersionResponse
from app.features.timeline.dependencies import get_timeline_service, get_current_user, CurrentUser
from app.platform.exceptions import NotFoundError, ConflictError


@pytest.fixture
def app():
    """Create test FastAPI application."""
    test_app = FastAPI()
    test_app.include_router(router)
    return test_app


@pytest.fixture
def mock_service():
    """Create mock timeline service."""
    return AsyncMock()


@pytest.fixture
def mock_user():
    """Create mock current user."""
    return CurrentUser(
        user_id="test-user-id",
        org_id="test-org-id",
        user_name="Test User",
        email="test@example.com",
    )


@pytest.fixture
def client(app, mock_service, mock_user):
    """Create test client with mocked dependencies."""
    app.dependency_overrides[get_timeline_service] = lambda: mock_service
    app.dependency_overrides[get_current_user] = lambda: mock_user
    return TestClient(app)


class TestTimelineEndpoints:
    """Tests for timeline endpoints."""

    def test_get_timeline_200(self, client, mock_service):
        """GET /timeline/documents/{id} returns timeline."""
        entries = [
            TimelineEntry(
                id="e1",
                org_id="test-org-id",
                document_id="doc-1",
                entry_type=TimelineEntryType.CREATED,
                description="Document created",
                created_at=datetime.utcnow(),
            ),
        ]
        mock_service.get_timeline.return_value = (entries, 1)

        response = client.get("/api/v1/timeline/documents/doc-1")

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        assert len(data["items"]) == 1

    def test_get_timeline_paginated(self, client, mock_service):
        """Supports pagination."""
        mock_service.get_timeline.return_value = ([], 100)

        response = client.get("/api/v1/timeline/documents/doc-1?page=2&page_size=10")

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 100
        assert data["page"] == 2
        assert data["page_size"] == 10
        assert data["has_more"] is True

    def test_get_timeline_filtered(self, client, mock_service):
        """Filters by entry type."""
        mock_service.get_timeline.return_value = ([], 0)

        response = client.get("/api/v1/timeline/documents/doc-1?entry_types=created,updated")

        assert response.status_code == 200
        mock_service.get_timeline.assert_called_once()
        call_kwargs = mock_service.get_timeline.call_args[1]
        assert "created" in call_kwargs["entry_types"]
        assert "updated" in call_kwargs["entry_types"]

    def test_get_timeline_stats_200(self, client, mock_service):
        """GET /timeline/documents/{id}/stats returns stats."""
        from app.features.timeline.schemas import TimelineStatsResponse
        mock_service.get_timeline_stats.return_value = TimelineStatsResponse(
            document_id="doc-1",
            total_versions=10,
            total_snapshots=3,
            total_timeline_entries=25,
            current_version_number=10,
            oldest_version_date=datetime.utcnow(),
            latest_version_date=datetime.utcnow(),
            protected_snapshots_count=1,
            average_changes_per_day=0.5,
        )

        response = client.get("/api/v1/timeline/documents/doc-1/stats")

        assert response.status_code == 200
        data = response.json()
        assert data["total_versions"] == 10


class TestVersionEndpoints:
    """Tests for version endpoints."""

    def test_list_versions_200(self, client, mock_service):
        """GET /timeline/documents/{id}/versions returns versions."""
        versions = [
            DocumentVersion(
                id="v1",
                org_id="test-org-id",
                document_id="doc-1",
                version_number=1,
                version_type=VersionType.AUTO,
                content_hash="hash",
                is_current=True,
                created_at=datetime.utcnow(),
            ),
        ]
        mock_service.list_versions.return_value = (versions, 1)

        response = client.get("/api/v1/timeline/documents/doc-1/versions")

        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 1

    def test_get_version_200(self, client, mock_service):
        """GET /timeline/versions/{id} returns version."""
        version = DocumentVersion(
            id="v1",
            org_id="test-org-id",
            document_id="doc-1",
            version_number=1,
            version_type=VersionType.AUTO,
            content_hash="hash",
            is_current=True,
            created_at=datetime.utcnow(),
        )
        mock_service.get_version.return_value = version

        response = client.get("/api/v1/timeline/versions/v1")

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "v1"

    def test_get_version_404(self, client, mock_service):
        """Returns 404 for non-existent version."""
        mock_service.get_version.side_effect = NotFoundError("Version not found")

        response = client.get("/api/v1/timeline/versions/non-existent")

        assert response.status_code == 404

    def test_get_version_content_200(self, client, mock_service):
        """GET /timeline/versions/{id}/content returns content."""
        version = DocumentVersion(
            id="v1",
            org_id="test-org-id",
            document_id="doc-1",
            version_number=1,
            version_type=VersionType.AUTO,
            content="Full document content here",
            content_hash="hash",
            is_current=True,
            created_at=datetime.utcnow(),
        )
        mock_service.get_version.return_value = version

        response = client.get("/api/v1/timeline/versions/v1/content")

        assert response.status_code == 200
        data = response.json()
        assert data["content"] == "Full document content here"

    def test_restore_version_200(self, client, mock_service):
        """POST /timeline/versions/{id}/restore restores version."""
        now = datetime.utcnow()
        mock_service.get_version.return_value = DocumentVersion(
            id="v1",
            org_id="test-org-id",
            document_id="doc-1",
            version_number=1,
            version_type=VersionType.AUTO,
            content_hash="hash",
            is_current=False,
            created_at=now,
        )
        mock_service.restore_version.return_value = RestoreResultResponse(
            success=True,
            new_version=DocumentVersionResponse(
                id="v3",
                document_id="doc-1",
                version_number=3,
                version_type="restore",
                content_hash="hash",
                is_current=True,
                created_at=now,
            ),
            pre_restore_snapshot=None,
            restored_from_version=DocumentVersionResponse(
                id="v1",
                document_id="doc-1",
                version_number=1,
                version_type="auto",
                content_hash="hash",
                is_current=False,
                created_at=now,
            ),
            message="Restored successfully",
        )

        response = client.post(
            "/api/v1/timeline/versions/v1/restore",
            json={"version_id": "v1", "reason": "Undo changes"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True

    def test_compare_versions_200(self, client, mock_service):
        """POST /timeline/compare returns comparison."""
        from app.features.timeline.schemas import VersionComparisonResponse
        now = datetime.utcnow()
        mock_service.compare_versions.return_value = VersionComparisonResponse(
            version_a=DocumentVersionResponse(
                id="v1",
                document_id="doc-1",
                version_number=1,
                version_type="auto",
                content_hash="hash1",
                is_current=False,
                created_at=now,
            ),
            version_b=DocumentVersionResponse(
                id="v2",
                document_id="doc-1",
                version_number=2,
                version_type="auto",
                content_hash="hash2",
                is_current=True,
                created_at=now,
            ),
            changes={"title_changed": True},
            diff_summary="5 additions, 2 deletions",
            additions=5,
            deletions=2,
            modifications=0,
        )

        response = client.post(
            "/api/v1/timeline/compare",
            json={"version_a_id": "v1", "version_b_id": "v2"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["additions"] == 5
        assert data["deletions"] == 2


class TestSnapshotEndpoints:
    """Tests for snapshot endpoints."""

    def test_list_snapshots_200(self, client, mock_service):
        """GET /timeline/documents/{id}/snapshots returns snapshots."""
        snapshots = [
            DocumentSnapshot(
                id="s1",
                org_id="test-org-id",
                document_id="doc-1",
                version_id="v1",
                name="Snapshot 1",
                snapshot_type=SnapshotType.MANUAL,
                is_protected=False,
                created_at=datetime.utcnow(),
            ),
        ]
        mock_service.list_snapshots.return_value = (snapshots, 1)

        response = client.get("/api/v1/timeline/documents/doc-1/snapshots")

        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 1

    def test_create_snapshot_201(self, client, mock_service):
        """POST /timeline/documents/{id}/snapshots creates snapshot."""
        snapshot = DocumentSnapshot(
            id="s1",
            org_id="test-org-id",
            document_id="doc-1",
            version_id="v1",
            name="My Snapshot",
            description="Test snapshot",
            snapshot_type=SnapshotType.MANUAL,
            is_protected=True,
            created_at=datetime.utcnow(),
        )
        mock_service.create_snapshot.return_value = snapshot

        response = client.post(
            "/api/v1/timeline/documents/doc-1/snapshots",
            json={"name": "My Snapshot", "description": "Test snapshot", "is_protected": True},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "My Snapshot"
        assert data["is_protected"] is True

    def test_create_snapshot_409_duplicate(self, client, mock_service):
        """Returns 409 for duplicate snapshot name."""
        mock_service.create_snapshot.side_effect = ConflictError("Snapshot exists")

        response = client.post(
            "/api/v1/timeline/documents/doc-1/snapshots",
            json={"name": "Existing Snapshot"},
        )

        assert response.status_code == 409

    def test_get_snapshot_200(self, client, mock_service):
        """GET /timeline/snapshots/{id} returns snapshot."""
        snapshot = DocumentSnapshot(
            id="s1",
            org_id="test-org-id",
            document_id="doc-1",
            version_id="v1",
            name="Snapshot 1",
            snapshot_type=SnapshotType.MANUAL,
            is_protected=False,
            created_at=datetime.utcnow(),
        )
        mock_service.get_snapshot.return_value = snapshot

        response = client.get("/api/v1/timeline/snapshots/s1")

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "s1"

    def test_get_snapshot_404(self, client, mock_service):
        """Returns 404 for non-existent snapshot."""
        mock_service.get_snapshot.side_effect = NotFoundError("Snapshot not found")

        response = client.get("/api/v1/timeline/snapshots/non-existent")

        assert response.status_code == 404

    def test_update_snapshot_200(self, client, mock_service):
        """PATCH /timeline/snapshots/{id} updates snapshot."""
        snapshot = DocumentSnapshot(
            id="s1",
            org_id="test-org-id",
            document_id="doc-1",
            version_id="v1",
            name="Updated Name",
            description="Updated description",
            snapshot_type=SnapshotType.MANUAL,
            is_protected=True,
            created_at=datetime.utcnow(),
        )
        mock_service.update_snapshot.return_value = snapshot

        response = client.patch(
            "/api/v1/timeline/snapshots/s1",
            json={"name": "Updated Name", "is_protected": True},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Updated Name"

    def test_delete_snapshot_204(self, client, mock_service):
        """DELETE /timeline/snapshots/{id} deletes snapshot."""
        mock_service.delete_snapshot.return_value = True

        response = client.delete("/api/v1/timeline/snapshots/s1")

        assert response.status_code == 204


class TestRetentionEndpoint:
    """Tests for retention policy endpoint."""

    def test_apply_retention_200(self, client, mock_service):
        """POST /timeline/documents/{id}/retention applies policy."""
        mock_service.apply_retention_policy.return_value = 5

        response = client.post("/api/v1/timeline/documents/doc-1/retention?keep_count=10")

        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["versions_deleted"] == 5

    def test_apply_retention_default_keep_count(self, client, mock_service):
        """Uses default keep_count."""
        mock_service.apply_retention_policy.return_value = 0

        response = client.post("/api/v1/timeline/documents/doc-1/retention")

        assert response.status_code == 200
        mock_service.apply_retention_policy.assert_called_once()
        call_kwargs = mock_service.apply_retention_policy.call_args[1]
        assert call_kwargs["keep_count"] == 10  # Default
