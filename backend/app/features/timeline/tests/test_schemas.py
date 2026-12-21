"""
Tests for timeline schemas.
"""

import pytest
from datetime import datetime
from pydantic import ValidationError as PydanticValidationError

from app.features.timeline.schemas import (
    CreateSnapshotRequest,
    RestoreVersionRequest,
    CompareVersionsRequest,
    UpdateSnapshotRequest,
    DocumentVersionResponse,
    DocumentSnapshotResponse,
    TimelineEntryResponse,
    TimelineResponse,
    VersionListResponse,
    SnapshotListResponse,
    VersionComparisonResponse,
    TimelineStatsResponse,
    RestoreResultResponse,
    VersionTypeEnum,
    SnapshotTypeEnum,
    TimelineEntryTypeEnum,
)


class TestCreateSnapshotRequest:
    """Tests for CreateSnapshotRequest schema."""

    def test_valid_request(self):
        """Creates valid snapshot request."""
        request = CreateSnapshotRequest(
            name="My Snapshot",
            description="A test snapshot",
            is_protected=True,
        )

        assert request.name == "My Snapshot"
        assert request.description == "A test snapshot"
        assert request.is_protected is True

    def test_minimal_request(self):
        """Creates minimal snapshot request."""
        request = CreateSnapshotRequest(name="Minimal")

        assert request.name == "Minimal"
        assert request.description is None
        assert request.is_protected is False

    def test_name_required(self):
        """Name is required."""
        with pytest.raises(PydanticValidationError):
            CreateSnapshotRequest()

    def test_name_not_empty(self):
        """Name cannot be empty."""
        with pytest.raises(PydanticValidationError):
            CreateSnapshotRequest(name="")

    def test_name_stripped(self):
        """Name is stripped of whitespace."""
        request = CreateSnapshotRequest(name="  My Snapshot  ")
        assert request.name == "My Snapshot"

    def test_name_max_length(self):
        """Name has max length."""
        with pytest.raises(PydanticValidationError):
            CreateSnapshotRequest(name="x" * 256)

    def test_description_max_length(self):
        """Description has max length."""
        with pytest.raises(PydanticValidationError):
            CreateSnapshotRequest(
                name="Test",
                description="x" * 1001,
            )


class TestRestoreVersionRequest:
    """Tests for RestoreVersionRequest schema."""

    def test_valid_request(self):
        """Creates valid restore request."""
        request = RestoreVersionRequest(
            version_id="version-123",
            reason="Rolling back changes",
            create_snapshot=True,
        )

        assert request.version_id == "version-123"
        assert request.reason == "Rolling back changes"
        assert request.create_snapshot is True

    def test_minimal_request(self):
        """Creates minimal restore request."""
        request = RestoreVersionRequest(version_id="version-123")

        assert request.version_id == "version-123"
        assert request.reason is None
        assert request.create_snapshot is True  # Default

    def test_version_id_required(self):
        """Version ID is required."""
        with pytest.raises(PydanticValidationError):
            RestoreVersionRequest()

    def test_reason_max_length(self):
        """Reason has max length."""
        with pytest.raises(PydanticValidationError):
            RestoreVersionRequest(
                version_id="v1",
                reason="x" * 501,
            )


class TestCompareVersionsRequest:
    """Tests for CompareVersionsRequest schema."""

    def test_valid_request(self):
        """Creates valid compare request."""
        request = CompareVersionsRequest(
            version_a_id="version-1",
            version_b_id="version-2",
        )

        assert request.version_a_id == "version-1"
        assert request.version_b_id == "version-2"

    def test_both_versions_required(self):
        """Both version IDs are required."""
        with pytest.raises(PydanticValidationError):
            CompareVersionsRequest(version_a_id="v1")

        with pytest.raises(PydanticValidationError):
            CompareVersionsRequest(version_b_id="v2")


class TestUpdateSnapshotRequest:
    """Tests for UpdateSnapshotRequest schema."""

    def test_full_update(self):
        """Updates all fields."""
        request = UpdateSnapshotRequest(
            name="New Name",
            description="New description",
            is_protected=True,
        )

        assert request.name == "New Name"
        assert request.description == "New description"
        assert request.is_protected is True

    def test_partial_update(self):
        """Updates single field."""
        request = UpdateSnapshotRequest(name="New Name")

        assert request.name == "New Name"
        assert request.description is None
        assert request.is_protected is None

    def test_empty_update(self):
        """Allows empty update."""
        request = UpdateSnapshotRequest()

        assert request.name is None
        assert request.description is None
        assert request.is_protected is None


class TestDocumentVersionResponse:
    """Tests for DocumentVersionResponse schema."""

    def test_full_response(self):
        """Creates full version response."""
        response = DocumentVersionResponse(
            id="v1",
            document_id="doc1",
            version_number=1,
            version_type=VersionTypeEnum.AUTO,
            content_hash="hash123",
            title="Test Doc",
            file_size=1024,
            word_count=100,
            page_count=5,
            change_summary="Initial version",
            is_current=True,
            created_by_id="user1",
            created_at=datetime.utcnow(),
            metadata={"key": "value"},
        )

        assert response.id == "v1"
        assert response.version_number == 1
        assert response.version_type == VersionTypeEnum.AUTO
        assert response.is_current is True

    def test_minimal_response(self):
        """Creates minimal version response."""
        response = DocumentVersionResponse(
            id="v1",
            document_id="doc1",
            version_number=1,
            version_type=VersionTypeEnum.AUTO,
            content_hash="hash",
            is_current=False,
            created_at=datetime.utcnow(),
        )

        assert response.title is None
        assert response.file_size is None
        assert response.metadata == {}


class TestDocumentSnapshotResponse:
    """Tests for DocumentSnapshotResponse schema."""

    def test_full_response(self):
        """Creates full snapshot response."""
        response = DocumentSnapshotResponse(
            id="s1",
            document_id="doc1",
            version_id="v1",
            version_number=3,
            name="My Snapshot",
            description="A snapshot",
            snapshot_type=SnapshotTypeEnum.MANUAL,
            is_protected=True,
            created_by_id="user1",
            created_at=datetime.utcnow(),
            metadata={"source": "ui"},
        )

        assert response.id == "s1"
        assert response.name == "My Snapshot"
        assert response.is_protected is True

    def test_snapshot_without_version(self):
        """Creates snapshot response without version."""
        response = DocumentSnapshotResponse(
            id="s1",
            document_id="doc1",
            version_id=None,
            version_number=None,
            name="Orphan",
            snapshot_type=SnapshotTypeEnum.MANUAL,
            is_protected=False,
            created_at=datetime.utcnow(),
        )

        assert response.version_id is None
        assert response.version_number is None


class TestTimelineEntryResponse:
    """Tests for TimelineEntryResponse schema."""

    def test_full_response(self):
        """Creates full timeline entry response."""
        response = TimelineEntryResponse(
            id="e1",
            document_id="doc1",
            entry_type=TimelineEntryTypeEnum.UPDATED,
            description="Document updated",
            version_id="v2",
            version_number=2,
            user_name="John Doe",
            user_avatar="https://example.com/avatar.jpg",
            created_by_id="user1",
            created_at=datetime.utcnow(),
            metadata={"action": "edit"},
        )

        assert response.entry_type == TimelineEntryTypeEnum.UPDATED
        assert response.user_name == "John Doe"

    def test_minimal_response(self):
        """Creates minimal timeline entry response."""
        response = TimelineEntryResponse(
            id="e1",
            document_id="doc1",
            entry_type=TimelineEntryTypeEnum.CREATED,
            description="Created",
            created_at=datetime.utcnow(),
        )

        assert response.version_id is None
        assert response.user_name is None


class TestTimelineResponse:
    """Tests for TimelineResponse schema."""

    def test_paginated_response(self):
        """Creates paginated timeline response."""
        response = TimelineResponse(
            items=[],
            total=100,
            page=1,
            page_size=20,
            has_more=True,
        )

        assert response.total == 100
        assert response.page == 1
        assert response.has_more is True


class TestVersionComparisonResponse:
    """Tests for VersionComparisonResponse schema."""

    def test_comparison_response(self):
        """Creates version comparison response."""
        now = datetime.utcnow()
        response = VersionComparisonResponse(
            version_a=DocumentVersionResponse(
                id="v1",
                document_id="doc1",
                version_number=1,
                version_type=VersionTypeEnum.AUTO,
                content_hash="hash1",
                is_current=False,
                created_at=now,
            ),
            version_b=DocumentVersionResponse(
                id="v2",
                document_id="doc1",
                version_number=2,
                version_type=VersionTypeEnum.AUTO,
                content_hash="hash2",
                is_current=True,
                created_at=now,
            ),
            changes={"title_changed": True},
            diff_summary="10 additions, 5 deletions",
            additions=10,
            deletions=5,
            modifications=2,
        )

        assert response.additions == 10
        assert response.deletions == 5
        assert response.diff_summary == "10 additions, 5 deletions"


class TestTimelineStatsResponse:
    """Tests for TimelineStatsResponse schema."""

    def test_stats_response(self):
        """Creates timeline stats response."""
        response = TimelineStatsResponse(
            document_id="doc1",
            total_versions=10,
            total_snapshots=3,
            total_timeline_entries=25,
            current_version_number=10,
            oldest_version_date=datetime(2024, 1, 1),
            latest_version_date=datetime(2024, 6, 15),
            protected_snapshots_count=1,
            average_changes_per_day=0.5,
        )

        assert response.total_versions == 10
        assert response.average_changes_per_day == 0.5


class TestRestoreResultResponse:
    """Tests for RestoreResultResponse schema."""

    def test_successful_restore(self):
        """Creates successful restore response."""
        now = datetime.utcnow()
        response = RestoreResultResponse(
            success=True,
            new_version=DocumentVersionResponse(
                id="v3",
                document_id="doc1",
                version_number=3,
                version_type=VersionTypeEnum.RESTORE,
                content_hash="hash3",
                is_current=True,
                created_at=now,
            ),
            pre_restore_snapshot=DocumentSnapshotResponse(
                id="s1",
                document_id="doc1",
                name="Pre-restore backup",
                snapshot_type=SnapshotTypeEnum.AUTO,
                is_protected=True,
                created_at=now,
            ),
            restored_from_version=DocumentVersionResponse(
                id="v1",
                document_id="doc1",
                version_number=1,
                version_type=VersionTypeEnum.AUTO,
                content_hash="hash1",
                is_current=False,
                created_at=now,
            ),
            message="Successfully restored to version 1",
        )

        assert response.success is True
        assert response.new_version.version_type == VersionTypeEnum.RESTORE


class TestEnums:
    """Tests for schema enums."""

    def test_version_type_enum_values(self):
        """All version type enum values."""
        assert VersionTypeEnum.AUTO.value == "auto"
        assert VersionTypeEnum.MANUAL.value == "manual"
        assert VersionTypeEnum.RESTORE.value == "restore"
        assert VersionTypeEnum.IMPORT.value == "import"

    def test_snapshot_type_enum_values(self):
        """All snapshot type enum values."""
        assert SnapshotTypeEnum.MANUAL.value == "manual"
        assert SnapshotTypeEnum.AUTO.value == "auto"
        assert SnapshotTypeEnum.MILESTONE.value == "milestone"

    def test_timeline_entry_type_enum_values(self):
        """All timeline entry type enum values."""
        assert TimelineEntryTypeEnum.CREATED.value == "created"
        assert TimelineEntryTypeEnum.UPDATED.value == "updated"
        assert TimelineEntryTypeEnum.SNAPSHOT.value == "snapshot"
        assert TimelineEntryTypeEnum.RESTORED.value == "restored"
        assert TimelineEntryTypeEnum.DELETED.value == "deleted"
        assert TimelineEntryTypeEnum.REPROCESSED.value == "reprocessed"
        assert TimelineEntryTypeEnum.TAGGED.value == "tagged"
        assert TimelineEntryTypeEnum.MOVED.value == "moved"
