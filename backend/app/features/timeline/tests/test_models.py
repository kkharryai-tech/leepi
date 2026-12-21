"""
Tests for timeline models.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from app.features.timeline.models import (
    DocumentVersion,
    DocumentSnapshot,
    TimelineEntry,
    VersionType,
    SnapshotType,
    TimelineEntryType,
)


class TestDocumentVersionModel:
    """Tests for DocumentVersion model."""

    def test_version_creation(self, org_id, user_id, document_id):
        """Creates version with required fields."""
        version = DocumentVersion(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_number=1,
            version_type=VersionType.AUTO,
            content="Test content",
            content_hash="abc123",
        )

        assert version.org_id == org_id
        assert version.document_id == document_id
        assert version.version_number == 1
        assert version.version_type == VersionType.AUTO
        assert version.content == "Test content"
        assert version.content_hash == "abc123"

    def test_version_type_auto(self, sample_version):
        """Identifies auto version type correctly."""
        sample_version.version_type = VersionType.AUTO
        assert sample_version.is_auto_version is True
        assert sample_version.is_manual_version is False
        assert sample_version.is_restore_version is False

    def test_version_type_manual(self, sample_version):
        """Identifies manual version type correctly."""
        sample_version.version_type = VersionType.MANUAL
        assert sample_version.is_auto_version is False
        assert sample_version.is_manual_version is True
        assert sample_version.is_restore_version is False

    def test_version_type_restore(self, sample_version):
        """Identifies restore version type correctly."""
        sample_version.version_type = VersionType.RESTORE
        assert sample_version.is_auto_version is False
        assert sample_version.is_manual_version is False
        assert sample_version.is_restore_version is True

    def test_mark_as_current(self, sample_version):
        """Marks version as current."""
        sample_version.is_current = False
        sample_version.mark_as_current()
        assert sample_version.is_current is True

    def test_mark_as_superseded(self, sample_version):
        """Marks version as superseded."""
        sample_version.is_current = True
        sample_version.mark_as_superseded()
        assert sample_version.is_current is False

    def test_version_with_metadata(self, org_id, user_id, document_id):
        """Creates version with metadata."""
        version = DocumentVersion(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_number=1,
            version_type=VersionType.AUTO,
            content="Test",
            content_hash="hash",
            metadata_json={"source": "api", "editor": "web"},
        )

        assert version.metadata_json["source"] == "api"
        assert version.metadata_json["editor"] == "web"

    def test_version_with_document_stats(self, sample_version):
        """Stores document statistics."""
        assert sample_version.file_size == 1024
        assert sample_version.word_count == 100
        assert sample_version.page_count == 1

    def test_version_optional_fields(self, org_id, user_id, document_id):
        """Handles optional fields correctly."""
        version = DocumentVersion(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_number=1,
            version_type=VersionType.AUTO,
            content=None,  # Content can be None
            content_hash="empty_hash",
        )

        assert version.content is None
        assert version.title is None
        assert version.change_summary is None


class TestDocumentSnapshotModel:
    """Tests for DocumentSnapshot model."""

    def test_snapshot_creation(self, org_id, user_id, document_id):
        """Creates snapshot with required fields."""
        snapshot = DocumentSnapshot(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_id=str(uuid4()),
            name="My Snapshot",
            snapshot_type=SnapshotType.MANUAL,
        )

        assert snapshot.org_id == org_id
        assert snapshot.document_id == document_id
        assert snapshot.name == "My Snapshot"
        assert snapshot.snapshot_type == SnapshotType.MANUAL

    def test_snapshot_type_manual(self, sample_snapshot):
        """Identifies manual snapshot type."""
        sample_snapshot.snapshot_type = SnapshotType.MANUAL
        assert sample_snapshot.is_manual is True
        assert sample_snapshot.is_auto is False
        assert sample_snapshot.is_milestone is False

    def test_snapshot_type_auto(self, sample_snapshot):
        """Identifies auto snapshot type."""
        sample_snapshot.snapshot_type = SnapshotType.AUTO
        assert sample_snapshot.is_manual is False
        assert sample_snapshot.is_auto is True
        assert sample_snapshot.is_milestone is False

    def test_snapshot_type_milestone(self, sample_snapshot):
        """Identifies milestone snapshot type."""
        sample_snapshot.snapshot_type = SnapshotType.MILESTONE
        assert sample_snapshot.is_manual is False
        assert sample_snapshot.is_auto is False
        assert sample_snapshot.is_milestone is True

    def test_protect_snapshot(self, sample_snapshot):
        """Protects snapshot from retention."""
        sample_snapshot.is_protected = False
        sample_snapshot.protect()
        assert sample_snapshot.is_protected is True

    def test_unprotect_snapshot(self, sample_snapshot):
        """Removes protection from snapshot."""
        sample_snapshot.is_protected = True
        sample_snapshot.unprotect()
        assert sample_snapshot.is_protected is False

    def test_snapshot_with_description(self, sample_snapshot):
        """Stores snapshot description."""
        assert sample_snapshot.description == "A test snapshot"

    def test_snapshot_optional_version(self, org_id, user_id, document_id):
        """Allows snapshot without version (version was deleted)."""
        snapshot = DocumentSnapshot(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_id=None,  # Version can be None
            name="Orphan Snapshot",
            snapshot_type=SnapshotType.MANUAL,
        )

        assert snapshot.version_id is None


class TestTimelineEntryModel:
    """Tests for TimelineEntry model."""

    def test_entry_creation(self, org_id, user_id, document_id):
        """Creates timeline entry with required fields."""
        entry = TimelineEntry(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            entry_type=TimelineEntryType.CREATED,
            description="Document created",
        )

        assert entry.org_id == org_id
        assert entry.document_id == document_id
        assert entry.entry_type == TimelineEntryType.CREATED
        assert entry.description == "Document created"

    def test_entry_has_version(self, sample_timeline_entry):
        """Checks if entry has associated version."""
        assert sample_timeline_entry.has_version is True

        sample_timeline_entry.version_id = None
        assert sample_timeline_entry.has_version is False

    def test_entry_has_snapshot(self, org_id, user_id, document_id):
        """Checks if entry has associated snapshot."""
        entry = TimelineEntry(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            entry_type=TimelineEntryType.SNAPSHOT,
            description="Snapshot created",
            snapshot_id=str(uuid4()),
        )

        assert entry.has_snapshot is True

        entry.snapshot_id = None
        assert entry.has_snapshot is False

    def test_entry_types(self, org_id, user_id, document_id):
        """Supports all entry types."""
        entry_types = [
            TimelineEntryType.CREATED,
            TimelineEntryType.UPDATED,
            TimelineEntryType.SNAPSHOT,
            TimelineEntryType.RESTORED,
            TimelineEntryType.DELETED,
            TimelineEntryType.REPROCESSED,
            TimelineEntryType.TAGGED,
            TimelineEntryType.MOVED,
        ]

        for entry_type in entry_types:
            entry = TimelineEntry(
                id=str(uuid4()),
                org_id=org_id,
                created_by_id=user_id,
                document_id=document_id,
                entry_type=entry_type,
                description=f"Test {entry_type}",
            )
            assert entry.entry_type == entry_type

    def test_entry_with_user_info(self, sample_timeline_entry):
        """Stores user display information."""
        assert sample_timeline_entry.user_name == "Test User"
        assert sample_timeline_entry.user_avatar is None

    def test_entry_with_metadata(self, org_id, user_id, document_id):
        """Stores entry metadata."""
        entry = TimelineEntry(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            entry_type=TimelineEntryType.RESTORED,
            description="Restored to v1",
            metadata_json={
                "restored_from_version": 1,
                "reason": "Undo changes",
            },
        )

        assert entry.metadata_json["restored_from_version"] == 1
        assert entry.metadata_json["reason"] == "Undo changes"


class TestVersionTypeConstants:
    """Tests for VersionType constants."""

    def test_all_version_types_defined(self):
        """All version types are defined."""
        assert VersionType.AUTO == "auto"
        assert VersionType.MANUAL == "manual"
        assert VersionType.RESTORE == "restore"
        assert VersionType.IMPORT == "import"


class TestSnapshotTypeConstants:
    """Tests for SnapshotType constants."""

    def test_all_snapshot_types_defined(self):
        """All snapshot types are defined."""
        assert SnapshotType.MANUAL == "manual"
        assert SnapshotType.AUTO == "auto"
        assert SnapshotType.MILESTONE == "milestone"


class TestTimelineEntryTypeConstants:
    """Tests for TimelineEntryType constants."""

    def test_all_entry_types_defined(self):
        """All entry types are defined."""
        assert TimelineEntryType.CREATED == "created"
        assert TimelineEntryType.UPDATED == "updated"
        assert TimelineEntryType.SNAPSHOT == "snapshot"
        assert TimelineEntryType.RESTORED == "restored"
        assert TimelineEntryType.DELETED == "deleted"
        assert TimelineEntryType.REPROCESSED == "reprocessed"
        assert TimelineEntryType.TAGGED == "tagged"
        assert TimelineEntryType.MOVED == "moved"
