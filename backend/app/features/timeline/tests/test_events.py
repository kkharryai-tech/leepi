"""
Tests for timeline domain events.
"""

import pytest
from datetime import datetime

from app.features.timeline.events import (
    VersionCreated,
    SnapshotTaken,
    DocumentRestored,
    VersionDeleted,
    SnapshotDeleted,
    RetentionPolicyApplied,
    VersionCompared,
    TimelineEntryCreated,
)


class TestVersionCreatedEvent:
    """Tests for VersionCreated event."""

    def test_event_creation(self):
        """Creates event with all fields."""
        event = VersionCreated(
            org_id="org-1",
            user_id="user-1",
            version_id="v1",
            document_id="doc-1",
            version_number=1,
            version_type="auto",
            content_hash="hash123",
            change_summary="Initial version",
        )

        assert event.version_id == "v1"
        assert event.version_number == 1
        assert event.version_type == "auto"

    def test_event_type(self):
        """Has correct event type."""
        event = VersionCreated()
        assert event.event_type == "version.created"

    def test_default_values(self):
        """Has default values."""
        event = VersionCreated()
        assert event.version_id == ""
        assert event.version_number == 0
        assert event.change_summary is None


class TestSnapshotTakenEvent:
    """Tests for SnapshotTaken event."""

    def test_event_creation(self):
        """Creates event with all fields."""
        event = SnapshotTaken(
            org_id="org-1",
            user_id="user-1",
            snapshot_id="s1",
            document_id="doc-1",
            version_id="v1",
            version_number=5,
            snapshot_type="manual",
            name="My Snapshot",
            is_protected=True,
        )

        assert event.snapshot_id == "s1"
        assert event.name == "My Snapshot"
        assert event.is_protected is True

    def test_event_type(self):
        """Has correct event type."""
        event = SnapshotTaken()
        assert event.event_type == "snapshot.taken"


class TestDocumentRestoredEvent:
    """Tests for DocumentRestored event."""

    def test_event_creation(self):
        """Creates event with all fields."""
        event = DocumentRestored(
            org_id="org-1",
            user_id="user-1",
            document_id="doc-1",
            restored_to_version_id="v1",
            restored_to_version_number=1,
            new_version_id="v3",
            new_version_number=3,
            reason="Undo changes",
            pre_restore_snapshot_id="s1",
        )

        assert event.restored_to_version_number == 1
        assert event.new_version_number == 3
        assert event.reason == "Undo changes"

    def test_event_type(self):
        """Has correct event type."""
        event = DocumentRestored()
        assert event.event_type == "document.restored"


class TestVersionDeletedEvent:
    """Tests for VersionDeleted event."""

    def test_event_creation(self):
        """Creates event with all fields."""
        event = VersionDeleted(
            org_id="org-1",
            user_id="user-1",
            version_id="v1",
            document_id="doc-1",
            version_number=1,
            deleted_by="retention_policy",
        )

        assert event.version_id == "v1"
        assert event.deleted_by == "retention_policy"

    def test_event_type(self):
        """Has correct event type."""
        event = VersionDeleted()
        assert event.event_type == "version.deleted"


class TestSnapshotDeletedEvent:
    """Tests for SnapshotDeleted event."""

    def test_event_creation(self):
        """Creates event with all fields."""
        event = SnapshotDeleted(
            org_id="org-1",
            user_id="user-1",
            snapshot_id="s1",
            document_id="doc-1",
            name="Deleted Snapshot",
            was_protected=True,
        )

        assert event.snapshot_id == "s1"
        assert event.was_protected is True

    def test_event_type(self):
        """Has correct event type."""
        event = SnapshotDeleted()
        assert event.event_type == "snapshot.deleted"


class TestRetentionPolicyAppliedEvent:
    """Tests for RetentionPolicyApplied event."""

    def test_event_creation(self):
        """Creates event with all fields."""
        event = RetentionPolicyApplied(
            org_id="org-1",
            user_id="system",
            document_id="doc-1",
            versions_deleted=5,
            versions_retained=10,
            protected_snapshots_count=2,
            deleted_version_ids=["v1", "v2", "v3", "v4", "v5"],
            policy_type="count_based",
        )

        assert event.versions_deleted == 5
        assert event.versions_retained == 10
        assert len(event.deleted_version_ids) == 5

    def test_event_type(self):
        """Has correct event type."""
        event = RetentionPolicyApplied()
        assert event.event_type == "retention_policy.applied"


class TestVersionComparedEvent:
    """Tests for VersionCompared event."""

    def test_event_creation(self):
        """Creates event with all fields."""
        event = VersionCompared(
            org_id="org-1",
            user_id="user-1",
            document_id="doc-1",
            version_a_id="v1",
            version_a_number=1,
            version_b_id="v2",
            version_b_number=2,
            additions=10,
            deletions=5,
            modifications=2,
        )

        assert event.version_a_number == 1
        assert event.version_b_number == 2
        assert event.additions == 10

    def test_event_type(self):
        """Has correct event type."""
        event = VersionCompared()
        assert event.event_type == "version.compared"


class TestTimelineEntryCreatedEvent:
    """Tests for TimelineEntryCreated event."""

    def test_event_creation(self):
        """Creates event with all fields."""
        event = TimelineEntryCreated(
            org_id="org-1",
            user_id="user-1",
            entry_id="e1",
            document_id="doc-1",
            entry_type="updated",
            description="Document updated",
        )

        assert event.entry_id == "e1"
        assert event.entry_type == "updated"

    def test_event_type(self):
        """Has correct event type."""
        event = TimelineEntryCreated()
        assert event.event_type == "timeline_entry.created"
