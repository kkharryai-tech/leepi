"""
Tests for timeline service.
"""

import pytest
from datetime import datetime
from uuid import uuid4
from unittest.mock import AsyncMock

from app.features.timeline.models import (
    DocumentVersion,
    DocumentSnapshot,
    TimelineEntry,
    VersionType,
    SnapshotType,
    TimelineEntryType,
)
from app.features.timeline.service import TimelineService
from app.features.timeline.events import (
    VersionCreated,
    SnapshotTaken,
    DocumentRestored,
    VersionDeleted,
    SnapshotDeleted,
)
from app.platform.exceptions import NotFoundError, ValidationError, ConflictError


class TestTimelineServiceVersions:
    """Tests for version management in TimelineService."""

    @pytest.mark.asyncio
    async def test_create_version(
        self,
        timeline_service,
        mock_version_repo,
        mock_timeline_repo,
        mock_event_bus,
        org_id,
        user_id,
        document_id,
    ):
        """Creates a new version successfully."""
        mock_version_repo.get_next_version_number.return_value = 1
        mock_version_repo.create.return_value = DocumentVersion(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_number=1,
            version_type=VersionType.AUTO,
            content="Test content",
            content_hash="hash",
            is_current=True,
            created_at=datetime.utcnow(),
        )
        mock_timeline_repo.create.return_value = TimelineEntry(
            id=str(uuid4()),
            org_id=org_id,
            document_id=document_id,
            entry_type=TimelineEntryType.UPDATED,
            description="Version 1 created",
            created_at=datetime.utcnow(),
        )

        version = await timeline_service.create_version(
            document_id=document_id,
            org_id=org_id,
            user_id=user_id,
            content="Test content",
            title="Test Doc",
            change_summary="Initial version",
        )

        assert version.version_number == 1
        assert version.is_current is True
        mock_version_repo.mark_all_not_current.assert_called_once()
        mock_event_bus.publish.assert_called()

    @pytest.mark.asyncio
    async def test_create_version_emits_event(
        self,
        timeline_service,
        mock_version_repo,
        mock_timeline_repo,
        mock_event_bus,
        org_id,
        user_id,
        document_id,
    ):
        """Emits VersionCreated event."""
        mock_version_repo.get_next_version_number.return_value = 2
        mock_version_repo.create.return_value = DocumentVersion(
            id="v2",
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_number=2,
            version_type=VersionType.AUTO,
            content="Content",
            content_hash="hash",
            is_current=True,
            created_at=datetime.utcnow(),
        )
        mock_timeline_repo.create.return_value = TimelineEntry(
            id=str(uuid4()),
            org_id=org_id,
            document_id=document_id,
            entry_type=TimelineEntryType.UPDATED,
            description="Test",
            created_at=datetime.utcnow(),
        )

        await timeline_service.create_version(
            document_id=document_id,
            org_id=org_id,
            user_id=user_id,
            content="Content",
        )

        # Check that VersionCreated event was published
        calls = mock_event_bus.publish.call_args_list
        version_created_calls = [c for c in calls if isinstance(c[0][0], VersionCreated)]
        assert len(version_created_calls) >= 1

    @pytest.mark.asyncio
    async def test_get_version(
        self,
        timeline_service,
        mock_version_repo,
        sample_version,
        org_id,
    ):
        """Gets version by ID."""
        mock_version_repo.get_by_id.return_value = sample_version

        version = await timeline_service.get_version(sample_version.id, org_id)

        assert version.id == sample_version.id
        mock_version_repo.get_by_id.assert_called_once_with(sample_version.id, org_id)

    @pytest.mark.asyncio
    async def test_get_version_not_found(
        self,
        timeline_service,
        mock_version_repo,
        org_id,
    ):
        """Raises NotFoundError for non-existent version."""
        mock_version_repo.get_by_id.return_value = None

        with pytest.raises(NotFoundError):
            await timeline_service.get_version("non-existent", org_id)

    @pytest.mark.asyncio
    async def test_get_version_content(
        self,
        timeline_service,
        mock_version_repo,
        sample_version,
        org_id,
    ):
        """Gets version content."""
        mock_version_repo.get_by_id.return_value = sample_version

        content = await timeline_service.get_version_content(sample_version.id, org_id)

        assert content == sample_version.content

    @pytest.mark.asyncio
    async def test_list_versions(
        self,
        timeline_service,
        mock_version_repo,
        sample_versions,
        document_id,
        org_id,
    ):
        """Lists versions for a document."""
        mock_version_repo.list_by_document.return_value = (sample_versions, len(sample_versions))

        versions, total = await timeline_service.list_versions(
            document_id=document_id,
            org_id=org_id,
            page=1,
            page_size=20,
        )

        assert len(versions) == 5
        assert total == 5
        mock_version_repo.list_by_document.assert_called_once()

    @pytest.mark.asyncio
    async def test_create_manual_version(
        self,
        timeline_service,
        mock_version_repo,
        mock_timeline_repo,
        mock_event_bus,
        org_id,
        user_id,
        document_id,
    ):
        """Creates manual version type."""
        mock_version_repo.get_next_version_number.return_value = 3
        mock_version_repo.create.return_value = DocumentVersion(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_number=3,
            version_type=VersionType.MANUAL,
            content="Manual save",
            content_hash="hash",
            is_current=True,
            created_at=datetime.utcnow(),
        )
        mock_timeline_repo.create.return_value = TimelineEntry(
            id=str(uuid4()),
            org_id=org_id,
            document_id=document_id,
            entry_type=TimelineEntryType.UPDATED,
            description="Manual save",
            created_at=datetime.utcnow(),
        )

        version = await timeline_service.create_version(
            document_id=document_id,
            org_id=org_id,
            user_id=user_id,
            content="Manual save",
            version_type=VersionType.MANUAL,
        )

        assert version.version_type == VersionType.MANUAL


class TestTimelineServiceSnapshots:
    """Tests for snapshot management in TimelineService."""

    @pytest.mark.asyncio
    async def test_create_snapshot(
        self,
        timeline_service,
        mock_version_repo,
        mock_snapshot_repo,
        mock_timeline_repo,
        mock_event_bus,
        sample_version,
        org_id,
        user_id,
        document_id,
    ):
        """Creates a snapshot successfully."""
        mock_snapshot_repo.get_by_name.return_value = None
        mock_version_repo.get_current_version.return_value = sample_version
        mock_snapshot_repo.create.return_value = DocumentSnapshot(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_id=sample_version.id,
            name="My Snapshot",
            snapshot_type=SnapshotType.MANUAL,
            is_protected=False,
            created_at=datetime.utcnow(),
        )
        mock_timeline_repo.create.return_value = TimelineEntry(
            id=str(uuid4()),
            org_id=org_id,
            document_id=document_id,
            entry_type=TimelineEntryType.SNAPSHOT,
            description="Snapshot created",
            created_at=datetime.utcnow(),
        )

        snapshot = await timeline_service.create_snapshot(
            document_id=document_id,
            org_id=org_id,
            user_id=user_id,
            name="My Snapshot",
            description="Test snapshot",
        )

        assert snapshot.name == "My Snapshot"
        mock_event_bus.publish.assert_called()

    @pytest.mark.asyncio
    async def test_create_snapshot_emits_event(
        self,
        timeline_service,
        mock_version_repo,
        mock_snapshot_repo,
        mock_timeline_repo,
        mock_event_bus,
        sample_version,
        org_id,
        user_id,
        document_id,
    ):
        """Emits SnapshotTaken event."""
        mock_snapshot_repo.get_by_name.return_value = None
        mock_version_repo.get_current_version.return_value = sample_version
        mock_snapshot_repo.create.return_value = DocumentSnapshot(
            id="s1",
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_id=sample_version.id,
            name="Snapshot",
            snapshot_type=SnapshotType.MANUAL,
            is_protected=False,
            created_at=datetime.utcnow(),
        )
        mock_timeline_repo.create.return_value = TimelineEntry(
            id=str(uuid4()),
            org_id=org_id,
            document_id=document_id,
            entry_type=TimelineEntryType.SNAPSHOT,
            description="Snapshot",
            created_at=datetime.utcnow(),
        )

        await timeline_service.create_snapshot(
            document_id=document_id,
            org_id=org_id,
            user_id=user_id,
            name="Snapshot",
        )

        calls = mock_event_bus.publish.call_args_list
        snapshot_taken_calls = [c for c in calls if isinstance(c[0][0], SnapshotTaken)]
        assert len(snapshot_taken_calls) >= 1

    @pytest.mark.asyncio
    async def test_create_snapshot_duplicate_name(
        self,
        timeline_service,
        mock_snapshot_repo,
        sample_snapshot,
        org_id,
        user_id,
        document_id,
    ):
        """Raises ConflictError for duplicate snapshot name."""
        mock_snapshot_repo.get_by_name.return_value = sample_snapshot

        with pytest.raises(ConflictError):
            await timeline_service.create_snapshot(
                document_id=document_id,
                org_id=org_id,
                user_id=user_id,
                name=sample_snapshot.name,
            )

    @pytest.mark.asyncio
    async def test_create_snapshot_no_current_version(
        self,
        timeline_service,
        mock_version_repo,
        mock_snapshot_repo,
        org_id,
        user_id,
        document_id,
    ):
        """Raises NotFoundError when no current version."""
        mock_snapshot_repo.get_by_name.return_value = None
        mock_version_repo.get_current_version.return_value = None

        with pytest.raises(NotFoundError):
            await timeline_service.create_snapshot(
                document_id=document_id,
                org_id=org_id,
                user_id=user_id,
                name="Snapshot",
            )

    @pytest.mark.asyncio
    async def test_get_snapshot(
        self,
        timeline_service,
        mock_snapshot_repo,
        sample_snapshot,
        org_id,
    ):
        """Gets snapshot by ID."""
        mock_snapshot_repo.get_by_id.return_value = sample_snapshot

        snapshot = await timeline_service.get_snapshot(sample_snapshot.id, org_id)

        assert snapshot.id == sample_snapshot.id

    @pytest.mark.asyncio
    async def test_get_snapshot_not_found(
        self,
        timeline_service,
        mock_snapshot_repo,
        org_id,
    ):
        """Raises NotFoundError for non-existent snapshot."""
        mock_snapshot_repo.get_by_id.return_value = None

        with pytest.raises(NotFoundError):
            await timeline_service.get_snapshot("non-existent", org_id)

    @pytest.mark.asyncio
    async def test_list_snapshots(
        self,
        timeline_service,
        mock_snapshot_repo,
        sample_snapshots,
        document_id,
        org_id,
    ):
        """Lists snapshots for a document."""
        mock_snapshot_repo.list_by_document.return_value = (sample_snapshots, len(sample_snapshots))

        snapshots, total = await timeline_service.list_snapshots(
            document_id=document_id,
            org_id=org_id,
        )

        assert len(snapshots) == 3
        assert total == 3

    @pytest.mark.asyncio
    async def test_update_snapshot(
        self,
        timeline_service,
        mock_snapshot_repo,
        sample_snapshot,
        org_id,
        user_id,
    ):
        """Updates snapshot fields."""
        mock_snapshot_repo.get_by_id.return_value = sample_snapshot
        mock_snapshot_repo.get_by_name.return_value = None
        mock_snapshot_repo.update.return_value = sample_snapshot

        snapshot = await timeline_service.update_snapshot(
            snapshot_id=sample_snapshot.id,
            org_id=org_id,
            user_id=user_id,
            name="Updated Name",
            description="Updated description",
            is_protected=True,
        )

        assert snapshot.name == "Updated Name"
        assert snapshot.description == "Updated description"
        assert snapshot.is_protected is True

    @pytest.mark.asyncio
    async def test_delete_snapshot(
        self,
        timeline_service,
        mock_snapshot_repo,
        mock_event_bus,
        sample_snapshot,
        org_id,
        user_id,
    ):
        """Deletes a snapshot."""
        mock_snapshot_repo.get_by_id.return_value = sample_snapshot
        mock_snapshot_repo.soft_delete.return_value = True

        success = await timeline_service.delete_snapshot(
            snapshot_id=sample_snapshot.id,
            org_id=org_id,
            user_id=user_id,
        )

        assert success is True
        mock_event_bus.publish.assert_called()


class TestTimelineServiceRestore:
    """Tests for version restoration in TimelineService."""

    @pytest.mark.asyncio
    async def test_restore_version(
        self,
        timeline_service,
        mock_version_repo,
        mock_snapshot_repo,
        mock_timeline_repo,
        mock_event_bus,
        sample_version,
        org_id,
        user_id,
        document_id,
    ):
        """Restores to a previous version."""
        # Setup mocks
        old_version = DocumentVersion(
            id="old-v1",
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_number=1,
            version_type=VersionType.AUTO,
            content="Old content",
            content_hash="oldhash",
            is_current=False,
            created_at=datetime.utcnow(),
        )
        current_version = DocumentVersion(
            id="current-v2",
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_number=2,
            version_type=VersionType.AUTO,
            content="Current content",
            content_hash="currenthash",
            is_current=True,
            created_at=datetime.utcnow(),
        )
        new_version = DocumentVersion(
            id="new-v3",
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_number=3,
            version_type=VersionType.RESTORE,
            content="Old content",
            content_hash="oldhash",
            is_current=True,
            created_at=datetime.utcnow(),
        )

        mock_version_repo.get_by_id.return_value = old_version
        mock_version_repo.get_current_version.return_value = current_version
        mock_version_repo.get_next_version_number.return_value = 3
        mock_version_repo.create.return_value = new_version
        mock_snapshot_repo.get_by_name.return_value = None
        mock_snapshot_repo.create.return_value = DocumentSnapshot(
            id="backup-s1",
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_id=current_version.id,
            name="Pre-restore backup",
            snapshot_type=SnapshotType.AUTO,
            is_protected=True,
            created_at=datetime.utcnow(),
        )
        mock_timeline_repo.create.return_value = TimelineEntry(
            id=str(uuid4()),
            org_id=org_id,
            document_id=document_id,
            entry_type=TimelineEntryType.RESTORED,
            description="Restored",
            created_at=datetime.utcnow(),
        )

        result = await timeline_service.restore_version(
            version_id=old_version.id,
            document_id=document_id,
            org_id=org_id,
            user_id=user_id,
            reason="Undo changes",
            create_snapshot=True,
        )

        assert result.success is True
        assert result.new_version.version_type == "restore"

    @pytest.mark.asyncio
    async def test_restore_emits_event(
        self,
        timeline_service,
        mock_version_repo,
        mock_snapshot_repo,
        mock_timeline_repo,
        mock_event_bus,
        org_id,
        user_id,
        document_id,
    ):
        """Emits DocumentRestored event."""
        old_version = DocumentVersion(
            id="v1",
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_number=1,
            version_type=VersionType.AUTO,
            content="Old",
            content_hash="hash1",
            is_current=False,
            created_at=datetime.utcnow(),
        )
        new_version = DocumentVersion(
            id="v3",
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_number=3,
            version_type=VersionType.RESTORE,
            content="Old",
            content_hash="hash1",
            is_current=True,
            created_at=datetime.utcnow(),
        )

        mock_version_repo.get_by_id.return_value = old_version
        mock_version_repo.get_current_version.return_value = None  # Skip backup
        mock_version_repo.get_next_version_number.return_value = 3
        mock_version_repo.create.return_value = new_version
        mock_timeline_repo.create.return_value = TimelineEntry(
            id=str(uuid4()),
            org_id=org_id,
            document_id=document_id,
            entry_type=TimelineEntryType.RESTORED,
            description="Restored",
            created_at=datetime.utcnow(),
        )

        await timeline_service.restore_version(
            version_id=old_version.id,
            document_id=document_id,
            org_id=org_id,
            user_id=user_id,
            create_snapshot=False,
        )

        calls = mock_event_bus.publish.call_args_list
        restore_calls = [c for c in calls if isinstance(c[0][0], DocumentRestored)]
        assert len(restore_calls) >= 1

    @pytest.mark.asyncio
    async def test_restore_version_not_found(
        self,
        timeline_service,
        mock_version_repo,
        org_id,
        user_id,
        document_id,
    ):
        """Raises NotFoundError for non-existent version."""
        mock_version_repo.get_by_id.return_value = None

        with pytest.raises(NotFoundError):
            await timeline_service.restore_version(
                version_id="non-existent",
                document_id=document_id,
                org_id=org_id,
                user_id=user_id,
            )

    @pytest.mark.asyncio
    async def test_restore_wrong_document(
        self,
        timeline_service,
        mock_version_repo,
        org_id,
        user_id,
    ):
        """Raises ValidationError for version from different document."""
        version = DocumentVersion(
            id="v1",
            org_id=org_id,
            created_by_id=user_id,
            document_id="doc-1",
            version_number=1,
            version_type=VersionType.AUTO,
            content="Content",
            content_hash="hash",
            is_current=False,
            created_at=datetime.utcnow(),
        )
        mock_version_repo.get_by_id.return_value = version

        with pytest.raises(ValidationError):
            await timeline_service.restore_version(
                version_id=version.id,
                document_id="doc-2",  # Different document
                org_id=org_id,
                user_id=user_id,
            )


class TestTimelineServiceComparison:
    """Tests for version comparison in TimelineService."""

    @pytest.mark.asyncio
    async def test_compare_versions(
        self,
        timeline_service,
        mock_version_repo,
        mock_event_bus,
        org_id,
        user_id,
        document_id,
    ):
        """Compares two versions."""
        version_a = DocumentVersion(
            id="v1",
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_number=1,
            version_type=VersionType.AUTO,
            content="Line 1\nLine 2\nLine 3",
            content_hash="hash1",
            title="Doc v1",
            word_count=10,
            is_current=False,
            created_at=datetime.utcnow(),
        )
        version_b = DocumentVersion(
            id="v2",
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_number=2,
            version_type=VersionType.AUTO,
            content="Line 1\nLine 2 modified\nLine 3\nLine 4",
            content_hash="hash2",
            title="Doc v2",
            word_count=15,
            is_current=True,
            created_at=datetime.utcnow(),
        )

        mock_version_repo.get_by_id.side_effect = [version_a, version_b]

        result = await timeline_service.compare_versions(
            version_a_id="v1",
            version_b_id="v2",
            org_id=org_id,
        )

        assert result.version_a.id == "v1"
        assert result.version_b.id == "v2"
        assert result.additions > 0 or result.deletions > 0
        assert "additions" in result.diff_summary


class TestTimelineServiceTimeline:
    """Tests for timeline operations in TimelineService."""

    @pytest.mark.asyncio
    async def test_get_timeline(
        self,
        timeline_service,
        mock_timeline_repo,
        sample_timeline_entries,
        document_id,
        org_id,
    ):
        """Gets timeline entries for a document."""
        mock_timeline_repo.list_by_document.return_value = (
            sample_timeline_entries,
            len(sample_timeline_entries),
        )

        entries, total = await timeline_service.get_timeline(
            document_id=document_id,
            org_id=org_id,
            page=1,
            page_size=20,
        )

        assert len(entries) == 5
        assert total == 5

    @pytest.mark.asyncio
    async def test_get_timeline_with_filter(
        self,
        timeline_service,
        mock_timeline_repo,
        sample_timeline_entries,
        document_id,
        org_id,
    ):
        """Filters timeline by entry type."""
        filtered = [e for e in sample_timeline_entries if e.entry_type == TimelineEntryType.UPDATED]
        mock_timeline_repo.list_by_document.return_value = (filtered, len(filtered))

        entries, total = await timeline_service.get_timeline(
            document_id=document_id,
            org_id=org_id,
            entry_types=[TimelineEntryType.UPDATED],
        )

        mock_timeline_repo.list_by_document.assert_called_once()
        call_args = mock_timeline_repo.list_by_document.call_args
        assert call_args[1]["entry_types"] == [TimelineEntryType.UPDATED]

    @pytest.mark.asyncio
    async def test_get_timeline_stats(
        self,
        timeline_service,
        mock_version_repo,
        mock_snapshot_repo,
        mock_timeline_repo,
        sample_version,
        document_id,
        org_id,
    ):
        """Gets timeline statistics."""
        mock_version_repo.count_by_document.return_value = 10
        mock_snapshot_repo.count_by_document.return_value = 3
        mock_timeline_repo.count_by_document.return_value = 25
        mock_snapshot_repo.count_protected.return_value = 1
        mock_version_repo.get_current_version.return_value = sample_version
        mock_version_repo.get_oldest_version.return_value = sample_version

        stats = await timeline_service.get_timeline_stats(
            document_id=document_id,
            org_id=org_id,
        )

        assert stats.total_versions == 10
        assert stats.total_snapshots == 3
        assert stats.total_timeline_entries == 25
        assert stats.protected_snapshots_count == 1


class TestTimelineServiceRetention:
    """Tests for retention policy in TimelineService."""

    @pytest.mark.asyncio
    async def test_apply_retention_policy(
        self,
        timeline_service,
        mock_version_repo,
        mock_snapshot_repo,
        mock_event_bus,
        sample_versions,
        document_id,
        org_id,
    ):
        """Applies retention policy to delete old versions."""
        # Keep 3, delete 2
        versions_to_delete = sample_versions[:2]  # Oldest 2
        mock_version_repo.get_versions_to_delete_by_retention.return_value = versions_to_delete
        mock_version_repo.soft_delete.return_value = True
        mock_version_repo.count_by_document.return_value = 3
        mock_snapshot_repo.count_protected.return_value = 0

        deleted_count = await timeline_service.apply_retention_policy(
            document_id=document_id,
            org_id=org_id,
            keep_count=3,
        )

        assert deleted_count == 2
        assert mock_version_repo.soft_delete.call_count == 2

    @pytest.mark.asyncio
    async def test_retention_keeps_minimum(
        self,
        timeline_service,
        mock_version_repo,
        mock_snapshot_repo,
        document_id,
        org_id,
    ):
        """Retention keeps minimum versions."""
        mock_version_repo.get_versions_to_delete_by_retention.return_value = []

        deleted_count = await timeline_service.apply_retention_policy(
            document_id=document_id,
            org_id=org_id,
            keep_count=10,
        )

        assert deleted_count == 0
