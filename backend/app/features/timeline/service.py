"""
Service layer for the timeline module.

Provides business logic for:
- Version management
- Snapshot creation/restoration
- Timeline operations
"""

import hashlib
from typing import Protocol, Optional, List, Tuple, Dict, Any
from datetime import datetime

from app.platform.events import EventBus
from app.platform.exceptions import NotFoundError, ValidationError, ConflictError

from app.features.timeline.models import (
    DocumentVersion,
    DocumentSnapshot,
    TimelineEntry,
    VersionType,
    SnapshotType,
    TimelineEntryType,
)
from app.features.timeline.repository import (
    IVersionRepository,
    ISnapshotRepository,
    ITimelineEntryRepository,
)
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
from app.features.timeline.schemas import (
    DocumentVersionResponse,
    DocumentSnapshotResponse,
    TimelineEntryResponse,
    VersionComparisonResponse,
    TimelineStatsResponse,
    RestoreResultResponse,
)


# =============================================================================
# Service Protocol
# =============================================================================


class ITimelineService(Protocol):
    """Protocol for timeline service operations."""

    async def create_version(
        self,
        document_id: str,
        org_id: str,
        user_id: str,
        content: Optional[str],
        title: Optional[str] = None,
        version_type: str = VersionType.AUTO,
        change_summary: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        user_name: Optional[str] = None,
    ) -> DocumentVersion:
        """Create a new version for a document."""
        ...

    async def get_version(
        self,
        version_id: str,
        org_id: str,
    ) -> DocumentVersion:
        """Get a version by ID."""
        ...

    async def get_version_content(
        self,
        version_id: str,
        org_id: str,
    ) -> str:
        """Get the content of a version."""
        ...

    async def list_versions(
        self,
        document_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[DocumentVersion], int]:
        """List versions for a document."""
        ...

    async def create_snapshot(
        self,
        document_id: str,
        org_id: str,
        user_id: str,
        name: str,
        description: Optional[str] = None,
        is_protected: bool = False,
        snapshot_type: str = SnapshotType.MANUAL,
        user_name: Optional[str] = None,
    ) -> DocumentSnapshot:
        """Create a snapshot of the current document state."""
        ...

    async def get_snapshot(
        self,
        snapshot_id: str,
        org_id: str,
    ) -> DocumentSnapshot:
        """Get a snapshot by ID."""
        ...

    async def list_snapshots(
        self,
        document_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[DocumentSnapshot], int]:
        """List snapshots for a document."""
        ...

    async def update_snapshot(
        self,
        snapshot_id: str,
        org_id: str,
        user_id: str,
        name: Optional[str] = None,
        description: Optional[str] = None,
        is_protected: Optional[bool] = None,
    ) -> DocumentSnapshot:
        """Update a snapshot."""
        ...

    async def delete_snapshot(
        self,
        snapshot_id: str,
        org_id: str,
        user_id: str,
    ) -> bool:
        """Delete a snapshot."""
        ...

    async def restore_version(
        self,
        version_id: str,
        document_id: str,
        org_id: str,
        user_id: str,
        reason: Optional[str] = None,
        create_snapshot: bool = True,
        user_name: Optional[str] = None,
    ) -> RestoreResultResponse:
        """Restore a document to a previous version."""
        ...

    async def compare_versions(
        self,
        version_a_id: str,
        version_b_id: str,
        org_id: str,
    ) -> VersionComparisonResponse:
        """Compare two versions."""
        ...

    async def get_timeline(
        self,
        document_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
        entry_types: Optional[List[str]] = None,
    ) -> Tuple[List[TimelineEntry], int]:
        """Get timeline entries for a document."""
        ...

    async def get_timeline_stats(
        self,
        document_id: str,
        org_id: str,
    ) -> TimelineStatsResponse:
        """Get timeline statistics for a document."""
        ...

    async def apply_retention_policy(
        self,
        document_id: str,
        org_id: str,
        keep_count: int = 10,
    ) -> int:
        """Apply retention policy and return number of versions deleted."""
        ...


# =============================================================================
# Service Implementation
# =============================================================================


class TimelineService:
    """Service implementation for timeline operations."""

    def __init__(
        self,
        version_repo: IVersionRepository,
        snapshot_repo: ISnapshotRepository,
        timeline_repo: ITimelineEntryRepository,
        event_bus: EventBus,
    ):
        self.version_repo = version_repo
        self.snapshot_repo = snapshot_repo
        self.timeline_repo = timeline_repo
        self.event_bus = event_bus

    def _compute_content_hash(self, content: Optional[str]) -> str:
        """Compute SHA256 hash of content."""
        if not content:
            return hashlib.sha256(b"").hexdigest()
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    async def _create_timeline_entry(
        self,
        document_id: str,
        org_id: str,
        user_id: str,
        entry_type: str,
        description: str,
        version_id: Optional[str] = None,
        snapshot_id: Optional[str] = None,
        user_name: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> TimelineEntry:
        """Create a timeline entry."""
        entry = TimelineEntry(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            entry_type=entry_type,
            description=description,
            version_id=version_id,
            snapshot_id=snapshot_id,
            user_name=user_name,
            metadata_json=metadata or {},
        )
        entry = await self.timeline_repo.create(entry)

        await self.event_bus.publish_async(TimelineEntryCreated(
            org_id=org_id,
            user_id=user_id,
            entry_id=entry.id,
            document_id=document_id,
            entry_type=entry_type,
            description=description,
        ))

        return entry

    async def create_version(
        self,
        document_id: str,
        org_id: str,
        user_id: str,
        content: Optional[str],
        title: Optional[str] = None,
        version_type: str = VersionType.AUTO,
        change_summary: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        user_name: Optional[str] = None,
        file_size: Optional[int] = None,
        word_count: Optional[int] = None,
        page_count: Optional[int] = None,
    ) -> DocumentVersion:
        """Create a new version for a document."""
        # Get next version number
        version_number = await self.version_repo.get_next_version_number(
            document_id, org_id
        )

        # Compute content hash
        content_hash = self._compute_content_hash(content)

        # Mark all existing versions as not current
        await self.version_repo.mark_all_not_current(document_id, org_id)

        # Create new version
        version = DocumentVersion(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_number=version_number,
            version_type=version_type,
            content=content,
            content_hash=content_hash,
            title=title,
            file_size=file_size,
            word_count=word_count,
            page_count=page_count,
            change_summary=change_summary,
            metadata_json=metadata or {},
            is_current=True,
        )
        version = await self.version_repo.create(version)

        # Create timeline entry
        entry_description = change_summary or f"Version {version_number} created"
        if version_type == VersionType.RESTORE:
            entry_description = f"Restored to version {version_number}"
        elif version_type == VersionType.MANUAL:
            entry_description = f"Manual save (version {version_number})"

        await self._create_timeline_entry(
            document_id=document_id,
            org_id=org_id,
            user_id=user_id,
            entry_type=TimelineEntryType.UPDATED,
            description=entry_description,
            version_id=version.id,
            user_name=user_name,
            metadata={"version_type": version_type},
        )

        # Emit event
        await self.event_bus.publish_async(VersionCreated(
            org_id=org_id,
            user_id=user_id,
            version_id=version.id,
            document_id=document_id,
            version_number=version_number,
            version_type=version_type,
            content_hash=content_hash,
            change_summary=change_summary,
        ))

        return version

    async def get_version(
        self,
        version_id: str,
        org_id: str,
    ) -> DocumentVersion:
        """Get a version by ID."""
        version = await self.version_repo.get_by_id(version_id, org_id)
        if not version:
            raise NotFoundError(resource="Version", id=version_id)
        return version

    async def get_version_content(
        self,
        version_id: str,
        org_id: str,
    ) -> str:
        """Get the content of a version."""
        version = await self.get_version(version_id, org_id)
        return version.content or ""

    async def list_versions(
        self,
        document_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[DocumentVersion], int]:
        """List versions for a document."""
        return await self.version_repo.list_by_document(
            document_id, org_id, page, page_size
        )

    async def create_snapshot(
        self,
        document_id: str,
        org_id: str,
        user_id: str,
        name: str,
        description: Optional[str] = None,
        is_protected: bool = False,
        snapshot_type: str = SnapshotType.MANUAL,
        user_name: Optional[str] = None,
    ) -> DocumentSnapshot:
        """Create a snapshot of the current document state."""
        # Check for duplicate name
        existing = await self.snapshot_repo.get_by_name(document_id, name, org_id)
        if existing:
            raise ConflictError(f"Snapshot with name '{name}' already exists")

        # Get current version
        current_version = await self.version_repo.get_current_version(document_id, org_id)
        if not current_version:
            raise NotFoundError(
                resource="DocumentVersion",
                id=document_id,
                message=f"No current version found for document {document_id}"
            )

        # Create snapshot
        snapshot = DocumentSnapshot(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_id=current_version.id,
            name=name,
            description=description,
            snapshot_type=snapshot_type,
            is_protected=is_protected,
            metadata_json={},
        )
        snapshot = await self.snapshot_repo.create(snapshot)

        # Create timeline entry
        await self._create_timeline_entry(
            document_id=document_id,
            org_id=org_id,
            user_id=user_id,
            entry_type=TimelineEntryType.SNAPSHOT,
            description=f"Snapshot '{name}' created",
            version_id=current_version.id,
            snapshot_id=snapshot.id,
            user_name=user_name,
        )

        # Emit event
        await self.event_bus.publish_async(SnapshotTaken(
            org_id=org_id,
            user_id=user_id,
            snapshot_id=snapshot.id,
            document_id=document_id,
            version_id=current_version.id,
            version_number=current_version.version_number,
            snapshot_type=snapshot_type,
            name=name,
            is_protected=is_protected,
        ))

        return snapshot

    async def get_snapshot(
        self,
        snapshot_id: str,
        org_id: str,
    ) -> DocumentSnapshot:
        """Get a snapshot by ID."""
        snapshot = await self.snapshot_repo.get_by_id(snapshot_id, org_id)
        if not snapshot:
            raise NotFoundError(resource="Snapshot", id=snapshot_id)
        return snapshot

    async def list_snapshots(
        self,
        document_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[DocumentSnapshot], int]:
        """List snapshots for a document."""
        return await self.snapshot_repo.list_by_document(
            document_id, org_id, page, page_size
        )

    async def update_snapshot(
        self,
        snapshot_id: str,
        org_id: str,
        user_id: str,
        name: Optional[str] = None,
        description: Optional[str] = None,
        is_protected: Optional[bool] = None,
    ) -> DocumentSnapshot:
        """Update a snapshot."""
        snapshot = await self.get_snapshot(snapshot_id, org_id)

        # Check for duplicate name if name is being changed
        if name and name != snapshot.name:
            existing = await self.snapshot_repo.get_by_name(
                snapshot.document_id, name, org_id
            )
            if existing:
                raise ConflictError(f"Snapshot with name '{name}' already exists")
            snapshot.name = name

        if description is not None:
            snapshot.description = description

        if is_protected is not None:
            snapshot.is_protected = is_protected

        snapshot = await self.snapshot_repo.update(snapshot)
        return snapshot

    async def delete_snapshot(
        self,
        snapshot_id: str,
        org_id: str,
        user_id: str,
    ) -> bool:
        """Delete a snapshot."""
        snapshot = await self.get_snapshot(snapshot_id, org_id)

        was_protected = snapshot.is_protected
        name = snapshot.name
        document_id = snapshot.document_id

        success = await self.snapshot_repo.soft_delete(snapshot_id, org_id, user_id)

        if success:
            await self.event_bus.publish_async(SnapshotDeleted(
                org_id=org_id,
                user_id=user_id,
                snapshot_id=snapshot_id,
                document_id=document_id,
                name=name,
                was_protected=was_protected,
            ))

        return success

    async def restore_version(
        self,
        version_id: str,
        document_id: str,
        org_id: str,
        user_id: str,
        reason: Optional[str] = None,
        create_snapshot: bool = True,
        user_name: Optional[str] = None,
    ) -> RestoreResultResponse:
        """Restore a document to a previous version."""
        # Get the version to restore
        restore_version = await self.get_version(version_id, org_id)

        if restore_version.document_id != document_id:
            raise ValidationError("Version does not belong to this document")

        pre_restore_snapshot = None

        # Create snapshot of current state before restore
        if create_snapshot:
            current_version = await self.version_repo.get_current_version(
                document_id, org_id
            )
            if current_version:
                snapshot_name = f"Pre-restore backup ({datetime.utcnow().strftime('%Y-%m-%d %H:%M')})"
                try:
                    pre_restore_snapshot = await self.create_snapshot(
                        document_id=document_id,
                        org_id=org_id,
                        user_id=user_id,
                        name=snapshot_name,
                        description=f"Automatic backup before restoring to version {restore_version.version_number}",
                        is_protected=True,
                        snapshot_type=SnapshotType.AUTO,
                        user_name=user_name,
                    )
                except ConflictError:
                    # Snapshot name conflict, continue without backup
                    pass

        # Create new version with restored content
        new_version = await self.create_version(
            document_id=document_id,
            org_id=org_id,
            user_id=user_id,
            content=restore_version.content,
            title=restore_version.title,
            version_type=VersionType.RESTORE,
            change_summary=f"Restored from version {restore_version.version_number}",
            metadata={
                "restored_from_version_id": restore_version.id,
                "restored_from_version_number": restore_version.version_number,
                "reason": reason,
            },
            user_name=user_name,
            file_size=restore_version.file_size,
            word_count=restore_version.word_count,
            page_count=restore_version.page_count,
        )

        # Create timeline entry for restore
        await self._create_timeline_entry(
            document_id=document_id,
            org_id=org_id,
            user_id=user_id,
            entry_type=TimelineEntryType.RESTORED,
            description=f"Restored to version {restore_version.version_number}",
            version_id=new_version.id,
            user_name=user_name,
            metadata={
                "restored_from_version_id": restore_version.id,
                "restored_from_version_number": restore_version.version_number,
                "reason": reason,
            },
        )

        # Emit event
        await self.event_bus.publish_async(DocumentRestored(
            org_id=org_id,
            user_id=user_id,
            document_id=document_id,
            restored_to_version_id=restore_version.id,
            restored_to_version_number=restore_version.version_number,
            new_version_id=new_version.id,
            new_version_number=new_version.version_number,
            reason=reason,
            pre_restore_snapshot_id=pre_restore_snapshot.id if pre_restore_snapshot else None,
        ))

        return RestoreResultResponse(
            success=True,
            new_version=DocumentVersionResponse.from_orm_with_metadata(new_version),
            pre_restore_snapshot=DocumentSnapshotResponse.from_orm_with_version(pre_restore_snapshot) if pre_restore_snapshot else None,
            restored_from_version=DocumentVersionResponse.from_orm_with_metadata(restore_version),
            message=f"Successfully restored to version {restore_version.version_number}",
        )

    async def compare_versions(
        self,
        version_a_id: str,
        version_b_id: str,
        org_id: str,
    ) -> VersionComparisonResponse:
        """Compare two versions."""
        version_a = await self.get_version(version_a_id, org_id)
        version_b = await self.get_version(version_b_id, org_id)

        # Simple diff calculation
        content_a = version_a.content or ""
        content_b = version_b.content or ""

        lines_a = set(content_a.split("\n"))
        lines_b = set(content_b.split("\n"))

        additions = len(lines_b - lines_a)
        deletions = len(lines_a - lines_b)
        modifications = 0  # Would need more sophisticated diff for this

        diff_summary = f"{additions} additions, {deletions} deletions"

        changes = {
            "title_changed": version_a.title != version_b.title,
            "word_count_diff": (version_b.word_count or 0) - (version_a.word_count or 0),
            "content_hash_a": version_a.content_hash,
            "content_hash_b": version_b.content_hash,
        }

        # Emit comparison event
        await self.event_bus.publish_async(VersionCompared(
            org_id=org_id,
            user_id="",  # Would need to pass user_id
            document_id=version_a.document_id,
            version_a_id=version_a_id,
            version_a_number=version_a.version_number,
            version_b_id=version_b_id,
            version_b_number=version_b.version_number,
            additions=additions,
            deletions=deletions,
            modifications=modifications,
        ))

        return VersionComparisonResponse(
            version_a=DocumentVersionResponse.from_orm_with_metadata(version_a),
            version_b=DocumentVersionResponse.from_orm_with_metadata(version_b),
            changes=changes,
            diff_summary=diff_summary,
            additions=additions,
            deletions=deletions,
            modifications=modifications,
        )

    async def get_timeline(
        self,
        document_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
        entry_types: Optional[List[str]] = None,
    ) -> Tuple[List[TimelineEntry], int]:
        """Get timeline entries for a document."""
        return await self.timeline_repo.list_by_document(
            document_id, org_id, page, page_size, entry_types
        )

    async def get_timeline_stats(
        self,
        document_id: str,
        org_id: str,
    ) -> TimelineStatsResponse:
        """Get timeline statistics for a document."""
        total_versions = await self.version_repo.count_by_document(document_id, org_id)
        total_snapshots = await self.snapshot_repo.count_by_document(document_id, org_id)
        total_entries = await self.timeline_repo.count_by_document(document_id, org_id)
        protected_count = await self.snapshot_repo.count_protected(document_id, org_id)

        current_version = await self.version_repo.get_current_version(document_id, org_id)
        oldest_version = await self.version_repo.get_oldest_version(document_id, org_id)

        oldest_date = oldest_version.created_at if oldest_version else None
        latest_date = current_version.created_at if current_version else None

        # Calculate average changes per day
        avg_changes = 0.0
        if oldest_date and latest_date and total_versions > 1:
            days = max((latest_date - oldest_date).days, 1)
            avg_changes = round(total_versions / days, 2)

        return TimelineStatsResponse(
            document_id=document_id,
            total_versions=total_versions,
            total_snapshots=total_snapshots,
            total_timeline_entries=total_entries,
            current_version_number=current_version.version_number if current_version else 0,
            oldest_version_date=oldest_date,
            latest_version_date=latest_date,
            protected_snapshots_count=protected_count,
            average_changes_per_day=avg_changes,
        )

    async def apply_retention_policy(
        self,
        document_id: str,
        org_id: str,
        keep_count: int = 10,
    ) -> int:
        """Apply retention policy and return number of versions deleted."""
        versions_to_delete = await self.version_repo.get_versions_to_delete_by_retention(
            document_id, org_id, keep_count
        )

        deleted_count = 0
        deleted_ids = []

        for version in versions_to_delete:
            # Check if version has protected snapshots
            # (We would need a query for this in production)
            success = await self.version_repo.soft_delete(version.id, org_id)
            if success:
                deleted_count += 1
                deleted_ids.append(version.id)

                await self.event_bus.publish_async(VersionDeleted(
                    org_id=org_id,
                    user_id="retention_policy",
                    version_id=version.id,
                    document_id=document_id,
                    version_number=version.version_number,
                    deleted_by="retention_policy",
                ))

        if deleted_count > 0:
            protected_count = await self.snapshot_repo.count_protected(document_id, org_id)
            remaining_count = await self.version_repo.count_by_document(document_id, org_id)

            await self.event_bus.publish_async(RetentionPolicyApplied(
                org_id=org_id,
                user_id="system",
                document_id=document_id,
                versions_deleted=deleted_count,
                versions_retained=remaining_count,
                protected_snapshots_count=protected_count,
                deleted_version_ids=deleted_ids,
                policy_type="count_based",
            ))

        return deleted_count
