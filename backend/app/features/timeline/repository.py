"""
Repository layer for the timeline module.

Provides data access for:
- Document versions
- Snapshots
- Timeline entries
"""

from typing import Protocol, Optional, List, Tuple, Dict, Any
from datetime import datetime

from sqlalchemy import select, update, delete, and_, desc, asc, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.features.timeline.models import (
    DocumentVersion,
    DocumentSnapshot,
    TimelineEntry,
    VersionType,
    SnapshotType,
)


# =============================================================================
# Protocols (Interfaces)
# =============================================================================


class IVersionRepository(Protocol):
    """Protocol for document version repository operations."""

    async def create(self, version: DocumentVersion) -> DocumentVersion:
        """Create a new version."""
        ...

    async def get_by_id(
        self,
        version_id: str,
        org_id: str,
    ) -> Optional[DocumentVersion]:
        """Get version by ID."""
        ...

    async def get_current_version(
        self,
        document_id: str,
        org_id: str,
    ) -> Optional[DocumentVersion]:
        """Get the current (latest) version for a document."""
        ...

    async def list_by_document(
        self,
        document_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[DocumentVersion], int]:
        """List versions for a document with pagination."""
        ...

    async def get_next_version_number(
        self,
        document_id: str,
        org_id: str,
    ) -> int:
        """Get the next version number for a document."""
        ...

    async def mark_all_not_current(
        self,
        document_id: str,
        org_id: str,
    ) -> None:
        """Mark all versions of a document as not current."""
        ...

    async def soft_delete(
        self,
        version_id: str,
        org_id: str,
        user_id: Optional[str] = None,
    ) -> bool:
        """Soft delete a version."""
        ...

    async def count_by_document(
        self,
        document_id: str,
        org_id: str,
    ) -> int:
        """Count versions for a document."""
        ...


class ISnapshotRepository(Protocol):
    """Protocol for document snapshot repository operations."""

    async def create(self, snapshot: DocumentSnapshot) -> DocumentSnapshot:
        """Create a new snapshot."""
        ...

    async def get_by_id(
        self,
        snapshot_id: str,
        org_id: str,
    ) -> Optional[DocumentSnapshot]:
        """Get snapshot by ID."""
        ...

    async def get_by_name(
        self,
        document_id: str,
        name: str,
        org_id: str,
    ) -> Optional[DocumentSnapshot]:
        """Get snapshot by name for a document."""
        ...

    async def list_by_document(
        self,
        document_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[DocumentSnapshot], int]:
        """List snapshots for a document with pagination."""
        ...

    async def update(
        self,
        snapshot: DocumentSnapshot,
    ) -> DocumentSnapshot:
        """Update a snapshot."""
        ...

    async def soft_delete(
        self,
        snapshot_id: str,
        org_id: str,
        user_id: Optional[str] = None,
    ) -> bool:
        """Soft delete a snapshot."""
        ...

    async def count_by_document(
        self,
        document_id: str,
        org_id: str,
    ) -> int:
        """Count snapshots for a document."""
        ...

    async def count_protected(
        self,
        document_id: str,
        org_id: str,
    ) -> int:
        """Count protected snapshots for a document."""
        ...


class ITimelineEntryRepository(Protocol):
    """Protocol for timeline entry repository operations."""

    async def create(self, entry: TimelineEntry) -> TimelineEntry:
        """Create a new timeline entry."""
        ...

    async def get_by_id(
        self,
        entry_id: str,
        org_id: str,
    ) -> Optional[TimelineEntry]:
        """Get timeline entry by ID."""
        ...

    async def list_by_document(
        self,
        document_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
        entry_types: Optional[List[str]] = None,
    ) -> Tuple[List[TimelineEntry], int]:
        """List timeline entries for a document with pagination."""
        ...

    async def count_by_document(
        self,
        document_id: str,
        org_id: str,
    ) -> int:
        """Count timeline entries for a document."""
        ...


# =============================================================================
# Repository Implementations
# =============================================================================


class VersionRepository:
    """Repository implementation for document versions."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, version: DocumentVersion) -> DocumentVersion:
        """Create a new version."""
        self.db.add(version)
        await self.db.flush()
        return version

    async def get_by_id(
        self,
        version_id: str,
        org_id: str,
    ) -> Optional[DocumentVersion]:
        """Get version by ID."""
        stmt = select(DocumentVersion).where(
            and_(
                DocumentVersion.id == version_id,
                DocumentVersion.org_id == org_id,
                DocumentVersion.is_deleted == False,
            )
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_current_version(
        self,
        document_id: str,
        org_id: str,
    ) -> Optional[DocumentVersion]:
        """Get the current (latest) version for a document."""
        stmt = select(DocumentVersion).where(
            and_(
                DocumentVersion.document_id == document_id,
                DocumentVersion.org_id == org_id,
                DocumentVersion.is_current == True,
                DocumentVersion.is_deleted == False,
            )
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_document(
        self,
        document_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[DocumentVersion], int]:
        """List versions for a document with pagination."""
        # Base conditions
        conditions = and_(
            DocumentVersion.document_id == document_id,
            DocumentVersion.org_id == org_id,
            DocumentVersion.is_deleted == False,
        )

        # Count total
        count_stmt = select(func.count()).select_from(DocumentVersion).where(conditions)
        total = await self.db.scalar(count_stmt) or 0

        # Get paginated items
        offset = (page - 1) * page_size
        stmt = (
            select(DocumentVersion)
            .where(conditions)
            .order_by(desc(DocumentVersion.version_number))
            .offset(offset)
            .limit(page_size)
        )

        result = await self.db.execute(stmt)
        items = list(result.scalars().all())

        return items, total

    async def get_next_version_number(
        self,
        document_id: str,
        org_id: str,
    ) -> int:
        """Get the next version number for a document."""
        stmt = select(func.max(DocumentVersion.version_number)).where(
            and_(
                DocumentVersion.document_id == document_id,
                DocumentVersion.org_id == org_id,
            )
        )
        max_version = await self.db.scalar(stmt)
        return (max_version or 0) + 1

    async def mark_all_not_current(
        self,
        document_id: str,
        org_id: str,
    ) -> None:
        """Mark all versions of a document as not current."""
        stmt = (
            update(DocumentVersion)
            .where(
                and_(
                    DocumentVersion.document_id == document_id,
                    DocumentVersion.org_id == org_id,
                )
            )
            .values(is_current=False)
        )
        await self.db.execute(stmt)

    async def soft_delete(
        self,
        version_id: str,
        org_id: str,
        user_id: Optional[str] = None,
    ) -> bool:
        """Soft delete a version."""
        version = await self.get_by_id(version_id, org_id)
        if not version:
            return False

        version.soft_delete(user_id)
        await self.db.flush()
        return True

    async def count_by_document(
        self,
        document_id: str,
        org_id: str,
    ) -> int:
        """Count versions for a document."""
        stmt = select(func.count()).select_from(DocumentVersion).where(
            and_(
                DocumentVersion.document_id == document_id,
                DocumentVersion.org_id == org_id,
                DocumentVersion.is_deleted == False,
            )
        )
        return await self.db.scalar(stmt) or 0

    async def get_oldest_version(
        self,
        document_id: str,
        org_id: str,
    ) -> Optional[DocumentVersion]:
        """Get the oldest version for a document."""
        stmt = (
            select(DocumentVersion)
            .where(
                and_(
                    DocumentVersion.document_id == document_id,
                    DocumentVersion.org_id == org_id,
                    DocumentVersion.is_deleted == False,
                )
            )
            .order_by(asc(DocumentVersion.version_number))
            .limit(1)
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_versions_to_delete_by_retention(
        self,
        document_id: str,
        org_id: str,
        keep_count: int,
    ) -> List[DocumentVersion]:
        """Get versions that should be deleted by retention policy."""
        # Get all versions except the most recent 'keep_count'
        stmt = (
            select(DocumentVersion)
            .where(
                and_(
                    DocumentVersion.document_id == document_id,
                    DocumentVersion.org_id == org_id,
                    DocumentVersion.is_deleted == False,
                    DocumentVersion.is_current == False,  # Never delete current
                )
            )
            .order_by(desc(DocumentVersion.version_number))
            .offset(keep_count - 1)  # -1 because we keep current separately
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())


class SnapshotRepository:
    """Repository implementation for document snapshots."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, snapshot: DocumentSnapshot) -> DocumentSnapshot:
        """Create a new snapshot."""
        self.db.add(snapshot)
        await self.db.flush()
        return snapshot

    async def get_by_id(
        self,
        snapshot_id: str,
        org_id: str,
    ) -> Optional[DocumentSnapshot]:
        """Get snapshot by ID with version loaded."""
        stmt = (
            select(DocumentSnapshot)
            .options(selectinload(DocumentSnapshot.version))
            .where(
                and_(
                    DocumentSnapshot.id == snapshot_id,
                    DocumentSnapshot.org_id == org_id,
                    DocumentSnapshot.is_deleted == False,
                )
            )
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_name(
        self,
        document_id: str,
        name: str,
        org_id: str,
    ) -> Optional[DocumentSnapshot]:
        """Get snapshot by name for a document."""
        stmt = (
            select(DocumentSnapshot)
            .options(selectinload(DocumentSnapshot.version))
            .where(
                and_(
                    DocumentSnapshot.document_id == document_id,
                    DocumentSnapshot.name == name,
                    DocumentSnapshot.org_id == org_id,
                    DocumentSnapshot.is_deleted == False,
                )
            )
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_document(
        self,
        document_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[DocumentSnapshot], int]:
        """List snapshots for a document with pagination."""
        conditions = and_(
            DocumentSnapshot.document_id == document_id,
            DocumentSnapshot.org_id == org_id,
            DocumentSnapshot.is_deleted == False,
        )

        # Count total
        count_stmt = select(func.count()).select_from(DocumentSnapshot).where(conditions)
        total = await self.db.scalar(count_stmt) or 0

        # Get paginated items
        offset = (page - 1) * page_size
        stmt = (
            select(DocumentSnapshot)
            .options(selectinload(DocumentSnapshot.version))
            .where(conditions)
            .order_by(desc(DocumentSnapshot.created_at))
            .offset(offset)
            .limit(page_size)
        )

        result = await self.db.execute(stmt)
        items = list(result.scalars().all())

        return items, total

    async def update(
        self,
        snapshot: DocumentSnapshot,
    ) -> DocumentSnapshot:
        """Update a snapshot."""
        await self.db.flush()
        return snapshot

    async def soft_delete(
        self,
        snapshot_id: str,
        org_id: str,
        user_id: Optional[str] = None,
    ) -> bool:
        """Soft delete a snapshot."""
        snapshot = await self.get_by_id(snapshot_id, org_id)
        if not snapshot:
            return False

        snapshot.soft_delete(user_id)
        await self.db.flush()
        return True

    async def count_by_document(
        self,
        document_id: str,
        org_id: str,
    ) -> int:
        """Count snapshots for a document."""
        stmt = select(func.count()).select_from(DocumentSnapshot).where(
            and_(
                DocumentSnapshot.document_id == document_id,
                DocumentSnapshot.org_id == org_id,
                DocumentSnapshot.is_deleted == False,
            )
        )
        return await self.db.scalar(stmt) or 0

    async def count_protected(
        self,
        document_id: str,
        org_id: str,
    ) -> int:
        """Count protected snapshots for a document."""
        stmt = select(func.count()).select_from(DocumentSnapshot).where(
            and_(
                DocumentSnapshot.document_id == document_id,
                DocumentSnapshot.org_id == org_id,
                DocumentSnapshot.is_protected == True,
                DocumentSnapshot.is_deleted == False,
            )
        )
        return await self.db.scalar(stmt) or 0


class TimelineEntryRepository:
    """Repository implementation for timeline entries."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, entry: TimelineEntry) -> TimelineEntry:
        """Create a new timeline entry."""
        self.db.add(entry)
        await self.db.flush()
        return entry

    async def get_by_id(
        self,
        entry_id: str,
        org_id: str,
    ) -> Optional[TimelineEntry]:
        """Get timeline entry by ID."""
        stmt = (
            select(TimelineEntry)
            .options(selectinload(TimelineEntry.version))
            .where(
                and_(
                    TimelineEntry.id == entry_id,
                    TimelineEntry.org_id == org_id,
                )
            )
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_document(
        self,
        document_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
        entry_types: Optional[List[str]] = None,
    ) -> Tuple[List[TimelineEntry], int]:
        """List timeline entries for a document with pagination."""
        conditions = [
            TimelineEntry.document_id == document_id,
            TimelineEntry.org_id == org_id,
        ]

        if entry_types:
            conditions.append(TimelineEntry.entry_type.in_(entry_types))

        combined_conditions = and_(*conditions)

        # Count total
        count_stmt = select(func.count()).select_from(TimelineEntry).where(combined_conditions)
        total = await self.db.scalar(count_stmt) or 0

        # Get paginated items
        offset = (page - 1) * page_size
        stmt = (
            select(TimelineEntry)
            .options(selectinload(TimelineEntry.version))
            .where(combined_conditions)
            .order_by(desc(TimelineEntry.created_at))
            .offset(offset)
            .limit(page_size)
        )

        result = await self.db.execute(stmt)
        items = list(result.scalars().all())

        return items, total

    async def count_by_document(
        self,
        document_id: str,
        org_id: str,
    ) -> int:
        """Count timeline entries for a document."""
        stmt = select(func.count()).select_from(TimelineEntry).where(
            and_(
                TimelineEntry.document_id == document_id,
                TimelineEntry.org_id == org_id,
            )
        )
        return await self.db.scalar(stmt) or 0
