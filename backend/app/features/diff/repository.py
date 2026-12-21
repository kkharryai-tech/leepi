"""
Repository layer for the Diff module.

Provides data access patterns for diff results and sessions.
"""

from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple, Protocol, runtime_checkable

from sqlalchemy import select, update, delete, func, desc, and_
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.logging import get_logger
from app.features.diff.models import DiffResult, DiffSession, DiffSnapshot

logger = get_logger(__name__)


@runtime_checkable
class IDiffResultRepository(Protocol):
    """Protocol for diff result repository."""

    async def create(
        self,
        org_id: str,
        user_id: str,
        diff_type: str,
        source_type: str,
        **kwargs,
    ) -> DiffResult:
        """Create a new diff result."""
        ...

    async def get_by_id(
        self,
        diff_id: str,
        org_id: str,
    ) -> Optional[DiffResult]:
        """Get a diff result by ID."""
        ...

    async def get_user_history(
        self,
        org_id: str,
        user_id: str,
        page: int = 1,
        page_size: int = 20,
        diff_type: Optional[str] = None,
    ) -> Tuple[List[DiffResult], int]:
        """Get user's diff history."""
        ...

    async def delete(
        self,
        diff_id: str,
        org_id: str,
    ) -> bool:
        """Delete a diff result."""
        ...


class DiffResultRepository(IDiffResultRepository):
    """Repository for diff result operations."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(
        self,
        org_id: str,
        user_id: str,
        diff_type: str,
        source_type: str,
        original_text: Optional[str] = None,
        modified_text: Optional[str] = None,
        original_document_id: Optional[str] = None,
        modified_document_id: Optional[str] = None,
        original_version: Optional[int] = None,
        modified_version: Optional[int] = None,
        diff_format: str = "unified",
        diff_output: Optional[str] = None,
        additions: int = 0,
        deletions: int = 0,
        modifications: int = 0,
        similarity_score: Optional[float] = None,
        options: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> DiffResult:
        """Create a new diff result."""
        diff_result = DiffResult(
            org_id=org_id,
            created_by_id=user_id,
            diff_type=diff_type,
            source_type=source_type,
            original_text=original_text,
            modified_text=modified_text,
            original_document_id=original_document_id,
            modified_document_id=modified_document_id,
            original_version=original_version,
            modified_version=modified_version,
            diff_format=diff_format,
            diff_output=diff_output,
            additions=additions,
            deletions=deletions,
            modifications=modifications,
            similarity_score=similarity_score,
            options=options or {},
            session_id=session_id,
        )

        self._session.add(diff_result)
        await self._session.commit()
        await self._session.refresh(diff_result)

        logger.info(
            "diff_result_created",
            diff_id=diff_result.id,
            diff_type=diff_type,
            source_type=source_type,
            org_id=org_id,
        )

        return diff_result

    async def get_by_id(
        self,
        diff_id: str,
        org_id: str,
    ) -> Optional[DiffResult]:
        """Get a diff result by ID."""
        stmt = select(DiffResult).where(
            and_(
                DiffResult.id == diff_id,
                DiffResult.org_id == org_id,
            )
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_user_history(
        self,
        org_id: str,
        user_id: str,
        page: int = 1,
        page_size: int = 20,
        diff_type: Optional[str] = None,
        source_type: Optional[str] = None,
    ) -> Tuple[List[DiffResult], int]:
        """Get user's diff history."""
        conditions = [
            DiffResult.org_id == org_id,
            DiffResult.created_by_id == user_id,
        ]

        if diff_type:
            conditions.append(DiffResult.diff_type == diff_type)
        if source_type:
            conditions.append(DiffResult.source_type == source_type)

        # Count query
        count_stmt = select(func.count(DiffResult.id)).where(and_(*conditions))
        count_result = await self._session.execute(count_stmt)
        total = count_result.scalar_one()

        # Data query
        stmt = (
            select(DiffResult)
            .where(and_(*conditions))
            .order_by(desc(DiffResult.created_at))
            .offset((page - 1) * page_size)
            .limit(page_size)
        )

        data_result = await self._session.execute(stmt)
        results = list(data_result.scalars().all())
        return results, total

    async def delete(
        self,
        diff_id: str,
        org_id: str,
    ) -> bool:
        """Delete a diff result."""
        stmt = delete(DiffResult).where(
            and_(
                DiffResult.id == diff_id,
                DiffResult.org_id == org_id,
            )
        )
        result = await self._session.execute(stmt)
        await self._session.commit()

        if result.rowcount > 0:  # type: ignore[attr-defined]
            logger.info(
                "diff_result_deleted",
                diff_id=diff_id,
                org_id=org_id,
            )
            return True
        return False

    async def delete_history(
        self,
        org_id: str,
        user_id: str,
    ) -> int:
        """Delete all diff history for a user."""
        stmt = delete(DiffResult).where(
            and_(
                DiffResult.org_id == org_id,
                DiffResult.created_by_id == user_id,
            )
        )
        result = await self._session.execute(stmt)
        await self._session.commit()

        logger.info(
            "diff_history_cleared",
            user_id=user_id,
            org_id=org_id,
            deleted_count=result.rowcount,  # type: ignore[attr-defined]
        )

        return result.rowcount  # type: ignore[attr-defined]


@runtime_checkable
class IDiffSessionRepository(Protocol):
    """Protocol for diff session repository."""

    async def create(
        self,
        org_id: str,
        user_id: str,
        name: str,
        **kwargs,
    ) -> DiffSession:
        """Create a new diff session."""
        ...

    async def get_by_id(
        self,
        session_id: str,
        org_id: str,
    ) -> Optional[DiffSession]:
        """Get a session by ID."""
        ...


class DiffSessionRepository(IDiffSessionRepository):
    """Repository for diff session operations."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(
        self,
        org_id: str,
        user_id: str,
        name: str,
        description: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
    ) -> DiffSession:
        """Create a new diff session."""
        diff_session = DiffSession(
            org_id=org_id,
            created_by_id=user_id,
            name=name,
            description=description,
            document_ids=document_ids or [],
        )

        self._session.add(diff_session)
        await self._session.commit()
        await self._session.refresh(diff_session)

        logger.info(
            "diff_session_created",
            session_id=diff_session.id,
            name=name,
            org_id=org_id,
        )

        return diff_session

    async def get_by_id(
        self,
        session_id: str,
        org_id: str,
    ) -> Optional[DiffSession]:
        """Get a session by ID."""
        stmt = select(DiffSession).where(
            and_(
                DiffSession.id == session_id,
                DiffSession.org_id == org_id,
                DiffSession.is_deleted == False,
            )
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_sessions(
        self,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[DiffSession], int]:
        """List sessions for an organization."""
        conditions = [
            DiffSession.org_id == org_id,
            DiffSession.is_deleted == False,
        ]

        # Count query
        count_stmt = select(func.count(DiffSession.id)).where(and_(*conditions))
        count_result = await self._session.execute(count_stmt)
        total = count_result.scalar_one()

        # Data query
        stmt = (
            select(DiffSession)
            .where(and_(*conditions))
            .order_by(desc(DiffSession.created_at))
            .offset((page - 1) * page_size)
            .limit(page_size)
        )

        data_result = await self._session.execute(stmt)
        results = list(data_result.scalars().all())
        return results, total

    async def update(
        self,
        session_id: str,
        org_id: str,
        name: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Optional[DiffSession]:
        """Update a session."""
        diff_session = await self.get_by_id(session_id, org_id)
        if not diff_session:
            return None

        if name is not None:
            diff_session.name = name
        if description is not None:
            diff_session.description = description

        diff_session.updated_at = datetime.utcnow()
        await self._session.commit()
        await self._session.refresh(diff_session)

        logger.info(
            "diff_session_updated",
            session_id=session_id,
            org_id=org_id,
        )

        return diff_session

    async def delete(
        self,
        session_id: str,
        org_id: str,
        user_id: str,
    ) -> bool:
        """Soft delete a session."""
        diff_session = await self.get_by_id(session_id, org_id)
        if not diff_session:
            return False

        diff_session.soft_delete(user_id)
        await self._session.commit()

        logger.info(
            "diff_session_deleted",
            session_id=session_id,
            org_id=org_id,
        )

        return True

    async def add_document(
        self,
        session_id: str,
        org_id: str,
        document_id: str,
    ) -> Optional[DiffSession]:
        """Add a document to session."""
        diff_session = await self.get_by_id(session_id, org_id)
        if not diff_session:
            return None

        if document_id not in diff_session.document_ids:
            diff_session.document_ids = diff_session.document_ids + [document_id]
            diff_session.updated_at = datetime.utcnow()
            await self._session.commit()
            await self._session.refresh(diff_session)

        return diff_session

    async def remove_document(
        self,
        session_id: str,
        org_id: str,
        document_id: str,
    ) -> Optional[DiffSession]:
        """Remove a document from session."""
        diff_session = await self.get_by_id(session_id, org_id)
        if not diff_session:
            return None

        if document_id in diff_session.document_ids:
            diff_session.document_ids = [
                d for d in diff_session.document_ids if d != document_id
            ]
            diff_session.updated_at = datetime.utcnow()
            await self._session.commit()
            await self._session.refresh(diff_session)

        return diff_session


class DiffSnapshotRepository:
    """Repository for diff snapshot operations."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(
        self,
        org_id: str,
        user_id: str,
        content: str,
        content_hash: str,
        source_type: str,
        document_id: Optional[str] = None,
        version: Optional[int] = None,
        label: Optional[str] = None,
    ) -> DiffSnapshot:
        """Create a new snapshot."""
        snapshot = DiffSnapshot(
            org_id=org_id,
            created_by_id=user_id,
            content=content,
            content_hash=content_hash,
            source_type=source_type,
            document_id=document_id,
            version=version,
            label=label,
        )

        self._session.add(snapshot)
        await self._session.commit()
        await self._session.refresh(snapshot)

        return snapshot

    async def get_by_hash(
        self,
        content_hash: str,
        org_id: str,
    ) -> Optional[DiffSnapshot]:
        """Get a snapshot by content hash."""
        stmt = select(DiffSnapshot).where(
            and_(
                DiffSnapshot.content_hash == content_hash,
                DiffSnapshot.org_id == org_id,
            )
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_document(
        self,
        document_id: str,
        org_id: str,
        version: Optional[int] = None,
    ) -> Optional[DiffSnapshot]:
        """Get snapshot for a document."""
        conditions = [
            DiffSnapshot.document_id == document_id,
            DiffSnapshot.org_id == org_id,
        ]
        if version is not None:
            conditions.append(DiffSnapshot.version == version)

        stmt = (
            select(DiffSnapshot)
            .where(and_(*conditions))
            .order_by(desc(DiffSnapshot.created_at))
            .limit(1)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()
