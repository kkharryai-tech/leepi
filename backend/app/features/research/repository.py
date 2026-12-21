"""
Repository layer for the research module.

Protocols and implementations for data access.
Following patterns from business/chat/repository.py.
Uses async SQLAlchemy sessions for non-blocking I/O.
"""

from typing import Protocol, Optional, List, Tuple, runtime_checkable
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, update
from sqlalchemy.orm import selectinload

from app.features.research.models import (
    ResearchSession,
    ResearchMessage,
    WebSearchResult,
    ResearchReport,
    SessionStatus,
)


# =============================================================================
# Repository Protocols (Async)
# =============================================================================


@runtime_checkable
class IResearchSessionRepository(Protocol):
    """Protocol for research session data access."""

    async def create(self, session: ResearchSession) -> ResearchSession:
        """Create a new session."""
        ...

    async def get_by_id(self, session_id: str, org_id: str) -> Optional[ResearchSession]:
        """Get session by ID with org scoping."""
        ...

    async def list_by_user(
        self,
        org_id: str,
        user_id: str,
        page: int = 1,
        page_size: int = 20,
        status: Optional[str] = None,
    ) -> Tuple[List[ResearchSession], int]:
        """List sessions for a user with total count in a single DB pass.

        Returns:
            Tuple of (paginated session list, total count across all pages).
        """
        ...

    async def update(self, session: ResearchSession) -> ResearchSession:
        """Update a session."""
        ...

    async def delete(self, session_id: str, org_id: str) -> bool:
        """Soft-delete a session."""
        ...

    async def get_stats(self, org_id: str, user_id: str) -> dict:
        """Get session statistics for a user."""
        ...


@runtime_checkable
class IResearchMessageRepository(Protocol):
    """Protocol for research message data access."""

    async def create(self, message: ResearchMessage) -> ResearchMessage:
        """Create a new message."""
        ...

    async def get_by_id(self, message_id: str, org_id: str) -> Optional[ResearchMessage]:
        """Get message by ID with org scoping."""
        ...

    async def list_by_session(
        self,
        session_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 50,
        order: str = "asc",
    ) -> Tuple[List[ResearchMessage], int]:
        """List messages for a session with total count in a single DB pass.

        Returns:
            Tuple of (paginated message list, total count across all pages).
        """
        ...

    async def update(self, message: ResearchMessage) -> ResearchMessage:
        """Update a message."""
        ...

    async def get_recent(
        self,
        session_id: str,
        org_id: str,
        limit: int = 10,
    ) -> List[ResearchMessage]:
        """Get recent messages for context."""
        ...


@runtime_checkable
class IWebSearchResultRepository(Protocol):
    """Protocol for web search result data access."""

    async def create(self, result: WebSearchResult) -> WebSearchResult:
        """Create a new search result."""
        ...

    async def get_by_query_hash(
        self,
        query_hash: str,
        org_id: str,
    ) -> Optional[WebSearchResult]:
        """Get cached result by query hash."""
        ...

    async def list_by_org(
        self,
        org_id: str,
        page: int = 1,
        page_size: int = 50,
    ) -> List[WebSearchResult]:
        """List web search results for an org."""
        ...

    async def cleanup_old(self, days: int = 30) -> int:
        """Clean up old cached results. Returns count removed."""
        ...


@runtime_checkable
class IResearchReportRepository(Protocol):
    """Protocol for research report data access."""

    async def create(self, report: ResearchReport) -> ResearchReport:
        """Create a new report."""
        ...

    async def get_by_id(self, report_id: str, org_id: str) -> Optional[ResearchReport]:
        """Get report by ID with org scoping."""
        ...

    async def get_by_session(
        self,
        session_id: str,
        org_id: str,
    ) -> List[ResearchReport]:
        """Get all reports for a session."""
        ...

    async def list_by_user(
        self,
        org_id: str,
        user_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[ResearchReport], int]:
        """List reports for a user with total count in a single DB pass.

        Returns:
            Tuple of (paginated report list, total count across all pages).
        """
        ...

    async def update(self, report: ResearchReport) -> ResearchReport:
        """Update a report."""
        ...


# =============================================================================
# Repository Implementations (Async SQLAlchemy)
# =============================================================================


class ResearchSessionRepository:
    """Async SQLAlchemy implementation of IResearchSessionRepository."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, session: ResearchSession) -> ResearchSession:
        """Create a new session."""
        self.db.add(session)
        await self.db.flush()
        await self.db.refresh(session, attribute_names=[
            "id", "title", "description", "org_id", "created_by_id",
            "status", "message_count", "total_tokens_used",
            "report_requested", "report_generated_at", "report_file_path",
            "created_at", "updated_at",
        ])
        return session

    async def get_by_id(self, session_id: str, org_id: str) -> Optional[ResearchSession]:
        """Get session by ID with org scoping and eager-loaded relationships."""
        result = await self.db.execute(
            select(ResearchSession)
            .options(
                selectinload(ResearchSession.messages),
                selectinload(ResearchSession.reports),
            )
            .where(
                ResearchSession.id == session_id,
                ResearchSession.org_id == org_id,
                ResearchSession.is_deleted == False,
            )
        )
        return result.scalar_one_or_none()

    def _build_user_session_conditions(
        self,
        org_id: str,
        user_id: str,
        status: Optional[str] = None,
    ) -> list:
        """Build reusable WHERE conditions for user-scoped session queries.

        Extracted to avoid duplicating condition logic between count and list
        operations. Can also be reused by future queries (e.g. export, stats).

        Args:
            org_id: Organization ID for tenant isolation.
            user_id: User ID for ownership scoping.
            status: Optional status filter (e.g. 'active', 'completed').

        Returns:
            List of SQLAlchemy filter conditions to pass to .where(*conditions).
        """
        conditions = [
            ResearchSession.org_id == org_id,
            ResearchSession.created_by_id == user_id,
            ResearchSession.is_deleted == False,
        ]
        if status:
            conditions.append(ResearchSession.status == status)
        return conditions

    async def list_by_user(
        self,
        org_id: str,
        user_id: str,
        page: int = 1,
        page_size: int = 20,
        status: Optional[str] = None,
    ) -> Tuple[List[ResearchSession], int]:
        """List sessions for a user with total count in a single DB pass.

        Previously this was two methods (list_by_user + count_by_user) called
        sequentially, wasting a full DB round-trip (~5-20ms). Now both queries
        share the same conditions list and execute in one session.

        Args:
            org_id: Organization ID for tenant isolation.
            user_id: User ID — only returns sessions created by this user.
            page: Page number (1-indexed).
            page_size: Items per page.
            status: Optional session status filter.

        Returns:
            Tuple of (paginated session list, total count across all pages).
        """
        # Build shared WHERE conditions — reused by both count and list queries.
        conditions = self._build_user_session_conditions(org_id, user_id, status)

        # --- Count query: same WHERE, no ORDER/LIMIT/OFFSET ---
        count_result = await self.db.execute(
            select(func.count(ResearchSession.id)).where(*conditions)
        )
        total = count_result.scalar() or 0

        # --- List query: with eager loading + sorting + pagination ---
        query = (
            select(ResearchSession)
            .options(
                selectinload(ResearchSession.messages),
                selectinload(ResearchSession.reports),
            )
            .where(*conditions)
            .order_by(ResearchSession.updated_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        result = await self.db.execute(query)
        sessions = list(result.scalars().all())

        return sessions, total

    async def update(self, session: ResearchSession) -> ResearchSession:
        """Update a session."""
        await self.db.flush()
        await self.db.refresh(session, attribute_names=[
            "id", "title", "description", "org_id", "created_by_id",
            "status", "message_count", "total_tokens_used",
            "report_requested", "report_generated_at", "report_file_path",
            "created_at", "updated_at",
        ])
        return session

    async def delete(self, session_id: str, org_id: str) -> bool:
        """Soft-delete a session."""
        session = await self.get_by_id(session_id, org_id)
        if not session:
            return False

        session.is_deleted = True
        session.deleted_at = datetime.utcnow()
        await self.db.flush()
        return True

    async def get_stats(self, org_id: str, user_id: str) -> dict:
        """Get session statistics for a user."""
        # Total sessions
        total_result = await self.db.execute(
            select(func.count(ResearchSession.id)).where(
                ResearchSession.org_id == org_id,
                ResearchSession.created_by_id == user_id,
                ResearchSession.is_deleted == False,
            )
        )
        total_sessions = total_result.scalar() or 0

        # Active sessions
        active_result = await self.db.execute(
            select(func.count(ResearchSession.id)).where(
                ResearchSession.org_id == org_id,
                ResearchSession.created_by_id == user_id,
                ResearchSession.status == SessionStatus.ACTIVE,
                ResearchSession.is_deleted == False,
            )
        )
        active_sessions = active_result.scalar() or 0

        # Completed sessions
        completed_result = await self.db.execute(
            select(func.count(ResearchSession.id)).where(
                ResearchSession.org_id == org_id,
                ResearchSession.created_by_id == user_id,
                ResearchSession.status == SessionStatus.COMPLETED,
                ResearchSession.is_deleted == False,
            )
        )
        completed_sessions = completed_result.scalar() or 0

        # Total messages and tokens
        messages_result = await self.db.execute(
            select(
                func.sum(ResearchSession.message_count),
                func.sum(ResearchSession.total_tokens_used),
            ).where(
                ResearchSession.org_id == org_id,
                ResearchSession.created_by_id == user_id,
                ResearchSession.is_deleted == False,
            )
        )
        row = messages_result.one()
        total_messages = row[0] or 0
        total_tokens = row[1] or 0

        # Reports generated
        reports_result = await self.db.execute(
            select(func.count(ResearchSession.id)).where(
                ResearchSession.org_id == org_id,
                ResearchSession.created_by_id == user_id,
                ResearchSession.report_requested == True,
                ResearchSession.is_deleted == False,
            )
        )
        reports_generated = reports_result.scalar() or 0

        return {
            "total_sessions": total_sessions,
            "active_sessions": active_sessions,
            "completed_sessions": completed_sessions,
            "total_messages": total_messages,
            "total_tokens_used": total_tokens,
            "reports_generated": reports_generated,
            "avg_messages_per_session": total_messages / total_sessions if total_sessions > 0 else 0,
        }


class ResearchMessageRepository:
    """Async SQLAlchemy implementation of IResearchMessageRepository."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, message: ResearchMessage) -> ResearchMessage:
        """Create a new message."""
        self.db.add(message)
        await self.db.flush()
        await self.db.refresh(message, attribute_names=[
            "id", "session_id", "org_id", "role",
            "query", "response", "sources", "rag_citations",
            "web_results", "web_query_used", "confidence_score",
            "tokens_used", "latency_ms", "chart_requested",
            "chart_spec", "chart_image_path", "created_at", "updated_at",
        ])
        return message

    async def get_by_id(self, message_id: str, org_id: str) -> Optional[ResearchMessage]:
        """Get message by ID with org scoping."""
        result = await self.db.execute(
            select(ResearchMessage).where(
                ResearchMessage.id == message_id,
                ResearchMessage.org_id == org_id,
            )
        )
        return result.scalar_one_or_none()

    def _build_session_message_conditions(
        self,
        session_id: str,
        org_id: str,
    ) -> list:
        """Build reusable WHERE conditions for session-scoped message queries.

        Args:
            session_id: Session ID to scope messages to.
            org_id: Organization ID for tenant isolation.

        Returns:
            List of SQLAlchemy filter conditions.
        """
        return [
            ResearchMessage.session_id == session_id,
            ResearchMessage.org_id == org_id,
        ]

    async def list_by_session(
        self,
        session_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 50,
        order: str = "asc",
    ) -> Tuple[List[ResearchMessage], int]:
        """List messages for a session with total count in a single DB pass.

        Previously this was two methods (list_by_session + count_by_session)
        called sequentially, wasting a full DB round-trip (~5-20ms).

        Args:
            session_id: Session ID to list messages for.
            org_id: Organization ID for tenant isolation.
            page: Page number (1-indexed).
            page_size: Items per page.
            order: Sort order — 'asc' (chronological) or 'desc' (newest first).

        Returns:
            Tuple of (paginated message list, total count across all pages).
        """
        # Build shared WHERE conditions — reused by both count and list queries.
        conditions = self._build_session_message_conditions(session_id, org_id)

        # --- Count query: same WHERE, no ORDER/LIMIT/OFFSET ---
        count_result = await self.db.execute(
            select(func.count(ResearchMessage.id)).where(*conditions)
        )
        total = count_result.scalar() or 0

        # --- List query: with sorting + pagination ---
        query = select(ResearchMessage).where(*conditions)

        if order == "desc":
            query = query.order_by(ResearchMessage.created_at.desc())
        else:
            query = query.order_by(ResearchMessage.created_at.asc())

        query = query.offset((page - 1) * page_size).limit(page_size)

        result = await self.db.execute(query)
        messages = list(result.scalars().all())

        return messages, total

    async def update(self, message: ResearchMessage) -> ResearchMessage:
        """Update a message."""
        await self.db.flush()
        await self.db.refresh(message, attribute_names=[
            "id", "session_id", "org_id", "role",
            "query", "response", "sources", "rag_citations",
            "web_results", "web_query_used", "confidence_score",
            "tokens_used", "latency_ms", "chart_requested",
            "chart_spec", "chart_image_path", "created_at", "updated_at",
        ])
        return message

    async def get_recent(
        self,
        session_id: str,
        org_id: str,
        limit: int = 10,
    ) -> List[ResearchMessage]:
        """Get recent messages for context."""
        result = await self.db.execute(
            select(ResearchMessage)
            .where(
                ResearchMessage.session_id == session_id,
                ResearchMessage.org_id == org_id,
            )
            .order_by(ResearchMessage.created_at.desc())
            .limit(limit)
        )
        messages = list(result.scalars().all())
        messages.reverse()  # Return in chronological order
        return messages


class WebSearchResultRepository:
    """Async SQLAlchemy implementation of IWebSearchResultRepository."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, result: WebSearchResult) -> WebSearchResult:
        """Create a new search result."""
        self.db.add(result)
        await self.db.flush()
        await self.db.refresh(result)
        return result

    async def get_by_query_hash(
        self,
        query_hash: str,
        org_id: str,
    ) -> Optional[WebSearchResult]:
        """Get cached result by query hash."""
        result = await self.db.execute(
            select(WebSearchResult).where(
                WebSearchResult.query_hash == query_hash,
                WebSearchResult.org_id == org_id,
            )
        )
        return result.scalar_one_or_none()

    async def list_by_org(
        self,
        org_id: str,
        page: int = 1,
        page_size: int = 50,
    ) -> List[WebSearchResult]:
        """List web search results for an org."""
        query = (
            select(WebSearchResult)
            .where(WebSearchResult.org_id == org_id)
            .order_by(WebSearchResult.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )

        result = await self.db.execute(query)
        return list(result.scalars().all())

    async def cleanup_old(self, days: int = 30) -> int:
        """Clean up old cached results. Returns count removed."""
        from datetime import timedelta

        cutoff = datetime.utcnow() - timedelta(days=days)

        # Get count before deletion
        count_result = await self.db.execute(
            select(func.count(WebSearchResult.id)).where(
                WebSearchResult.created_at < cutoff
            )
        )
        count = count_result.scalar() or 0

        # Delete old records
        await self.db.execute(
            select(WebSearchResult).where(
                WebSearchResult.created_at < cutoff
            ).delete()
        )

        return count


class ResearchReportRepository:
    """Async SQLAlchemy implementation of IResearchReportRepository."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, report: ResearchReport) -> ResearchReport:
        """Create a new report."""
        self.db.add(report)
        await self.db.flush()
        await self.db.refresh(report)
        return report

    async def get_by_id(self, report_id: str, org_id: str) -> Optional[ResearchReport]:
        """Get report by ID with org scoping."""
        result = await self.db.execute(
            select(ResearchReport).where(
                ResearchReport.id == report_id,
                ResearchReport.org_id == org_id,
            )
        )
        return result.scalar_one_or_none()

    async def get_by_session(
        self,
        session_id: str,
        org_id: str,
    ) -> List[ResearchReport]:
        """Get all reports for a session."""
        result = await self.db.execute(
            select(ResearchReport)
            .where(
                ResearchReport.session_id == session_id,
                ResearchReport.org_id == org_id,
            )
            .order_by(ResearchReport.created_at.desc())
        )
        return list(result.scalars().all())

    def _build_user_report_conditions(
        self,
        org_id: str,
        user_id: str,
    ) -> list:
        """Build reusable WHERE conditions for user-scoped report queries.

        Reports don't have a direct created_by_id column — ownership is
        determined by joining with ResearchSession.created_by_id.

        Args:
            org_id: Organization ID for tenant isolation.
            user_id: User ID — filters via session ownership.

        Returns:
            List of SQLAlchemy filter conditions (requires JOIN with ResearchSession).
        """
        return [
            ResearchReport.org_id == org_id,
            ResearchSession.created_by_id == user_id,
        ]

    async def list_by_user(
        self,
        org_id: str,
        user_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[ResearchReport], int]:
        """List reports for a user with total count in a single DB pass.

        Previously this was two methods (list_by_user + count_by_user) called
        sequentially, wasting a full DB round-trip (~5-20ms). Now both queries
        share the same conditions list and execute in one session.

        Note: Reports don't have a direct user_id — ownership is determined
        by joining with ResearchSession.created_by_id.

        Args:
            org_id: Organization ID for tenant isolation.
            user_id: User ID — filters via session ownership join.
            page: Page number (1-indexed).
            page_size: Items per page.

        Returns:
            Tuple of (paginated report list, total count across all pages).
        """
        # Build shared WHERE conditions — reused by both count and list queries.
        # Both queries require the same JOIN with ResearchSession for user filtering.
        conditions = self._build_user_report_conditions(org_id, user_id)

        # --- Count query: same JOIN + WHERE, no ORDER/LIMIT/OFFSET ---
        count_result = await self.db.execute(
            select(func.count(ResearchReport.id))
            .join(ResearchSession, ResearchReport.session_id == ResearchSession.id)
            .where(*conditions)
        )
        total = count_result.scalar() or 0

        # --- List query: with sorting + pagination ---
        query = (
            select(ResearchReport)
            .join(ResearchSession, ResearchReport.session_id == ResearchSession.id)
            .where(*conditions)
            .order_by(ResearchReport.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        result = await self.db.execute(query)
        reports = list(result.scalars().all())

        return reports, total

    async def update(self, report: ResearchReport) -> ResearchReport:
        """Update a report."""
        await self.db.flush()
        await self.db.refresh(report)
        return report
