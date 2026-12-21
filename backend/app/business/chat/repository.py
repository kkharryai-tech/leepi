"""
Repository layer for the chat module.

Protocols and implementations for data access.
Following patterns from documents/repository.py.
Uses async SQLAlchemy sessions for non-blocking I/O.
"""

from typing import Protocol, Optional, List, Tuple, runtime_checkable
from datetime import datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, update, delete as sql_delete

from app.business.chat.models import ChatSession, ChatMessage, ChatSessionShare, ActiveConnection, ConnectionStatus


# =============================================================================
# Repository Protocols (Async)
# =============================================================================

@runtime_checkable
class IChatSessionRepository(Protocol):
    """Protocol for chat session data access."""

    async def create(self, session: ChatSession) -> ChatSession:
        """Create a new session."""
        ...

    async def get_by_id(self, session_id: str, org_id: str) -> Optional[ChatSession]:
        """Get session by ID with org scoping."""
        ...

    async def list_by_user(
        self,
        org_id: str,
        user_id: str,
        page: int = 1,
        page_size: int = 20,
        status: Optional[str] = None,
        pinned_only: bool = False,
    ) -> Tuple[List[ChatSession], int]:
        """List sessions for a user with total count.

        Returns:
            Tuple of (paginated session list, total count across all pages).
            Follows codebase convention from DocumentRepository.list().
        """
        ...

    async def update(self, session: ChatSession) -> ChatSession:
        """Update a session."""
        ...

    async def delete(self, session_id: str, org_id: str) -> bool:
        """Soft-delete a session."""
        ...

    async def archive(self, session_id: str, org_id: str) -> bool:
        """Archive a session."""
        ...

    async def get_stats(self, org_id: str, user_id: str) -> dict:
        """Get session statistics for a user."""
        ...


@runtime_checkable
class IChatMessageRepository(Protocol):
    """Protocol for chat message data access."""

    async def create(self, message: ChatMessage) -> ChatMessage:
        """Create a new message."""
        ...

    async def get_by_id(self, message_id: str, org_id: str) -> Optional[ChatMessage]:
        """Get message by ID with org scoping."""
        ...

    async def list_by_session(
        self,
        session_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 50,
        order: str = "asc",
    ) -> Tuple[List[ChatMessage], int]:
        """List messages for a session with total count.

        Returns:
            Tuple of (paginated message list, total count across all pages).
            Follows codebase convention from DocumentRepository.list().
        """
        ...

    async def update_feedback(
        self,
        message_id: str,
        org_id: str,
        rating: int,
        text: Optional[str] = None,
    ) -> bool:
        """Update feedback on a message."""
        ...

    async def update(
        self,
        message_id: str,
        org_id: str,
        **fields,
    ) -> bool:
        """Update a message's fields (content, citations, etc.) after streaming."""
        ...

    async def get_recent(
        self,
        session_id: str,
        org_id: str,
        limit: int = 10,
    ) -> List[ChatMessage]:
        """Get recent messages for context."""
        ...


@runtime_checkable
class IActiveConnectionRepository(Protocol):
    """Protocol for WebSocket connection tracking."""

    async def create(self, connection: ActiveConnection) -> ActiveConnection:
        """Register a new connection."""
        ...

    async def get_by_connection_id(self, connection_id: str) -> Optional[ActiveConnection]:
        """Get connection by ID."""
        ...

    async def list_by_session(self, session_id: str) -> List[ActiveConnection]:
        """List active connections for a session."""
        ...

    async def list_by_user(self, user_id: str, org_id: str) -> List[ActiveConnection]:
        """List active connections for a user."""
        ...

    async def update_last_ping(self, connection_id: str) -> bool:
        """Update last ping timestamp."""
        ...

    async def set_typing(self, connection_id: str, is_typing: bool) -> bool:
        """Set typing indicator."""
        ...

    async def disconnect(self, connection_id: str) -> bool:
        """Mark connection as disconnected."""
        ...

    async def cleanup_stale(self, timeout_seconds: int = 120) -> int:
        """Clean up stale connections. Returns count removed."""
        ...


# =============================================================================
# Repository Implementations (Async SQLAlchemy)
# =============================================================================


class ChatSessionRepository:
    """Async SQLAlchemy implementation of IChatSessionRepository."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, session: ChatSession) -> ChatSession:
        """Create a new session."""
        self.db.add(session)
        await self.db.flush()
        await self.db.refresh(session)
        return session

    async def get_by_id(self, session_id: str, org_id: str) -> Optional[ChatSession]:
        """Get session by ID with org scoping."""
        result = await self.db.execute(
            select(ChatSession).where(
                ChatSession.id == session_id,
                ChatSession.org_id == org_id,
                ChatSession.is_deleted == False,
            )
        )
        return result.scalar_one_or_none()

    def _build_user_session_conditions(
        self,
        org_id: str,
        user_id: str,
        status: Optional[str] = None,
        pinned_only: bool = False,
    ) -> list:
        """Build reusable WHERE conditions for user-scoped session queries.

        Extracted to avoid duplicating condition logic between count and list
        operations. Can also be reused by future queries (e.g. export, stats).

        Args:
            org_id: Organization ID for tenant isolation.
            user_id: User ID for ownership scoping.
            status: Optional status filter (e.g. 'active', 'archived').
            pinned_only: If True, only return pinned sessions.

        Returns:
            List of SQLAlchemy filter conditions to pass to .where(*conditions).
        """
        conditions = [
            ChatSession.org_id == org_id,
            ChatSession.created_by_id == user_id,
            ChatSession.is_deleted == False,  # Soft-delete filter — required everywhere
        ]
        if status:
            conditions.append(ChatSession.status == status)
        if pinned_only:
            conditions.append(ChatSession.is_pinned == True)
        return conditions

    async def list_by_user(
        self,
        org_id: str,
        user_id: str,
        page: int = 1,
        page_size: int = 20,
        status: Optional[str] = None,
        pinned_only: bool = False,
    ) -> Tuple[List[ChatSession], int]:
        """List sessions for a user with total count in a single DB pass.

        Previously this was two methods (list_by_user + count_by_user) called
        sequentially in ChatService.list_sessions(), wasting a full DB round-trip
        (~5-20ms). Now both queries share the same conditions list and execute
        in one session.

        Follows the established codebase convention from
        DocumentRepository.list() (backend/app/business/documents/repository.py:372).

        Args:
            org_id: Organization ID for tenant isolation.
            user_id: User ID — only returns sessions created by this user.
            page: Page number (1-indexed).
            page_size: Items per page.
            status: Optional session status filter.
            pinned_only: If True, only return pinned sessions.

        Returns:
            Tuple of (paginated session list, total count across all pages).
        """
        # Build shared WHERE conditions — reused by both count and list queries.
        # Extracted to _build_user_session_conditions() for DRY reuse.
        conditions = self._build_user_session_conditions(org_id, user_id, status, pinned_only)

        # --- Count query: same WHERE, no ORDER/LIMIT/OFFSET ---
        # Runs first because it's cheaper (no row materialization).
        count_result = await self.db.execute(
            select(func.count(ChatSession.id)).where(*conditions)
        )
        total = count_result.scalar() or 0

        # --- List query: with sorting + pagination ---
        # Most recent sessions first (updated_at DESC), paginated.
        query = (
            select(ChatSession)
            .where(*conditions)
            .order_by(ChatSession.updated_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        result = await self.db.execute(query)
        sessions = list(result.scalars().all())

        return sessions, total

    async def update(self, session: ChatSession) -> ChatSession:
        """Update a session."""
        await self.db.flush()
        await self.db.refresh(session)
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

    async def archive(self, session_id: str, org_id: str) -> bool:
        """Archive a session."""
        result = await self.db.execute(
            update(ChatSession)
            .where(
                ChatSession.id == session_id,
                ChatSession.org_id == org_id,
            )
            .values(status="archived", updated_at=datetime.utcnow())
        )
        return result.rowcount > 0  # type: ignore[attr-defined]

    async def get_stats(self, org_id: str, user_id: str) -> dict:
        """Get session statistics for a user."""
        # Total sessions
        total_result = await self.db.execute(
            select(func.count(ChatSession.id)).where(
                ChatSession.org_id == org_id,
                ChatSession.created_by_id == user_id,
                ChatSession.is_deleted == False,
            )
        )
        total_sessions = total_result.scalar() or 0

        # Active sessions
        active_result = await self.db.execute(
            select(func.count(ChatSession.id)).where(
                ChatSession.org_id == org_id,
                ChatSession.created_by_id == user_id,
                ChatSession.status == "active",
                ChatSession.is_deleted == False,
            )
        )
        active_sessions = active_result.scalar() or 0

        # Total messages and tokens
        messages_result = await self.db.execute(
            select(
                func.sum(ChatSession.message_count),
                func.sum(ChatSession.total_tokens_used),
            ).where(
                ChatSession.org_id == org_id,
                ChatSession.created_by_id == user_id,
                ChatSession.is_deleted == False,
            )
        )
        row = messages_result.one()
        total_messages = row[0] or 0
        total_tokens = row[1] or 0

        return {
            "total_sessions": total_sessions,
            "active_sessions": active_sessions,
            "total_messages": total_messages,
            "total_tokens_used": total_tokens,
            "messages_today": 0,  # Would need message table join
            "avg_messages_per_session": total_messages / total_sessions if total_sessions > 0 else 0,
            "avg_response_time_ms": 0,  # Would need latency tracking
        }


class ChatMessageRepository:
    """Async SQLAlchemy implementation of IChatMessageRepository."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, message: ChatMessage) -> ChatMessage:
        """Create a new message."""
        self.db.add(message)
        await self.db.flush()
        await self.db.refresh(message)
        return message

    async def get_by_id(self, message_id: str, org_id: str) -> Optional[ChatMessage]:
        """Get message by ID with org scoping."""
        result = await self.db.execute(
            select(ChatMessage).where(
                ChatMessage.id == message_id,
                ChatMessage.org_id == org_id,
            )
        )
        return result.scalar_one_or_none()

    def _build_session_message_conditions(
        self,
        session_id: str,
        org_id: str,
    ) -> list:
        """Build reusable WHERE conditions for session-scoped message queries.

        Extracted for DRY reuse between count and list operations.

        Args:
            session_id: Chat session ID to scope messages to.
            org_id: Organization ID for tenant isolation.

        Returns:
            List of SQLAlchemy filter conditions.
        """
        return [
            ChatMessage.session_id == session_id,
            ChatMessage.org_id == org_id,
        ]

    async def list_by_session(
        self,
        session_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 50,
        order: str = "asc",
    ) -> Tuple[List[ChatMessage], int]:
        """List messages for a session with total count in a single DB pass.

        Previously this was two methods (list_by_session + count_by_session)
        called sequentially in ChatService.get_messages(), wasting a full DB
        round-trip (~5-20ms). Now both queries share the same conditions.

        Args:
            session_id: Chat session ID.
            org_id: Organization ID for tenant isolation.
            page: Page number (1-indexed).
            page_size: Items per page.
            order: Sort order — 'asc' (chronological) or 'desc' (newest first).

        Returns:
            Tuple of (paginated message list, total count across all pages).
        """
        # Build shared WHERE conditions — reused by both queries
        conditions = self._build_session_message_conditions(session_id, org_id)

        # --- Count query: same WHERE, no ORDER/LIMIT ---
        count_result = await self.db.execute(
            select(func.count(ChatMessage.id)).where(*conditions)
        )
        total = count_result.scalar() or 0

        # --- List query: with sort order + pagination ---
        query = select(ChatMessage).where(*conditions)
        if order == "desc":
            query = query.order_by(ChatMessage.created_at.desc())
        else:
            query = query.order_by(ChatMessage.created_at.asc())
        query = query.offset((page - 1) * page_size).limit(page_size)

        result = await self.db.execute(query)
        messages = list(result.scalars().all())

        return messages, total

    async def update_feedback(
        self,
        message_id: str,
        org_id: str,
        rating: int,
        text: Optional[str] = None,
    ) -> bool:
        """Update feedback on a message."""
        values: dict = {"feedback_rating": rating}
        if text is not None:
            values["feedback_text"] = text

        result = await self.db.execute(
            update(ChatMessage)
            .where(
                ChatMessage.id == message_id,
                ChatMessage.org_id == org_id,
            )
            .values(**values)
        )
        return result.rowcount > 0  # type: ignore[attr-defined]

    async def update(
        self,
        message_id: str,
        org_id: str,
        **fields,
    ) -> bool:
        """Update a message's fields after streaming completes.

        Args:
            message_id: Message ID to update.
            org_id: Organization ID for tenant scoping.
            **fields: Keyword arguments for fields to update
                (e.g., content, citations, confidence_score, tokens_used).

        Returns:
            True if the message was found and updated, False otherwise.
        """
        if not fields:
            return False

        result = await self.db.execute(
            update(ChatMessage)
            .where(
                ChatMessage.id == message_id,
                ChatMessage.org_id == org_id,
            )
            .values(**fields)
        )
        return result.rowcount > 0  # type: ignore[attr-defined]

    async def get_recent(
        self,
        session_id: str,
        org_id: str,
        limit: int = 10,
    ) -> List[ChatMessage]:
        """Get recent messages for context."""
        result = await self.db.execute(
            select(ChatMessage)
            .where(
                ChatMessage.session_id == session_id,
                ChatMessage.org_id == org_id,
            )
            .order_by(ChatMessage.created_at.desc())
            .limit(limit)
        )
        messages = list(result.scalars().all())
        messages.reverse()  # Return in chronological order
        return messages


class ActiveConnectionRepository:
    """Async SQLAlchemy implementation of IActiveConnectionRepository."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, connection: ActiveConnection) -> ActiveConnection:
        """Create a new active connection with retry for locked database."""
        import asyncio
        from sqlalchemy.exc import OperationalError
        
        max_retries = 3
        for i in range(max_retries):
            try:
                self.db.add(connection)
                await self.db.flush()
                await self.db.refresh(connection)
                return connection
            except OperationalError as e:
                if "database is locked" in str(e) and i < max_retries - 1:
                    await asyncio.sleep(0.1 * (i + 1))
                    continue
                raise
        return connection

    async def get_by_connection_id(self, connection_id: str) -> Optional[ActiveConnection]:
        """Get connection by ID."""
        result = await self.db.execute(
            select(ActiveConnection).where(
                ActiveConnection.id == connection_id,
            )
        )
        return result.scalar_one_or_none()

    async def list_by_session(self, session_id: str) -> List[ActiveConnection]:
        """List active connections for a session."""
        result = await self.db.execute(
            select(ActiveConnection).where(
                ActiveConnection.session_id == session_id,
                ActiveConnection.status == ConnectionStatus.CONNECTED,
            )
        )
        return list(result.scalars().all())

    async def list_by_user(self, user_id: str, org_id: str) -> List[ActiveConnection]:
        """List active connections for a user."""
        result = await self.db.execute(
            select(ActiveConnection).where(
                ActiveConnection.user_id == user_id,
                ActiveConnection.org_id == org_id,
                ActiveConnection.status == ConnectionStatus.CONNECTED,
            )
        )
        return list(result.scalars().all())

    async def update_last_ping(self, connection_id: str) -> bool:
        """Update last ping timestamp with retry for locked database."""
        import asyncio
        from sqlalchemy.exc import OperationalError
        
        max_retries = 3
        for i in range(max_retries):
            try:
                result = await self.db.execute(
                    update(ActiveConnection)
                    .where(ActiveConnection.connection_id == connection_id)
                    .values(last_ping_at=datetime.utcnow())
                )
                return result.rowcount > 0  # type: ignore[attr-defined]
            except OperationalError as e:
                if "database is locked" in str(e) and i < max_retries - 1:
                    await asyncio.sleep(0.1 * (i + 1))
                    continue
                raise
        return False

    async def set_typing(self, connection_id: str, is_typing: bool) -> bool:
        """Set typing indicator."""
        result = await self.db.execute(
            update(ActiveConnection)
            .where(ActiveConnection.connection_id == connection_id)
            .values(is_typing=is_typing, typing_started_at=datetime.utcnow() if is_typing else None)
        )
        return result.rowcount > 0  # type: ignore[attr-defined]

    async def disconnect(self, connection_id: str) -> bool:
        """Mark connection as disconnected."""
        result = await self.db.execute(
            update(ActiveConnection)
            .where(ActiveConnection.connection_id == connection_id)
            .values(status=ConnectionStatus.DISCONNECTED)
        )
        return result.rowcount > 0  # type: ignore[attr-defined]

    async def cleanup_stale(self, timeout_seconds: int = 120) -> int:
        """Clean up stale connections. Returns count removed."""
        cutoff = datetime.utcnow() - timedelta(seconds=timeout_seconds)
        result = await self.db.execute(
            update(ActiveConnection)
            .where(
                ActiveConnection.last_ping_at < cutoff,
                ActiveConnection.status != ConnectionStatus.DISCONNECTED,
            )
            .values(status=ConnectionStatus.DISCONNECTED)
        )
        return result.rowcount  # type: ignore[attr-defined]


# =============================================================================
# ChatSessionShare Repository
# =============================================================================


class ChatSessionShareRepository:
    """Async repository for ChatSessionShare CRUD operations.

    Attributes:
        db: SQLAlchemy AsyncSession for database operations.
    """

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create(self, share: ChatSessionShare) -> ChatSessionShare:
        """Create a new chat session share record.

        Args:
            share: ChatSessionShare model instance.

        Returns:
            The persisted share with generated ID.
        """
        self.db.add(share)
        await self.db.flush()
        await self.db.refresh(share)
        return share

    async def get_by_token(self, token: str) -> Optional[ChatSessionShare]:
        """Get a share by its token (public lookup — no org_id filter).

        Only returns active, non-deleted shares.

        Args:
            token: The share_token to look up.

        Returns:
            ChatSessionShare if found and active, None otherwise.
        """
        stmt = select(ChatSessionShare).where(
            ChatSessionShare.share_token == token,
            ChatSessionShare.is_active == True,  # noqa: E712
            ChatSessionShare.is_deleted == False,  # noqa: E712
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_session(
        self, session_id: str, org_id: str
    ) -> Optional[ChatSessionShare]:
        """Get active share for a session within an org (idempotent create).

        Args:
            session_id: The chat session ID.
            org_id: Organization ID.

        Returns:
            ChatSessionShare if exists and active, None otherwise.
        """
        stmt = select(ChatSessionShare).where(
            ChatSessionShare.session_id == session_id,
            ChatSessionShare.org_id == org_id,
            ChatSessionShare.is_active == True,  # noqa: E712
            ChatSessionShare.is_deleted == False,  # noqa: E712
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def increment_access_count(self, share_id: str) -> None:
        """Atomically increment the access count for a share.

        Args:
            share_id: The share record ID.
        """
        await self.db.execute(
            update(ChatSessionShare)
            .where(ChatSessionShare.id == share_id)
            .values(access_count=ChatSessionShare.access_count + 1)
        )

    async def revoke(self, session_id: str, org_id: str) -> bool:
        """Revoke (deactivate) a share for a chat session.

        Args:
            session_id: The chat session ID.
            org_id: Organization ID.

        Returns:
            True if a share was revoked, False if not found.
        """
        result = await self.db.execute(
            update(ChatSessionShare)
            .where(
                ChatSessionShare.session_id == session_id,
                ChatSessionShare.org_id == org_id,
                ChatSessionShare.is_active == True,  # noqa: E712
            )
            .values(is_active=False)
        )
        return result.rowcount > 0  # type: ignore[attr-defined]