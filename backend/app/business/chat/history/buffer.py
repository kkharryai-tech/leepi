"""
In-memory sliding window buffer for chat conversation history.

Provides fast, zero-DB-call access to recent messages for multi-turn
conversation support. Warms from DB on cold start (first access per session),
then serves from memory for all subsequent requests.
"""

import time
from collections import deque
from typing import Dict, List, Optional, Any

from app.platform.logging import get_logger

logger = get_logger(__name__)


class SessionHistoryBuffer:
    """Process-level sliding window buffer for recent chat messages.

    Holds the last N messages per session in memory. On first access
    (cold start), warms from DB via message_repo.get_recent(). All
    subsequent accesses serve from the in-memory deque with 0 DB calls.

    Attributes:
        _max_messages: Max messages per session buffer.
        _max_sessions: Max concurrent sessions in memory.
        _session_ttl: Seconds before an idle session is eligible for eviction.
    """

    def __init__(
        self,
        max_messages: int = 10,
        max_sessions: int = 500,
        session_ttl: int = 1800,
    ) -> None:
        """Initialize the session history buffer.

        Args:
            max_messages: Max messages per session (configurable via settings).
            max_sessions: Max concurrent sessions in memory.
            session_ttl: TTL in seconds for idle session eviction.
        """
        self._max_messages = max_messages
        self._max_sessions = max_sessions
        self._session_ttl = session_ttl
        self._buffers: Dict[str, deque] = {}
        self._last_accessed: Dict[str, float] = {}

    async def get_history(
        self,
        session_id: str,
        org_id: str,
        message_repo: Any,
    ) -> List[Dict[str, str]]:
        """Get conversation history for a session.

        Returns buffer contents. On cold start (first access), warms
        from DB via message_repo.get_recent().

        Args:
            session_id: Chat session ID.
            org_id: Organization ID for multi-tenant isolation.
            message_repo: ChatMessageRepository for cold-start warming.

        Returns:
            List of {"role": str, "content": str} dicts in chronological order.
        """
        if session_id in self._buffers:
            logger.debug(f"session_buffer_hit session_id={session_id} size={len(self._buffers[session_id])}")
            self._last_accessed[session_id] = time.time()
            return [dict(item) for item in self._buffers[session_id]]

        # Cold start — warm from DB
        try:
            messages = await message_repo.get_recent(session_id, org_id, limit=self._max_messages)
            buf = deque(maxlen=self._max_messages)
            for msg in messages:
                buf.append({"role": msg.role, "content": msg.content})

            self._buffers[session_id] = buf
            self._last_accessed[session_id] = time.time()

            logger.info(f"session_buffer_warmed session_id={session_id} messages={len(buf)}")

            # Evict stale sessions if over capacity
            if len(self._buffers) > self._max_sessions:
                self._evict_stale_sessions()

            return [dict(item) for item in buf]

        except Exception as e:
            logger.warning(f"session_buffer_warm_failed session_id={session_id} error={e}")
            # Initialize empty buffer so next call doesn't retry DB
            self._buffers[session_id] = deque(maxlen=self._max_messages)
            self._last_accessed[session_id] = time.time()
            return []

    def append(self, session_id: str, role: str, content: str) -> None:
        """Append a message to the session buffer.

        Args:
            session_id: Chat session ID.
            role: Message role ("user" or "assistant").
            content: Message content.
        """
        if session_id not in self._buffers:
            self._buffers[session_id] = deque(maxlen=self._max_messages)

        self._buffers[session_id].append({"role": role, "content": content})
        self._last_accessed[session_id] = time.time()

    def clear(self, session_id: str) -> None:
        """Clear a specific session's buffer.

        Sets an empty buffer instead of removing the key — prevents
        cold-start path from re-loading stale messages from DB on
        next get_history() call.

        Args:
            session_id: Chat session ID to clear.
        """
        self._buffers[session_id] = deque(maxlen=self._max_messages)
        self._last_accessed[session_id] = time.time()

    def _evict_stale_sessions(self) -> None:
        """Remove sessions idle longer than session_ttl."""
        now = time.time()
        stale = [
            sid for sid, ts in self._last_accessed.items()
            if now - ts > self._session_ttl
        ]
        for sid in stale:
            self._buffers.pop(sid, None)
            self._last_accessed.pop(sid, None)

        if stale:
            logger.debug(f"session_buffer_evicted sessions_removed={len(stale)}")
