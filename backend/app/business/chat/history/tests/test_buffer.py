"""
Unit tests for SessionHistoryBuffer.

Tests in-memory sliding window buffer for chat conversation history.
"""

import time
import pytest
from unittest.mock import AsyncMock, MagicMock

from app.business.chat.history.buffer import SessionHistoryBuffer


@pytest.fixture
def buffer():
    """SessionHistoryBuffer with small limits for testing."""
    return SessionHistoryBuffer(max_messages=4, max_sessions=3, session_ttl=60)


@pytest.fixture
def mock_message_repo():
    """Mock ChatMessageRepository with get_recent method."""
    repo = AsyncMock()
    return repo


class TestSessionHistoryBuffer:
    """Test in-memory sliding window buffer."""

    @pytest.mark.asyncio
    async def test_get_history_empty_session_returns_empty_list(
        self, buffer, mock_message_repo
    ):
        """Empty session with no DB messages returns []."""
        mock_message_repo.get_recent = AsyncMock(return_value=[])

        history = await buffer.get_history("sess-1", "org-1", mock_message_repo)

        assert history == []
        # Cold start should call DB once
        mock_message_repo.get_recent.assert_awaited_once_with("sess-1", "org-1", limit=4)

    @pytest.mark.asyncio
    async def test_get_history_cold_start_warms_from_db(
        self, buffer, mock_message_repo
    ):
        """First access warms buffer from DB."""
        msg1 = MagicMock()
        msg1.role = "user"
        msg1.content = "Hello"
        msg2 = MagicMock()
        msg2.role = "assistant"
        msg2.content = "Hi there"
        mock_message_repo.get_recent = AsyncMock(return_value=[msg1, msg2])

        history = await buffer.get_history("sess-1", "org-1", mock_message_repo)

        assert len(history) == 2
        assert history[0] == {"role": "user", "content": "Hello"}
        assert history[1] == {"role": "assistant", "content": "Hi there"}

    @pytest.mark.asyncio
    async def test_get_history_warm_returns_buffer_no_db_call(
        self, buffer, mock_message_repo
    ):
        """Second access uses buffer, no DB call."""
        mock_message_repo.get_recent = AsyncMock(return_value=[])

        # First call warms
        await buffer.get_history("sess-1", "org-1", mock_message_repo)
        mock_message_repo.get_recent.reset_mock()

        # Second call uses buffer
        history = await buffer.get_history("sess-1", "org-1", mock_message_repo)

        assert history == []
        mock_message_repo.get_recent.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_append_adds_message_to_buffer(self, buffer, mock_message_repo):
        """Append adds message and subsequent get_history returns it."""
        mock_message_repo.get_recent = AsyncMock(return_value=[])

        # Warm the buffer
        await buffer.get_history("sess-1", "org-1", mock_message_repo)

        # Append messages
        buffer.append("sess-1", "user", "What is AI?")
        buffer.append("sess-1", "assistant", "AI is artificial intelligence.")

        history = await buffer.get_history("sess-1", "org-1", mock_message_repo)

        assert len(history) == 2
        assert history[0]["content"] == "What is AI?"
        assert history[1]["content"] == "AI is artificial intelligence."

    @pytest.mark.asyncio
    async def test_append_respects_max_messages(self, buffer, mock_message_repo):
        """Buffer evicts oldest messages when max_messages exceeded."""
        mock_message_repo.get_recent = AsyncMock(return_value=[])

        await buffer.get_history("sess-1", "org-1", mock_message_repo)

        # Append 5 messages to a buffer with max_messages=4
        buffer.append("sess-1", "user", "msg1")
        buffer.append("sess-1", "assistant", "resp1")
        buffer.append("sess-1", "user", "msg2")
        buffer.append("sess-1", "assistant", "resp2")
        buffer.append("sess-1", "user", "msg3")

        history = await buffer.get_history("sess-1", "org-1", mock_message_repo)

        assert len(history) == 4
        # First message should be evicted
        assert history[0]["content"] == "resp1"
        assert history[3]["content"] == "msg3"

    @pytest.mark.asyncio
    async def test_evict_stale_sessions_removes_idle(self, buffer, mock_message_repo):
        """Stale sessions are evicted when max_sessions exceeded."""
        mock_message_repo.get_recent = AsyncMock(return_value=[])

        # Warm 3 sessions (max_sessions=3)
        await buffer.get_history("sess-1", "org-1", mock_message_repo)
        await buffer.get_history("sess-2", "org-1", mock_message_repo)
        await buffer.get_history("sess-3", "org-1", mock_message_repo)

        # Artificially age sess-1
        buffer._last_accessed["sess-1"] = time.time() - 120  # 2 min ago (TTL=60s)

        # Adding sess-4 triggers eviction
        await buffer.get_history("sess-4", "org-1", mock_message_repo)

        assert "sess-1" not in buffer._buffers
        assert "sess-4" in buffer._buffers

    @pytest.mark.asyncio
    async def test_clear_removes_specific_session(self, buffer, mock_message_repo):
        """Clear removes a specific session's buffer."""
        mock_message_repo.get_recent = AsyncMock(return_value=[])

        await buffer.get_history("sess-1", "org-1", mock_message_repo)
        buffer.append("sess-1", "user", "test")

        buffer.clear("sess-1")

        assert "sess-1" not in buffer._buffers

    @pytest.mark.asyncio
    async def test_get_history_db_failure_returns_empty(
        self, buffer, mock_message_repo
    ):
        """DB failure during cold start degrades gracefully to empty list."""
        mock_message_repo.get_recent = AsyncMock(side_effect=Exception("DB error"))

        history = await buffer.get_history("sess-1", "org-1", mock_message_repo)

        assert history == []
