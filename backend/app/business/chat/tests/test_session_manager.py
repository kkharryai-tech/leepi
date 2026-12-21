"""
Tests for session submodule.
"""

import pytest
from datetime import datetime
from uuid import uuid4
from unittest.mock import AsyncMock


class TestSessionManager:
    """Tests for SessionManager."""

    @pytest.mark.asyncio
    async def test_get_or_create_existing(self, mock_session_repo, sample_session, org_id, user_id):
        """Test getting existing session."""
        from app.business.chat.session.manager import SessionManager
        
        mock_session_repo.get_by_id.return_value = sample_session
        
        manager = SessionManager(session_repo=mock_session_repo)
        result = await manager.get_or_create_session(org_id, user_id, sample_session.id)
        
        assert result.id == sample_session.id

    @pytest.mark.asyncio
    async def test_get_or_create_new(self, mock_session_repo, org_id, user_id):
        """Test creating new session."""
        from app.business.chat.session.manager import SessionManager
        from app.business.chat.models import ChatSession, SessionStatus
        
        mock_session_repo.get_by_id.return_value = None
        mock_session_repo.create.return_value = ChatSession(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            status=SessionStatus.ACTIVE,
            document_ids=[],
            collection_ids=[],
            message_count=0,
            total_tokens_used=0,
            is_pinned=False,
            settings_json={},
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        
        manager = SessionManager(session_repo=mock_session_repo)
        result = await manager.get_or_create_session(org_id, user_id)
        
        mock_session_repo.create.assert_called_once()

    def test_needs_summarization(self, mock_session_repo, sample_session):
        """Test context overflow detection."""
        from app.business.chat.session.manager import SessionManager
        
        manager = SessionManager(session_repo=mock_session_repo, max_context_tokens=4000)
        
        sample_session.total_tokens_used = 3500
        assert manager.needs_summarization(sample_session) is True
        
        sample_session.total_tokens_used = 1000
        assert manager.needs_summarization(sample_session) is False


class TestContextWindow:
    """Tests for ContextWindow."""

    def test_add_message(self):
        """Test adding message to context."""
        from app.business.chat.session.manager import ContextWindow
        
        window = ContextWindow(max_tokens=100)
        window.add_message("user", "Hello", 5)
        
        context = window.get_context()
        assert len(context) == 1
        assert context[0]["content"] == "Hello"

    def test_context_overflow(self):
        """Test context window overflow trimming."""
        from app.business.chat.session.manager import ContextWindow
        
        window = ContextWindow(max_tokens=50)
        window.add_message("user", "Message 1", 20)
        window.add_message("assistant", "Reply 1", 20)
        window.add_message("user", "Message 2", 20)  # Should cause trim
        
        context = window.get_context()
        assert len(context) == 2  # First message removed

    def test_clear(self):
        """Test clearing context."""
        from app.business.chat.session.manager import ContextWindow
        
        window = ContextWindow()
        window.add_message("user", "Test", 10)
        window.clear()
        
        assert window.total_tokens == 0
        assert len(window.get_context()) == 0
