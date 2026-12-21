"""
Tests for history submodule.
"""

import pytest
from datetime import datetime
from uuid import uuid4
from unittest.mock import AsyncMock


class TestHistoryManager:
    """Tests for HistoryManager."""

    @pytest.mark.asyncio
    async def test_get_recent_context(
        self, mock_session_repo, mock_message_repo,
        sample_user_message, sample_assistant_message,
        session_id, org_id,
    ):
        """Test getting recent context."""
        from app.business.chat.history.manager import HistoryManager
        
        mock_message_repo.get_recent.return_value = [
            sample_assistant_message,
            sample_user_message,
        ]
        
        manager = HistoryManager(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
        )
        
        context = await manager.get_recent_context(session_id, org_id)
        
        assert len(context) == 2
        assert context[0]["role"] == sample_user_message.role


class TestExportManager:
    """Tests for ExportManager."""

    @pytest.mark.asyncio
    async def test_export_json(
        self, mock_session_repo, mock_message_repo,
        sample_session, sample_user_message, org_id,
    ):
        """Test JSON export."""
        from app.business.chat.history.manager import ExportManager
        import json
        
        mock_session_repo.get_by_id.return_value = sample_session
        mock_message_repo.list_by_session.return_value = [sample_user_message]
        
        manager = ExportManager(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
        )
        
        result = await manager.export_json(sample_session.id, org_id)
        
        data = json.loads(result)
        assert "session" in data
        assert "messages" in data
        assert len(data["messages"]) == 1

    @pytest.mark.asyncio
    async def test_export_json_with_metadata(
        self, mock_session_repo, mock_message_repo,
        sample_session, org_id,
    ):
        """Test JSON export with metadata."""
        from app.business.chat.history.manager import ExportManager
        import json
        
        mock_session_repo.get_by_id.return_value = sample_session
        mock_message_repo.list_by_session.return_value = []
        
        manager = ExportManager(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
        )
        
        result = await manager.export_json(sample_session.id, org_id, include_metadata=True)
        
        data = json.loads(result)
        assert "metadata" in data

    @pytest.mark.asyncio
    async def test_export_markdown(
        self, mock_session_repo, mock_message_repo,
        sample_session, sample_user_message, sample_assistant_message, org_id,
    ):
        """Test Markdown export."""
        from app.business.chat.history.manager import ExportManager
        
        mock_session_repo.get_by_id.return_value = sample_session
        mock_message_repo.list_by_session.return_value = [
            sample_user_message,
            sample_assistant_message,
        ]
        
        manager = ExportManager(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
        )
        
        result = await manager.export_markdown(sample_session.id, org_id)
        
        assert f"# {sample_session.title}" in result
        assert "**You:**" in result
        assert "**Assistant:**" in result

    @pytest.mark.asyncio
    async def test_export_not_found(self, mock_session_repo, mock_message_repo, org_id):
        """Test export with non-existent session."""
        from app.business.chat.history.manager import ExportManager
        
        mock_session_repo.get_by_id.return_value = None
        
        manager = ExportManager(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
        )
        
        with pytest.raises(ValueError):
            await manager.export_json("nonexistent", org_id)
