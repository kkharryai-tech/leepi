"""
Tests for chat repository layer.

Tests repository protocols and implementations.
TDD: These tests should FAIL until repository.py is implemented.
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4
from unittest.mock import AsyncMock, MagicMock, patch


class TestIChatSessionRepository:
    """Tests for chat session repository protocol."""

    @pytest.mark.asyncio
    async def test_create_session(self, mock_session_repo, sample_session):
        """Test creating a session."""
        mock_session_repo.create.return_value = sample_session
        
        result = await mock_session_repo.create(sample_session)
        
        assert result.id == sample_session.id
        mock_session_repo.create.assert_called_once_with(sample_session)

    @pytest.mark.asyncio
    async def test_get_by_id(self, mock_session_repo, sample_session):
        """Test getting session by ID."""
        mock_session_repo.get_by_id.return_value = sample_session
        
        result = await mock_session_repo.get_by_id(sample_session.id, sample_session.org_id)
        
        assert result.id == sample_session.id
        mock_session_repo.get_by_id.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_by_id_not_found(self, mock_session_repo, org_id):
        """Test getting non-existent session."""
        mock_session_repo.get_by_id.return_value = None
        
        result = await mock_session_repo.get_by_id("non-existent", org_id)
        
        assert result is None

    @pytest.mark.asyncio
    async def test_list_by_user(self, mock_session_repo, sample_session, org_id, user_id):
        """Test listing sessions by user returns (sessions, total) tuple.

        Deduped: Previously list_by_user() and count_by_user() were separate
        methods called sequentially. Now merged into a single method returning
        Tuple[List[ChatSession], int] — follows DocumentRepository.list() convention.
        """
        # Mock returns tuple: (paginated list, total count)
        mock_session_repo.list_by_user.return_value = ([sample_session], 1)

        sessions, total = await mock_session_repo.list_by_user(
            org_id=org_id,
            user_id=user_id,
            page=1,
            page_size=20,
        )

        assert len(sessions) == 1
        assert sessions[0].id == sample_session.id
        assert total == 1

    @pytest.mark.asyncio
    async def test_update(self, mock_session_repo, sample_session):
        """Test updating a session."""
        sample_session.title = "Updated Title"
        mock_session_repo.update.return_value = sample_session
        
        result = await mock_session_repo.update(sample_session)
        
        assert result.title == "Updated Title"

    @pytest.mark.asyncio
    async def test_delete(self, mock_session_repo, sample_session):
        """Test deleting a session."""
        mock_session_repo.delete.return_value = True
        
        result = await mock_session_repo.delete(sample_session.id, sample_session.org_id)
        
        assert result is True

    @pytest.mark.asyncio
    async def test_archive(self, mock_session_repo, sample_session):
        """Test archiving a session."""
        mock_session_repo.archive.return_value = True
        
        result = await mock_session_repo.archive(sample_session.id, sample_session.org_id)
        
        assert result is True


class TestIChatMessageRepository:
    """Tests for chat message repository protocol."""

    @pytest.mark.asyncio
    async def test_create_message(self, mock_message_repo, sample_user_message):
        """Test creating a message."""
        mock_message_repo.create.return_value = sample_user_message
        
        result = await mock_message_repo.create(sample_user_message)
        
        assert result.id == sample_user_message.id

    @pytest.mark.asyncio
    async def test_get_by_id(self, mock_message_repo, sample_user_message, org_id):
        """Test getting message by ID."""
        mock_message_repo.get_by_id.return_value = sample_user_message
        
        result = await mock_message_repo.get_by_id(sample_user_message.id, org_id)
        
        assert result.content == sample_user_message.content

    @pytest.mark.asyncio
    async def test_list_by_session(self, mock_message_repo, sample_user_message, sample_assistant_message, session_id, org_id):
        """Test listing messages by session returns (messages, total) tuple.

        Deduped: Previously list_by_session() and count_by_session() were separate
        methods called sequentially. Now merged into a single method returning
        Tuple[List[ChatMessage], int] — follows DocumentRepository.list() convention.
        """
        # Mock returns tuple: (paginated list, total count)
        mock_message_repo.list_by_session.return_value = ([sample_user_message, sample_assistant_message], 2)

        messages, total = await mock_message_repo.list_by_session(
            session_id=session_id,
            org_id=org_id,
            page=1,
            page_size=50,
        )

        assert len(messages) == 2
        assert total == 2

    @pytest.mark.asyncio
    async def test_update_feedback(self, mock_message_repo, sample_assistant_message, org_id):
        """Test updating message feedback."""
        mock_message_repo.update_feedback.return_value = True
        
        result = await mock_message_repo.update_feedback(
            message_id=sample_assistant_message.id,
            org_id=org_id,
            rating=5,
            text="Great answer!",
        )
        
        assert result is True


class TestIActiveConnectionRepository:
    """Tests for active connection repository protocol."""

    @pytest.mark.asyncio
    async def test_create_connection(self, mock_connection_repo, sample_active_connection):
        """Test creating a connection."""
        mock_connection_repo.create.return_value = sample_active_connection
        
        result = await mock_connection_repo.create(sample_active_connection)
        
        assert result.connection_id == sample_active_connection.connection_id

    @pytest.mark.asyncio
    async def test_get_by_connection_id(self, mock_connection_repo, sample_active_connection):
        """Test getting by connection ID."""
        mock_connection_repo.get_by_connection_id.return_value = sample_active_connection
        
        result = await mock_connection_repo.get_by_connection_id(sample_active_connection.connection_id)
        
        assert result.user_id == sample_active_connection.user_id

    @pytest.mark.asyncio
    async def test_list_by_session(self, mock_connection_repo, sample_active_connection, session_id):
        """Test listing connections by session."""
        mock_connection_repo.list_by_session.return_value = [sample_active_connection]
        
        result = await mock_connection_repo.list_by_session(session_id)
        
        assert len(result) == 1

    @pytest.mark.asyncio
    async def test_update_last_ping(self, mock_connection_repo, connection_id):
        """Test updating last ping."""
        mock_connection_repo.update_last_ping.return_value = True
        
        result = await mock_connection_repo.update_last_ping(connection_id)
        
        assert result is True

    @pytest.mark.asyncio
    async def test_disconnect(self, mock_connection_repo, connection_id):
        """Test disconnecting."""
        mock_connection_repo.disconnect.return_value = True
        
        result = await mock_connection_repo.disconnect(connection_id)
        
        assert result is True

    @pytest.mark.asyncio
    async def test_cleanup_stale(self, mock_connection_repo):
        """Test cleaning up stale connections."""
        mock_connection_repo.cleanup_stale.return_value = 3
        
        result = await mock_connection_repo.cleanup_stale(timeout_seconds=120)
        
        assert result == 3


class TestChatMessageUpdate:
    """Tests for ChatMessageRepository.update() method."""

    @pytest.mark.asyncio
    async def test_update_message_content_and_citations(self, mock_message_repo, sample_assistant_message, org_id):
        """Test updating a message's content and citations after streaming."""
        mock_message_repo.update.return_value = True

        result = await mock_message_repo.update(
            message_id=sample_assistant_message.id,
            org_id=org_id,
            content="Updated streamed content from RAG pipeline.",
            citations=[{"document_id": "doc-1", "text": "Relevant chunk"}],
        )

        assert result is True
        mock_message_repo.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_update_message_partial_fields(self, mock_message_repo, sample_assistant_message, org_id):
        """Test updating only specific fields (e.g., just content)."""
        mock_message_repo.update.return_value = True

        result = await mock_message_repo.update(
            message_id=sample_assistant_message.id,
            org_id=org_id,
            content="Only content updated",
        )

        assert result is True

    @pytest.mark.asyncio
    async def test_update_nonexistent_message_returns_false(self, mock_message_repo, org_id):
        """Test updating a non-existent message returns False."""
        mock_message_repo.update.return_value = False

        result = await mock_message_repo.update(
            message_id="non-existent-id",
            org_id=org_id,
            content="This should fail",
        )

        assert result is False


class TestActiveConnectionStatusField:
    """Tests for ActiveConnectionRepository using correct status field."""

    @pytest.mark.asyncio
    async def test_list_by_session_uses_status_field(self):
        """Test that list_by_session queries status=='connected', not is_connected."""
        from app.business.chat.repository import ActiveConnectionRepository
        from app.business.chat.models import ActiveConnection, ConnectionStatus

        mock_db = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        mock_db.execute = AsyncMock(return_value=mock_result)

        repo = ActiveConnectionRepository(mock_db)
        await repo.list_by_session("session-1")

        # Verify the query was executed (no AttributeError from is_connected)
        mock_db.execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_list_by_user_uses_status_field(self):
        """Test that list_by_user queries status=='connected', not is_connected."""
        from app.business.chat.repository import ActiveConnectionRepository

        mock_db = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        mock_db.execute = AsyncMock(return_value=mock_result)

        repo = ActiveConnectionRepository(mock_db)
        await repo.list_by_user("user-1", "org-1")

        mock_db.execute.assert_called_once()


class TestRepositoryProtocols:
    """Tests for repository protocol definitions."""

    def test_session_repo_protocol_exists(self):
        """Test that session repository protocol exists."""
        from app.business.chat.repository import IChatSessionRepository
        assert IChatSessionRepository is not None

    def test_message_repo_protocol_exists(self):
        """Test that message repository protocol exists."""
        from app.business.chat.repository import IChatMessageRepository
        assert IChatMessageRepository is not None

    def test_connection_repo_protocol_exists(self):
        """Test that connection repository protocol exists."""
        from app.business.chat.repository import IActiveConnectionRepository
        assert IActiveConnectionRepository is not None

    def test_message_repo_has_update_method(self):
        """Test that IChatMessageRepository protocol defines update()."""
        from app.business.chat.repository import IChatMessageRepository
        assert hasattr(IChatMessageRepository, 'update')
