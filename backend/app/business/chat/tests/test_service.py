"""
Tests for chat service layer.

Tests ChatService business logic.
TDD: These tests should FAIL until service.py is implemented.
"""

import pytest
from datetime import datetime
from uuid import uuid4
from unittest.mock import AsyncMock, MagicMock, patch


class TestChatServiceSessionOperations:
    """Tests for session CRUD operations."""

    @pytest.mark.asyncio
    async def test_create_session_minimal(
        self, mock_session_repo, mock_message_repo, mock_connection_repo, mock_event_bus,
        org_id, user_id,
    ):
        """Test creating session with minimal data."""
        from app.business.chat.service import ChatService
        from app.business.chat.schemas import CreateSessionRequest
        from app.business.chat.models import ChatSession
        
        # Set up mock
        mock_session_repo.create.return_value = ChatSession(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            status="active",
            document_ids=[],
            collection_ids=[],
            message_count=0,
            total_tokens_used=0,
            is_pinned=False,
            settings_json={},
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        
        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
        )
        
        request = CreateSessionRequest()
        result = await service.create_session(org_id, user_id, request)
        
        assert result.org_id == org_id
        mock_session_repo.create.assert_called_once()
        mock_event_bus.publish.assert_called_once()

    @pytest.mark.asyncio
    async def test_create_session_with_documents(
        self, mock_session_repo, mock_message_repo, mock_connection_repo, mock_event_bus,
        org_id, user_id,
    ):
        """Test creating session scoped to documents."""
        from app.business.chat.service import ChatService
        from app.business.chat.schemas import CreateSessionRequest
        from app.business.chat.models import ChatSession
        
        session_id = str(uuid4())
        mock_session_repo.create.return_value = ChatSession(
            id=session_id,
            org_id=org_id,
            created_by_id=user_id,
            title="Q4 Analysis",
            document_ids=["doc-1", "doc-2"],
            collection_ids=[],
            status="active",
            message_count=0,
            total_tokens_used=0,
            is_pinned=False,
            settings_json={},
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        
        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
        )
        
        request = CreateSessionRequest(
            title="Q4 Analysis",
            document_ids=["doc-1", "doc-2"],
        )
        result = await service.create_session(org_id, user_id, request)
        
        assert result.title == "Q4 Analysis"
        assert len(result.document_ids) == 2

    @pytest.mark.asyncio
    async def test_get_session(
        self, mock_session_repo, mock_message_repo, mock_connection_repo, mock_event_bus,
        org_id, user_id, sample_session,
    ):
        """Test getting session by ID."""
        from app.business.chat.service import ChatService
        
        mock_session_repo.get_by_id.return_value = sample_session
        
        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
        )
        
        result = await service.get_session(sample_session.id, org_id)
        
        assert result.id == sample_session.id
        mock_session_repo.get_by_id.assert_called_once_with(sample_session.id, org_id)

    @pytest.mark.asyncio
    async def test_get_session_not_found(
        self, mock_session_repo, mock_message_repo, mock_connection_repo, mock_event_bus,
        org_id,
    ):
        """Test getting non-existent session."""
        from app.business.chat.service import ChatService
        
        mock_session_repo.get_by_id.return_value = None
        
        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
        )
        
        result = await service.get_session("nonexistent", org_id)
        
        assert result is None

    @pytest.mark.asyncio
    async def test_list_sessions(
        self, mock_session_repo, mock_message_repo, mock_connection_repo, mock_event_bus,
        org_id, user_id, sample_session,
    ):
        """Test listing sessions uses deduped list_by_user returning tuple.

        Deduped: list_by_user now returns (sessions, total) in one call instead
        of separate list_by_user + count_by_user sequential calls.
        """
        from app.business.chat.service import ChatService

        # Mock returns tuple: (paginated list, total count) — single method
        mock_session_repo.list_by_user.return_value = ([sample_session], 1)

        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
        )

        result = await service.list_sessions(org_id, user_id, page=1, page_size=20)

        assert result.total == 1
        assert len(result.items) == 1
        # Verify count_by_user is NOT called — it no longer exists
        assert not hasattr(mock_session_repo, 'count_by_user') or \
            not mock_session_repo.count_by_user.called

    @pytest.mark.asyncio
    async def test_delete_session(
        self, mock_session_repo, mock_message_repo, mock_connection_repo, mock_event_bus,
        org_id, user_id, sample_session,
    ):
        """Test deleting a session."""
        from app.business.chat.service import ChatService
        
        mock_session_repo.get_by_id.return_value = sample_session
        mock_session_repo.delete.return_value = True
        
        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
        )
        
        result = await service.delete_session(sample_session.id, org_id, user_id)
        
        assert result is True
        mock_event_bus.publish.assert_called_once()


class TestChatServiceMessageOperations:
    """Tests for message operations."""

    @pytest.mark.asyncio
    async def test_send_message(
        self, mock_session_repo, mock_message_repo, mock_connection_repo, mock_event_bus,
        org_id, user_id, sample_session,
    ):
        """Test sending a user message."""
        from app.business.chat.service import ChatService
        from app.business.chat.schemas import SendMessageRequest
        from app.business.chat.models import ChatMessage, MessageRole, MessageStatus
        
        mock_session_repo.get_by_id.return_value = sample_session
        mock_message_repo.create.return_value = ChatMessage(
            id=str(uuid4()),
            org_id=org_id,
            session_id=sample_session.id,
            role=MessageRole.USER,
            content="What is the Q4 revenue?",
            citations=[],
            attachments=[],
            suggested_questions=[],
            status=MessageStatus.SENT,
            tokens_used=10,
            created_at=datetime.utcnow(),
        )
        
        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
        )
        
        request = SendMessageRequest(content="What is the Q4 revenue?")
        result = await service.send_message(sample_session.id, org_id, user_id, request)
        
        assert result.role == "user"
        mock_message_repo.create.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_messages(
        self, mock_session_repo, mock_message_repo, mock_connection_repo, mock_event_bus,
        org_id, sample_session, sample_user_message, sample_assistant_message,
    ):
        """Test getting message history uses deduped list_by_session returning tuple.

        Deduped: list_by_session now returns (messages, total) in one call instead
        of separate list_by_session + count_by_session sequential calls.
        """
        from app.business.chat.service import ChatService

        mock_session_repo.get_by_id.return_value = sample_session
        # Mock returns tuple: (paginated list, total count) — single method
        mock_message_repo.list_by_session.return_value = ([sample_user_message, sample_assistant_message], 2)

        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
        )

        result = await service.get_messages(sample_session.id, org_id, page=1, page_size=50)

        assert result.total == 2
        assert len(result.items) == 2
        # Verify count_by_session is NOT called — it no longer exists
        assert not hasattr(mock_message_repo, 'count_by_session') or \
            not mock_message_repo.count_by_session.called

    @pytest.mark.asyncio
    async def test_submit_feedback(
        self, mock_session_repo, mock_message_repo, mock_connection_repo, mock_event_bus,
        org_id, user_id, sample_assistant_message, sample_session,
    ):
        """Test submitting feedback on a message (happy path)."""
        from app.business.chat.service import ChatService
        from app.business.chat.schemas import MessageFeedbackRequest

        mock_message_repo.get_by_id.return_value = sample_assistant_message
        mock_message_repo.update_feedback.return_value = True
        sample_session.created_by_id = user_id
        mock_session_repo.get_by_id.return_value = sample_session

        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
        )

        request = MessageFeedbackRequest(rating=1, text="Great!")
        await service.submit_feedback(sample_assistant_message.id, org_id, user_id, request)

        mock_message_repo.update_feedback.assert_called_once()
        mock_event_bus.publish.assert_called_once()


class TestSubmitFeedbackSecurity:
    """TDD tests for feedback security barriers."""

    @pytest.mark.asyncio
    async def test_rejects_feedback_on_user_message(
        self, mock_session_repo, mock_message_repo, mock_connection_repo,
        mock_event_bus, org_id, user_id, sample_user_message,
    ):
        """BARRIER 1: Cannot rate user messages."""
        from app.business.chat.service import ChatService
        from app.business.chat.schemas import MessageFeedbackRequest

        mock_message_repo.get_by_id.return_value = sample_user_message

        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
        )

        request = MessageFeedbackRequest(rating=1)
        with pytest.raises(ValueError, match="assistant"):
            await service.submit_feedback(sample_user_message.id, org_id, user_id, request)

        mock_message_repo.update_feedback.assert_not_called()

    @pytest.mark.asyncio
    async def test_rejects_feedback_from_non_owner(
        self, mock_session_repo, mock_message_repo, mock_connection_repo,
        mock_event_bus, org_id, sample_assistant_message, sample_session,
    ):
        """BARRIER 2: Cannot rate another user's messages."""
        from app.business.chat.service import ChatService
        from app.business.chat.schemas import MessageFeedbackRequest

        mock_message_repo.get_by_id.return_value = sample_assistant_message
        sample_session.created_by_id = "other-user-id"
        mock_session_repo.get_by_id.return_value = sample_session

        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
        )

        request = MessageFeedbackRequest(rating=1)
        with pytest.raises(ValueError, match="another user"):
            await service.submit_feedback(
                sample_assistant_message.id, org_id, "attacker-user-id", request
            )

        mock_message_repo.update_feedback.assert_not_called()

    @pytest.mark.asyncio
    async def test_sanitizes_html_in_feedback_text(
        self, mock_session_repo, mock_message_repo, mock_connection_repo,
        mock_event_bus, org_id, user_id, sample_assistant_message, sample_session,
    ):
        """BARRIER 3: HTML stripped from feedback text."""
        from app.business.chat.service import ChatService
        from app.business.chat.schemas import MessageFeedbackRequest

        mock_message_repo.get_by_id.return_value = sample_assistant_message
        sample_session.created_by_id = user_id
        mock_session_repo.get_by_id.return_value = sample_session
        mock_message_repo.update_feedback.return_value = True

        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
        )

        request = MessageFeedbackRequest(rating=-1, text='<script>alert("xss")</script>Bad answer')
        await service.submit_feedback(sample_assistant_message.id, org_id, user_id, request)

        call_kwargs = mock_message_repo.update_feedback.call_args[1]
        assert "<script>" not in call_kwargs["text"]
        assert "Bad answer" in call_kwargs["text"]

    @pytest.mark.asyncio
    async def test_happy_path_negative_feedback(
        self, mock_session_repo, mock_message_repo, mock_connection_repo,
        mock_event_bus, org_id, user_id, sample_assistant_message, sample_session,
    ):
        """Happy path: thumbs down on own assistant message."""
        from app.business.chat.service import ChatService
        from app.business.chat.schemas import MessageFeedbackRequest

        mock_message_repo.get_by_id.return_value = sample_assistant_message
        sample_session.created_by_id = user_id
        mock_session_repo.get_by_id.return_value = sample_session
        mock_message_repo.update_feedback.return_value = True

        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
        )

        request = MessageFeedbackRequest(rating=-1)
        await service.submit_feedback(sample_assistant_message.id, org_id, user_id, request)

        mock_message_repo.update_feedback.assert_called_once()
        mock_event_bus.publish.assert_called_once()


class TestChatServiceScopeChange:
    """Tests for history buffer clearing on document scope change."""

    @pytest.mark.asyncio
    async def test_update_session_clears_history_on_scope_change(
        self, mock_session_repo, mock_message_repo, mock_connection_repo, mock_event_bus,
        org_id, user_id, sample_session,
    ):
        """Changing document_ids in update_session clears the history buffer."""
        from app.business.chat.service import ChatService
        from app.business.chat.schemas import UpdateSessionRequest
        from app.business.chat.history.buffer import SessionHistoryBuffer

        # Session starts with ["doc-1", "doc-2"]
        mock_session_repo.get_by_id.return_value = sample_session
        mock_session_repo.update.return_value = sample_session

        buffer = SessionHistoryBuffer(max_messages=10)
        # Pre-populate buffer with old-scope history
        buffer.append(sample_session.id, "user", "old scope question")
        buffer.append(sample_session.id, "assistant", "old scope answer about cannabis")

        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
            history_buffer=buffer,
        )

        # Change scope to different documents
        request = UpdateSessionRequest(document_ids=["doc-3"])
        await service.update_session(sample_session.id, org_id, user_id, request)

        # Buffer should be cleared (empty deque, not removed)
        assert len(buffer._buffers.get(sample_session.id, [])) == 0

    @pytest.mark.asyncio
    async def test_update_session_no_clear_when_scope_unchanged(
        self, mock_session_repo, mock_message_repo, mock_connection_repo, mock_event_bus,
        org_id, user_id, sample_session,
    ):
        """Same document_ids in update_session does NOT clear the history buffer."""
        from app.business.chat.service import ChatService
        from app.business.chat.schemas import UpdateSessionRequest
        from app.business.chat.history.buffer import SessionHistoryBuffer

        # Session starts with ["doc-1", "doc-2"]
        mock_session_repo.get_by_id.return_value = sample_session
        mock_session_repo.update.return_value = sample_session

        buffer = SessionHistoryBuffer(max_messages=10)
        buffer.append(sample_session.id, "user", "question")
        buffer.append(sample_session.id, "assistant", "answer")

        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
            history_buffer=buffer,
        )

        # Update with same documents (different order)
        request = UpdateSessionRequest(document_ids=["doc-2", "doc-1"])
        await service.update_session(sample_session.id, org_id, user_id, request)

        # Buffer should NOT be cleared (same scope, different order)
        assert sample_session.id in buffer._buffers
        history = [dict(item) for item in buffer._buffers[sample_session.id]]
        assert len(history) == 2

    @pytest.mark.asyncio
    async def test_update_session_clears_history_all_sources_to_single_doc(
        self, mock_session_repo, mock_message_repo, mock_connection_repo, mock_event_bus,
        org_id, user_id,
    ):
        """Switching from all sources (empty) to a single doc clears history."""
        from app.business.chat.service import ChatService
        from app.business.chat.schemas import UpdateSessionRequest
        from app.business.chat.models import ChatSession, SessionStatus
        from app.business.chat.history.buffer import SessionHistoryBuffer

        # Session with no document filter (all sources)
        session = ChatSession(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            document_ids=[],
            collection_ids=[],
            status=SessionStatus.ACTIVE,
            message_count=2,
            total_tokens_used=100,
            is_pinned=False,
            settings_json={},
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        mock_session_repo.get_by_id.return_value = session
        mock_session_repo.update.return_value = session

        buffer = SessionHistoryBuffer(max_messages=10)
        buffer.append(session.id, "user", "all sources query")
        buffer.append(session.id, "assistant", "answer from all sources")

        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
            history_buffer=buffer,
        )

        # Switch to single document
        request = UpdateSessionRequest(document_ids=["doc-meta"])
        await service.update_session(session.id, org_id, user_id, request)

        # Buffer should be cleared (empty deque, not removed)
        assert len(buffer._buffers.get(session.id, [])) == 0


class TestZeroDocWelcome:
    """TDD tests for zero-document welcome message.

    When a user sends a message and the org has 0 completed documents,
    the service should return a friendly welcome instead of calling RAG.
    """

    @pytest.fixture
    def _make_msg(self, org_id):
        """Helper to make mock_message_repo.create return the input message."""
        def _configure(mock_message_repo):
            async def _create_passthrough(msg):
                return msg
            mock_message_repo.create = AsyncMock(side_effect=_create_passthrough)
            mock_message_repo.db = AsyncMock()
            mock_message_repo.db.commit = AsyncMock()
        return _configure

    @pytest.mark.asyncio
    async def test_zero_docs_returns_welcome_message(
        self, mock_session_repo, mock_message_repo, mock_connection_repo, mock_event_bus,
        org_id, user_id, sample_session, _make_msg,
    ):
        """When org has 0 completed docs and no doc_ids, return welcome."""
        from app.business.chat.service import ChatService
        from app.business.chat.schemas import SendMessageRequest
        from app.business.chat.constants import ZERO_DOC_WELCOME

        sample_session.document_ids = []
        mock_session_repo.get_by_id.return_value = sample_session
        _make_msg(mock_message_repo)

        mock_rag_service = AsyncMock()
        mock_doc_repo_instance = AsyncMock()
        mock_doc_repo_instance.count_by_status.return_value = 0

        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
            rag_service=mock_rag_service,
        )

        request = SendMessageRequest(content="What can you help me with?")

        with patch("app.business.documents.repository.DocumentRepository", return_value=mock_doc_repo_instance):
            with patch("app.security.prompt_protection.get_injection_detector") as mock_detector:
                mock_detector.return_value.detect.return_value = MagicMock(should_block=False)
                result = await service.send_message(sample_session.id, org_id, user_id, request)

        assert ZERO_DOC_WELCOME in result.content
        assert result.metadata_json.get("type") == "welcome"
        mock_rag_service.query.assert_not_called()

    @pytest.mark.asyncio
    async def test_with_docs_skips_welcome_check(
        self, mock_session_repo, mock_message_repo, mock_connection_repo, mock_event_bus,
        org_id, user_id, sample_session, _make_msg,
    ):
        """When session has document_ids, zero-doc check is never reached."""
        from app.business.chat.service import ChatService
        from app.business.chat.schemas import SendMessageRequest

        sample_session.document_ids = ["doc-1"]
        mock_session_repo.get_by_id.return_value = sample_session
        _make_msg(mock_message_repo)

        # RAG service will be called but we let it raise to stop early
        mock_rag_service = AsyncMock()
        mock_rag_service.query = AsyncMock(side_effect=Exception("rag_called"))

        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
            rag_service=mock_rag_service,
        )

        request = SendMessageRequest(content="Summarize the doc")

        with patch("app.business.documents.repository.DocumentRepository") as mock_doc_repo_cls:
            with patch("app.security.prompt_protection.get_injection_detector") as mock_detector:
                mock_detector.return_value.detect.return_value = MagicMock(should_block=False)
                try:
                    await service.send_message(sample_session.id, org_id, user_id, request)
                except Exception:
                    pass

            # DocumentRepository should never have been instantiated (doc_ids was non-empty)
            mock_doc_repo_cls.assert_not_called()

    @pytest.mark.asyncio
    async def test_zero_docs_with_explicit_doc_ids_skips_welcome_check(
        self, mock_session_repo, mock_message_repo, mock_connection_repo, mock_event_bus,
        org_id, user_id, sample_session, _make_msg,
    ):
        """When request has explicit document_ids, zero-doc check is never reached."""
        from app.business.chat.service import ChatService
        from app.business.chat.schemas import SendMessageRequest

        sample_session.document_ids = []
        mock_session_repo.get_by_id.return_value = sample_session
        _make_msg(mock_message_repo)

        mock_rag_service = AsyncMock()
        mock_rag_service.query = AsyncMock(side_effect=Exception("rag_called"))

        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
            rag_service=mock_rag_service,
        )

        request = SendMessageRequest(content="Summarize", document_ids=["doc-1"])

        with patch("app.business.documents.repository.DocumentRepository") as mock_doc_repo_cls:
            with patch("app.security.prompt_protection.get_injection_detector") as mock_detector:
                mock_detector.return_value.detect.return_value = MagicMock(should_block=False)
                try:
                    await service.send_message(sample_session.id, org_id, user_id, request)
                except Exception:
                    pass

            # all_document_ids = ["doc-1"], so zero-doc check is skipped
            mock_doc_repo_cls.assert_not_called()

    @pytest.mark.asyncio
    async def test_welcome_message_stored_in_db(
        self, mock_session_repo, mock_message_repo, mock_connection_repo, mock_event_bus,
        org_id, user_id, sample_session, _make_msg,
    ):
        """Welcome message is persisted via message_repo.create."""
        from app.business.chat.service import ChatService
        from app.business.chat.schemas import SendMessageRequest

        sample_session.document_ids = []
        mock_session_repo.get_by_id.return_value = sample_session
        _make_msg(mock_message_repo)

        mock_doc_repo_instance = AsyncMock()
        mock_doc_repo_instance.count_by_status.return_value = 0

        service = ChatService(
            session_repo=mock_session_repo,
            message_repo=mock_message_repo,
            connection_repo=mock_connection_repo,
            event_bus=mock_event_bus,
            rag_service=AsyncMock(),
        )

        request = SendMessageRequest(content="Hello!")

        with patch("app.business.documents.repository.DocumentRepository", return_value=mock_doc_repo_instance):
            with patch("app.security.prompt_protection.get_injection_detector") as mock_detector:
                mock_detector.return_value.detect.return_value = MagicMock(should_block=False)
                await service.send_message(sample_session.id, org_id, user_id, request)

        # message_repo.create should be called twice: once for user msg, once for welcome
        assert mock_message_repo.create.call_count == 2


class TestChatServiceProtocol:
    """Tests for service protocol."""

    def test_protocol_exists(self):
        """Test that IChatService protocol exists."""
        from app.business.chat.service import IChatService
        assert IChatService is not None

    def test_service_implements_protocol(self):
        """Test that ChatService implements IChatService."""
        from app.business.chat.service import IChatService, ChatService
        
        # Protocol check - ChatService should be compatible with IChatService
        assert hasattr(ChatService, 'create_session')
        assert hasattr(ChatService, 'get_session')
        assert hasattr(ChatService, 'list_sessions')
        assert hasattr(ChatService, 'delete_session')
        assert hasattr(ChatService, 'send_message')
        assert hasattr(ChatService, 'get_messages')
        assert hasattr(ChatService, 'submit_feedback')
