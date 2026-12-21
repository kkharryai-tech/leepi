"""
Tests for WebSocket handler.

Tests real-time WebSocket communication and streaming.
Matches actual ChatWebSocketHandler constructor signature:
    (session_factory, search_service, llm_provider, event_bus, cache)
"""

import pytest
from contextlib import asynccontextmanager
from datetime import datetime
from uuid import uuid4
from unittest.mock import AsyncMock, MagicMock, patch
import json

# Import all identity models so SQLAlchemy mapper initialisation completes.
# Without this, constructing ChatSession / ActiveConnection triggers
# Mapper[Membership] → can't find 'User' because User model isn't registered.
import app.identity.users.models  # noqa: F401
import app.identity.tenants.models  # noqa: F401


# ---------------------------------------------------------------------------
# Fixtures specific to WebSocket handler tests
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_db_session():
    """Mock async SQLAlchemy session returned by session_factory."""
    session = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    session.flush = AsyncMock()
    session.refresh = AsyncMock()
    session.execute = AsyncMock()
    session.add = MagicMock()
    return session


@pytest.fixture
def mock_session_factory(mock_db_session):
    """Async context manager factory that yields mock_db_session."""
    @asynccontextmanager
    async def factory():
        yield mock_db_session
    return factory


@pytest.fixture
def mock_search_service():
    """Mock search service."""
    return AsyncMock()


@pytest.fixture
def mock_llm_provider():
    """Mock LLM provider."""
    return AsyncMock()


@pytest.fixture
def mock_cache():
    """Mock cache."""
    return AsyncMock()


@pytest.fixture
def make_handler(mock_session_factory, mock_search_service, mock_llm_provider, mock_event_bus, mock_cache):
    """Factory that creates a ChatWebSocketHandler with mocked deps."""
    from app.business.chat.websocket import ChatWebSocketHandler

    def _make(**overrides):
        return ChatWebSocketHandler(
            session_factory=overrides.get("session_factory", mock_session_factory),
            search_service=overrides.get("search_service", mock_search_service),
            llm_provider=overrides.get("llm_provider", mock_llm_provider),
            event_bus=overrides.get("event_bus", mock_event_bus),
            cache=overrides.get("cache", mock_cache),
        )
    return _make


class TestChatWebSocketHandler:
    """Tests for ChatWebSocketHandler."""

    @pytest.mark.asyncio
    async def test_handler_initialization(self, make_handler):
        """Test handler initialization with correct constructor."""
        handler = make_handler()
        assert handler is not None
        assert handler._connections == {}
        assert handler._connection_sessions == {}
        assert handler._connection_context == {}

    @pytest.mark.asyncio
    async def test_connect(
        self, make_handler, mock_db_session, mock_event_bus, org_id, user_id,
    ):
        """Test WebSocket connection stores context and emits event."""
        handler = make_handler()

        mock_websocket = AsyncMock()
        mock_websocket.accept = AsyncMock()

        with patch(
            "app.business.chat.websocket.ActiveConnectionRepository"
        ) as MockRepo:
            mock_repo = AsyncMock()
            mock_repo.create = AsyncMock()
            MockRepo.return_value = mock_repo

            connection_id = await handler.connect(mock_websocket, org_id, user_id)

        assert connection_id is not None
        mock_websocket.accept.assert_called_once()
        mock_event_bus.publish.assert_called_once()
        # Per-connection context should be stored
        assert connection_id in handler._connection_context
        assert handler._connection_context[connection_id]["org_id"] == org_id
        assert handler._connection_context[connection_id]["user_id"] == user_id

    @pytest.mark.asyncio
    async def test_disconnect(
        self, make_handler, mock_event_bus, org_id, user_id, connection_id,
    ):
        """Test WebSocket disconnection cleans up context."""
        handler = make_handler()

        # Pre-populate handler state
        handler._connections[connection_id] = AsyncMock()
        handler._connection_sessions[connection_id] = "sess-1"
        handler._connection_context[connection_id] = {"org_id": org_id, "user_id": user_id}

        with patch(
            "app.business.chat.websocket.ActiveConnectionRepository"
        ) as MockRepo:
            mock_repo = AsyncMock()
            mock_repo.disconnect = AsyncMock(return_value=True)
            MockRepo.return_value = mock_repo

            await handler.disconnect(connection_id, org_id, user_id)

        assert connection_id not in handler._connections
        assert connection_id not in handler._connection_sessions
        assert connection_id not in handler._connection_context
        mock_event_bus.publish.assert_called_once()

    @pytest.mark.asyncio
    async def test_handle_ping(self, make_handler, connection_id):
        """Test ping message handling sends pong."""
        handler = make_handler()

        mock_websocket = AsyncMock()
        message = {"type": "ping", "payload": {}}

        with patch(
            "app.business.chat.websocket.ActiveConnectionRepository"
        ) as MockRepo:
            mock_repo = AsyncMock()
            mock_repo.update_last_ping = AsyncMock(return_value=True)
            MockRepo.return_value = mock_repo

            await handler.handle_message(mock_websocket, connection_id, message)

        # Should send pong response
        mock_websocket.send_json.assert_called()
        sent = mock_websocket.send_json.call_args[0][0]
        assert sent["type"] == "pong"

    @pytest.mark.asyncio
    async def test_handle_subscribe(
        self, make_handler, connection_id, session_id, org_id,
    ):
        """Test session subscription verifies session and stores mapping."""
        from app.business.chat.models import ChatSession, SessionStatus

        handler = make_handler()
        handler._connection_context[connection_id] = {"org_id": org_id, "user_id": "user-1"}

        mock_session_obj = ChatSession(
            id=session_id,
            org_id=org_id,
            created_by_id="user-1",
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

        mock_websocket = AsyncMock()
        message = {"type": "subscribe", "payload": {"session_id": session_id}}

        with patch(
            "app.business.chat.websocket.ChatSessionRepository"
        ) as MockRepo:
            mock_repo = AsyncMock()
            mock_repo.get_by_id = AsyncMock(return_value=mock_session_obj)
            MockRepo.return_value = mock_repo

            await handler.handle_message(mock_websocket, connection_id, message)

        # Should store session mapping and send subscribed response
        assert handler._connection_sessions[connection_id] == session_id
        mock_websocket.send_json.assert_called()
        sent = mock_websocket.send_json.call_args[0][0]
        assert sent["type"] == "subscribed"

    @pytest.mark.asyncio
    async def test_handle_typing(
        self, make_handler, connection_id, session_id, org_id,
    ):
        """Test typing indicator."""
        handler = make_handler()
        handler._connection_context[connection_id] = {"org_id": org_id, "user_id": "user-1"}
        handler._connection_sessions[connection_id] = session_id

        mock_websocket = AsyncMock()
        message = {"type": "typing", "payload": {"session_id": session_id, "is_typing": True}}

        with patch(
            "app.business.chat.websocket.ActiveConnectionRepository"
        ) as MockRepo:
            mock_repo = AsyncMock()
            mock_repo.set_typing = AsyncMock(return_value=True)
            MockRepo.return_value = mock_repo

            await handler.handle_message(mock_websocket, connection_id, message)


class TestStreamingHandler:
    """Tests for streaming response handling."""

    @pytest.mark.asyncio
    async def test_stream_response(self, make_handler):
        """Test streaming an LLM response returns accumulated text."""
        handler = make_handler()

        mock_websocket = AsyncMock()

        chunks = ["Hello", " world", "!"]

        async def mock_stream():
            for chunk in chunks:
                yield chunk

        result = await handler.stream_response(mock_websocket, "sess-1", "msg-1", mock_stream())

        # Should return accumulated text
        assert result == "Hello world!"
        # Should send start, tokens, and done
        assert mock_websocket.send_json.call_count >= 3

    @pytest.mark.asyncio
    async def test_stream_sends_structured_chunks(self, make_handler):
        """Test that streaming sends properly structured chunks."""
        handler = make_handler()

        mock_websocket = AsyncMock()
        sent_messages = []
        mock_websocket.send_json = AsyncMock(side_effect=lambda x: sent_messages.append(x))

        async def mock_stream():
            yield "Test"

        result = await handler.stream_response(mock_websocket, "sess-1", "msg-1", mock_stream())

        # Check first message is start
        assert sent_messages[0]["type"] == "start"
        # Check last message is done
        assert sent_messages[-1]["type"] == "done"
        # Result should be accumulated text
        assert result == "Test"

    @pytest.mark.asyncio
    async def test_stream_response_empty_stream(self, make_handler):
        """Test streaming with no chunks returns empty string."""
        handler = make_handler()

        mock_websocket = AsyncMock()

        async def empty_stream():
            return
            yield  # Make it an async generator

        result = await handler.stream_response(mock_websocket, "sess-1", "msg-1", empty_stream())

        assert result == ""


class TestConnectionManager:
    """Tests for connection management."""

    @pytest.mark.asyncio
    async def test_broadcast_to_session(
        self, make_handler, session_id,
    ):
        """Test broadcasting message to all session connections."""
        from app.business.chat.models import ActiveConnection, ConnectionStatus

        handler = make_handler()

        mock_connection = ActiveConnection(
            id="conn-1",
            user_id="user-1",
            org_id="org-1",
            connection_id="conn-id-1",
            session_id=session_id,
            status=ConnectionStatus.CONNECTED,
            is_typing=False,
            client_info={},
            last_ping_at=datetime.utcnow(),
            created_at=datetime.utcnow(),
        )

        # Register a mock websocket
        mock_ws = AsyncMock()
        handler._connections["conn-id-1"] = mock_ws

        with patch(
            "app.business.chat.websocket.ActiveConnectionRepository"
        ) as MockRepo:
            mock_repo = AsyncMock()
            mock_repo.list_by_session = AsyncMock(return_value=[mock_connection])
            MockRepo.return_value = mock_repo

            await handler.broadcast_to_session(session_id, {"type": "test", "data": "hello"})

        mock_ws.send_json.assert_called_once()


class TestPerConnectionContext:
    """Tests for per-connection context isolation (Phase 2 fix)."""

    @pytest.mark.asyncio
    async def test_concurrent_connections_isolate_context(self, make_handler, mock_event_bus):
        """Two connections with different org_ids should not cross-contaminate."""
        handler = make_handler()

        ws1 = AsyncMock()
        ws1.accept = AsyncMock()
        ws2 = AsyncMock()
        ws2.accept = AsyncMock()

        with patch(
            "app.business.chat.websocket.ActiveConnectionRepository"
        ) as MockRepo:
            mock_repo = AsyncMock()
            mock_repo.create = AsyncMock()
            MockRepo.return_value = mock_repo

            conn1 = await handler.connect(ws1, "org-A", "user-A")
            conn2 = await handler.connect(ws2, "org-B", "user-B")

        assert handler._get_context(conn1)["org_id"] == "org-A"
        assert handler._get_context(conn1)["user_id"] == "user-A"
        assert handler._get_context(conn2)["org_id"] == "org-B"
        assert handler._get_context(conn2)["user_id"] == "user-B"

    def test_get_context_missing_connection_returns_unknown(self, make_handler):
        """Missing connection ID returns unknown org/user."""
        handler = make_handler()
        ctx = handler._get_context("nonexistent")
        assert ctx["org_id"] == "unknown"
        assert ctx["user_id"] == "unknown"


class TestDocumentScoping:
    """Tests for document_ids extraction and scoping in WS messages."""

    @pytest.mark.asyncio
    async def test_handle_message_passes_document_ids_to_rag(
        self, make_handler, connection_id, session_id, org_id, user_id,
    ):
        """WS message with document_ids should pass them to RAGQueryRequest."""
        from app.business.chat.models import ChatSession, SessionStatus

        handler = make_handler()
        handler._connection_context[connection_id] = {"org_id": org_id, "user_id": user_id}
        handler._connection_sessions[connection_id] = session_id

        mock_websocket = AsyncMock()

        # Session with NO document_ids (payload should take precedence)
        mock_session_obj = MagicMock(spec=ChatSession)
        mock_session_obj.document_ids = []
        mock_session_obj.settings_json = {}

        message = {
            "type": "message",
            "payload": {
                "content": "What is this about?",
                "document_ids": ["doc-A", "doc-B"],
            },
        }

        captured_request = {}

        with patch("app.business.chat.websocket.ChatMessageRepository") as MockMsgRepo, \
             patch("app.business.chat.websocket.ChatSessionRepository") as MockSessRepo, \
             patch("app.business.chat.websocket.RAGService") as MockRAGService, \
             patch("app.security.prompt_protection.get_injection_detector") as MockDetector:

            # Injection detector: allow message through
            mock_detector = MagicMock()
            mock_detector.detect.return_value = MagicMock(should_block=False)
            MockDetector.return_value = mock_detector

            # Message repo: create succeeds
            mock_msg_repo = AsyncMock()
            mock_msg_repo.create = AsyncMock()
            MockMsgRepo.return_value = mock_msg_repo

            # Session repo: return session with empty document_ids
            mock_sess_repo = AsyncMock()
            mock_sess_repo.get_by_id = AsyncMock(return_value=mock_session_obj)
            MockSessRepo.return_value = mock_sess_repo

            # RAG service: capture the request
            mock_rag = AsyncMock()
            async def capture_stream(request, *args, **kwargs):
                captured_request["req"] = request
                # Yield a done chunk to end the stream
                from app.business.rag.schemas import RAGStreamChunk
                yield RAGStreamChunk(type="done", content="")
            mock_rag.query_stream = capture_stream
            MockRAGService.return_value = mock_rag

            with patch("app.platform.config.get_settings") as MockSettings:
                mock_settings = MagicMock()
                mock_settings.llm_provider = "groq"
                mock_settings.groq_model = "llama-3.3-70b-versatile"
                MockSettings.return_value = mock_settings

                await handler.handle_message(mock_websocket, connection_id, message)

        assert "req" in captured_request
        assert captured_request["req"].document_ids == ["doc-A", "doc-B"]

    @pytest.mark.asyncio
    async def test_handle_message_falls_back_to_session_document_ids(
        self, make_handler, connection_id, session_id, org_id, user_id,
    ):
        """WS message WITHOUT document_ids should fall back to session's document_ids."""
        from app.business.chat.models import ChatSession, SessionStatus

        handler = make_handler()
        handler._connection_context[connection_id] = {"org_id": org_id, "user_id": user_id}
        handler._connection_sessions[connection_id] = session_id

        mock_websocket = AsyncMock()

        # Session WITH document_ids
        mock_session_obj = MagicMock(spec=ChatSession)
        mock_session_obj.document_ids = ["doc-from-session"]
        mock_session_obj.settings_json = {}

        message = {
            "type": "message",
            "payload": {
                "content": "Tell me about this document",
                # No document_ids in payload
            },
        }

        captured_request = {}

        with patch("app.business.chat.websocket.ChatMessageRepository") as MockMsgRepo, \
             patch("app.business.chat.websocket.ChatSessionRepository") as MockSessRepo, \
             patch("app.business.chat.websocket.RAGService") as MockRAGService, \
             patch("app.security.prompt_protection.get_injection_detector") as MockDetector:

            mock_detector = MagicMock()
            mock_detector.detect.return_value = MagicMock(should_block=False)
            MockDetector.return_value = mock_detector

            mock_msg_repo = AsyncMock()
            mock_msg_repo.create = AsyncMock()
            MockMsgRepo.return_value = mock_msg_repo

            mock_sess_repo = AsyncMock()
            mock_sess_repo.get_by_id = AsyncMock(return_value=mock_session_obj)
            MockSessRepo.return_value = mock_sess_repo

            mock_rag = AsyncMock()
            async def capture_stream(request, *args, **kwargs):
                captured_request["req"] = request
                from app.business.rag.schemas import RAGStreamChunk
                yield RAGStreamChunk(type="done", content="")
            mock_rag.query_stream = capture_stream
            MockRAGService.return_value = mock_rag

            with patch("app.platform.config.get_settings") as MockSettings:
                mock_settings = MagicMock()
                mock_settings.llm_provider = "groq"
                mock_settings.groq_model = "llama-3.3-70b-versatile"
                MockSettings.return_value = mock_settings

                await handler.handle_message(mock_websocket, connection_id, message)

        assert "req" in captured_request
        assert captured_request["req"].document_ids == ["doc-from-session"]

    @pytest.mark.asyncio
    async def test_handle_message_no_document_ids_searches_all(
        self, make_handler, connection_id, session_id, org_id, user_id,
    ):
        """No document_ids in payload or session → RAGQueryRequest.document_ids=None (search all)."""
        from app.business.chat.models import ChatSession, SessionStatus

        handler = make_handler()
        handler._connection_context[connection_id] = {"org_id": org_id, "user_id": user_id}
        handler._connection_sessions[connection_id] = session_id

        mock_websocket = AsyncMock()

        # Session with NO document_ids
        mock_session_obj = MagicMock(spec=ChatSession)
        mock_session_obj.document_ids = None
        mock_session_obj.settings_json = {}

        message = {
            "type": "message",
            "payload": {"content": "General question about everything"},
        }

        captured_request = {}

        with patch("app.business.chat.websocket.ChatMessageRepository") as MockMsgRepo, \
             patch("app.business.chat.websocket.ChatSessionRepository") as MockSessRepo, \
             patch("app.business.chat.websocket.RAGService") as MockRAGService, \
             patch("app.security.prompt_protection.get_injection_detector") as MockDetector:

            mock_detector = MagicMock()
            mock_detector.detect.return_value = MagicMock(should_block=False)
            MockDetector.return_value = mock_detector

            mock_msg_repo = AsyncMock()
            mock_msg_repo.create = AsyncMock()
            MockMsgRepo.return_value = mock_msg_repo

            mock_sess_repo = AsyncMock()
            mock_sess_repo.get_by_id = AsyncMock(return_value=mock_session_obj)
            MockSessRepo.return_value = mock_sess_repo

            mock_rag = AsyncMock()
            async def capture_stream(request, *args, **kwargs):
                captured_request["req"] = request
                from app.business.rag.schemas import RAGStreamChunk
                yield RAGStreamChunk(type="done", content="")
            mock_rag.query_stream = capture_stream
            MockRAGService.return_value = mock_rag

            with patch("app.platform.config.get_settings") as MockSettings:
                mock_settings = MagicMock()
                mock_settings.llm_provider = "groq"
                mock_settings.groq_model = "llama-3.3-70b-versatile"
                MockSettings.return_value = mock_settings

                await handler.handle_message(mock_websocket, connection_id, message)

        assert "req" in captured_request
        assert captured_request["req"].document_ids is None

    @pytest.mark.asyncio
    async def test_handle_message_empty_document_ids_searches_all(
        self, make_handler, connection_id, session_id, org_id, user_id,
    ):
        """Payload with document_ids=[] → same as no selection → search all."""
        from app.business.chat.models import ChatSession, SessionStatus

        handler = make_handler()
        handler._connection_context[connection_id] = {"org_id": org_id, "user_id": user_id}
        handler._connection_sessions[connection_id] = session_id

        mock_websocket = AsyncMock()

        mock_session_obj = MagicMock(spec=ChatSession)
        mock_session_obj.document_ids = []
        mock_session_obj.settings_json = {}

        message = {
            "type": "message",
            "payload": {
                "content": "Search everything",
                "document_ids": [],
            },
        }

        captured_request = {}

        with patch("app.business.chat.websocket.ChatMessageRepository") as MockMsgRepo, \
             patch("app.business.chat.websocket.ChatSessionRepository") as MockSessRepo, \
             patch("app.business.chat.websocket.RAGService") as MockRAGService, \
             patch("app.security.prompt_protection.get_injection_detector") as MockDetector:

            mock_detector = MagicMock()
            mock_detector.detect.return_value = MagicMock(should_block=False)
            MockDetector.return_value = mock_detector

            mock_msg_repo = AsyncMock()
            mock_msg_repo.create = AsyncMock()
            MockMsgRepo.return_value = mock_msg_repo

            mock_sess_repo = AsyncMock()
            mock_sess_repo.get_by_id = AsyncMock(return_value=mock_session_obj)
            MockSessRepo.return_value = mock_sess_repo

            mock_rag = AsyncMock()
            async def capture_stream(request, *args, **kwargs):
                captured_request["req"] = request
                from app.business.rag.schemas import RAGStreamChunk
                yield RAGStreamChunk(type="done", content="")
            mock_rag.query_stream = capture_stream
            MockRAGService.return_value = mock_rag

            with patch("app.platform.config.get_settings") as MockSettings:
                mock_settings = MagicMock()
                mock_settings.llm_provider = "groq"
                mock_settings.groq_model = "llama-3.3-70b-versatile"
                MockSettings.return_value = mock_settings

                await handler.handle_message(mock_websocket, connection_id, message)

        assert "req" in captured_request
        assert captured_request["req"].document_ids is None


class TestWebSocketProtocol:
    """Tests for WebSocket protocol."""

    def test_handler_class_exists(self):
        """Test that handler class exists."""
        from app.business.chat.websocket import ChatWebSocketHandler
        assert ChatWebSocketHandler is not None

    def test_message_types(self):
        """Test valid message types including SOURCES."""
        from app.business.chat.websocket import WSMessageType

        assert WSMessageType.PING == "ping"
        assert WSMessageType.PONG == "pong"
        assert WSMessageType.SUBSCRIBE == "subscribe"
        assert WSMessageType.UNSUBSCRIBE == "unsubscribe"
        assert WSMessageType.MESSAGE == "message"
        assert WSMessageType.TYPING == "typing"
        assert WSMessageType.START == "start"
        assert WSMessageType.TOKEN == "token"
        assert WSMessageType.DONE == "done"
        assert WSMessageType.ERROR == "error"
        assert WSMessageType.SOURCES == "sources"
