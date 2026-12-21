import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from app.business.chat.websocket import ChatWebSocketHandler, WSMessageType
from app.business.chat.models import ChatSession
from uuid import uuid4

@pytest.mark.asyncio
async def test_handle_message_concurrency():
    # Mocks
    session_factory = MagicMock()
    session = AsyncMock()
    session_factory.return_value.__aenter__.return_value = session
    
    search_service = AsyncMock()
    llm_provider = AsyncMock()
    event_bus = AsyncMock()
    cache = AsyncMock()
    
    # Initialize handler
    handler = ChatWebSocketHandler(
        session_factory=session_factory,
        search_service=search_service,
        llm_provider=llm_provider,
        event_bus=event_bus,
        cache=cache
    )
    
    # Mock internal state
    connection_id = "conn-1"
    session_id = "session-1"
    handler._connection_sessions[connection_id] = session_id
    handler._org_id = "org-1"
    handler._user_id = "user-1"
    
    # Mock WebSocket
    websocket = AsyncMock()
    
    # Mock session repo to return a session
    mock_session_repo = AsyncMock()
    mock_session = ChatSession(id=session_id, title="Test Session", settings_json={})
    mock_session_repo.get_by_id.return_value = mock_session
    
    # Mock message repo
    mock_message_repo = AsyncMock()
    
    # Mock RAG service
    mock_rag_service = AsyncMock()
    
    # Patch repositories and RAG service instantiation
    with patch("app.business.chat.websocket.IChatSessionRepository", return_value=mock_session_repo), \
         patch("app.business.chat.websocket.IChatMessageRepository", return_value=mock_message_repo), \
         patch("app.business.chat.websocket.RAGService", return_value=mock_rag_service):
        
        # Simulate message with multiple models
        payload = {
            "content": "Hello",
            "models": ["gpt-4o", "claude-3-5-sonnet"]
        }
        
        await handler.handle_message(websocket, connection_id, {"type": WSMessageType.MESSAGE, "payload": payload})
        
        # Verification
        
        # 1. Verify session factory was called multiple times
        # Once for user message creation
        # Once for each model (2 models)
        # Total at least 3 times
        assert session_factory.call_count >= 3
        
        # 2. Verify RAG service was instantiated for each model
        assert mock_rag_service.query_stream.call_count == 2
