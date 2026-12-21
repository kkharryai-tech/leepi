"""
Test fixtures for the chat module.

Provides common fixtures for testing chat functionality.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from datetime import datetime
from uuid import uuid4


@pytest.fixture
def org_id():
    """Test organization ID."""
    return str(uuid4())


@pytest.fixture
def user_id():
    """Test user ID."""
    return str(uuid4())


@pytest.fixture
def session_id():
    """Test session ID."""
    return str(uuid4())


@pytest.fixture
def message_id():
    """Test message ID."""
    return str(uuid4())


@pytest.fixture
def connection_id():
    """Test connection ID."""
    return str(uuid4())


@pytest.fixture
def sample_session(org_id, user_id):
    """Create a sample chat session for testing."""
    from app.business.chat.models import ChatSession, SessionStatus
    
    return ChatSession(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        title="Test Chat Session",
        document_ids=["doc-1", "doc-2"],
        collection_ids=[],
        status=SessionStatus.ACTIVE,
        message_count=0,
        total_tokens_used=0,
        is_pinned=False,
        settings_json={},
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_session_with_messages(org_id, user_id):
    """Create a sample session with messages for testing."""
    from app.business.chat.models import ChatSession, SessionStatus
    
    return ChatSession(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        title="Active Chat Session",
        document_ids=["doc-1"],
        collection_ids=[],
        status=SessionStatus.ACTIVE,
        message_count=5,
        total_tokens_used=1500,
        is_pinned=True,
        last_message_at=datetime.utcnow(),
        settings_json={"temperature": 0.7},
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_user_message(org_id, sample_session):
    """Create a sample user message for testing."""
    from app.business.chat.models import ChatMessage, MessageRole, MessageStatus
    
    return ChatMessage(
        id=str(uuid4()),
        org_id=org_id,
        session_id=sample_session.id,
        role=MessageRole.USER,
        content="What is the summary of the Q4 report?",
        citations=[],  # Explicit since SQLAlchemy defaults apply at flush
        attachments=[],
        suggested_questions=[],
        status=MessageStatus.SENT,
        tokens_used=15,
        created_at=datetime.utcnow(),
    )



@pytest.fixture
def sample_assistant_message(org_id, sample_session):
    """Create a sample assistant message for testing."""
    from app.business.chat.models import ChatMessage, MessageRole, MessageStatus
    
    return ChatMessage(
        id=str(uuid4()),
        org_id=org_id,
        session_id=sample_session.id,
        role=MessageRole.ASSISTANT,
        content="Based on the Q4 Financial Report, the company achieved...",
        citations=[
            {"document_id": "doc-1", "chunk_id": "chunk-1", "text": "Q4 revenue..."}
        ],
        attachments=[],  # Explicit since SQLAlchemy defaults apply at flush
        confidence_score=0.92,
        reasoning="I analyzed the financial summary section...",
        suggested_questions=["What were the expenses?", "Compare to Q3?"],
        status=MessageStatus.SENT,
        tokens_used=150,
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_active_connection(org_id, user_id, sample_session):
    """Create a sample active connection for testing."""
    from app.business.chat.models import ActiveConnection, ConnectionStatus
    
    return ActiveConnection(
        id=str(uuid4()),
        user_id=user_id,
        org_id=org_id,
        session_id=sample_session.id,
        connection_id=str(uuid4()),
        client_info={"browser": "Chrome", "platform": "macOS"},
        ip_address="192.168.1.100",
        status=ConnectionStatus.CONNECTED,
        last_ping_at=datetime.utcnow(),
        is_typing=False,
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def mock_session_repo():
    """Create a mock session repository."""
    from app.business.chat.repository import IChatSessionRepository
    return AsyncMock(spec=IChatSessionRepository)


@pytest.fixture
def mock_message_repo():
    """Create a mock message repository."""
    from app.business.chat.repository import IChatMessageRepository
    return AsyncMock(spec=IChatMessageRepository)


@pytest.fixture
def mock_connection_repo():
    """Create a mock connection repository."""
    from app.business.chat.repository import IActiveConnectionRepository
    return AsyncMock(spec=IActiveConnectionRepository)


@pytest.fixture
def mock_event_bus():
    """Create a mock event bus."""
    from app.platform.events import EventBus
    return MagicMock(spec=EventBus)


@pytest.fixture
def mock_rag_service():
    """Create a mock RAG service for query streaming."""
    service = AsyncMock()
    return service
