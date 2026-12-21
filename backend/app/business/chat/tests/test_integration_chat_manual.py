
import pytest
import asyncio
from uuid import uuid4
from unittest.mock import MagicMock, AsyncMock
from datetime import datetime

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from sqlalchemy import text

from app.platform.database.connection import Base
# Import models
from app.business.chat.models import ChatSession, ChatMessage, ActiveConnection
from app.business.documents.models import Document
from app.identity.users.models import User
from app.identity.tenants.models import Organization
from app.identity.auth.models import RefreshToken

from app.business.chat.service import ChatService
from app.business.chat.repository import (
    ChatSessionRepository,
    ChatMessageRepository,
    ActiveConnectionRepository,
)
from app.business.chat.schemas import CreateSessionRequest, SendMessageRequest

# Use in-memory SQLite
TEST_DB_URL = "sqlite+aiosqlite:///:memory:"

@pytest.fixture
async def async_engine():
    """Create async engine for in-memory DB."""
    engine = create_async_engine(
        TEST_DB_URL,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()

@pytest.fixture
async def db_session(async_engine):
    """Create async session."""
    async_session = sessionmaker(
        async_engine, class_=AsyncSession, expire_on_commit=False
    )
    async with async_session() as session:
        yield session

@pytest.fixture
def mock_event_bus():
    bus = MagicMock()
    bus.publish = MagicMock()
    return bus

@pytest.fixture
def mock_rag_service():
    service = MagicMock()
    
    # Mock response object
    response = MagicMock()
    response.response = "This is a mocked response about the document."
    response.citations = []
    response.confidence_score = 0.95
    response.reasoning = "Reasoning based on document content."
    response.suggested_questions = []
    response.tokens_used = 50
    response.model_used = "gpt-4"
    # Prevent MagicMock auto-creation — getattr() in service accesses this for metadata_json
    response.strategy_used = None

    service.query = AsyncMock(return_value=response)
    return service

@pytest.fixture
def chat_service(
    db_session,
    mock_event_bus,
    mock_rag_service,
):
    return ChatService(
        session_repo=ChatSessionRepository(db_session),
        message_repo=ChatMessageRepository(db_session),
        connection_repo=ActiveConnectionRepository(db_session),
        event_bus=mock_event_bus,
        rag_service=mock_rag_service,
    )

@pytest.mark.asyncio
async def test_chat_flow_with_document(
    db_session,
    chat_service,
    mock_rag_service,
):
    """
    Integration test for Chat Flow:
    1. Setup Org/User/Document.
    2. Create Chat Session linked to Document.
    3. Send Message (POST).
    4. Verify Response.
    5. Get Messages (GET).
    """
    
    # 1. Setup Data
    org_id = str(uuid4())
    user_id = str(uuid4())
    doc_id = str(uuid4())
    
    # Create Org/User
    org = Organization(id=org_id, name="Test Org", slug="test-org")
    db_session.add(org)
    
    user = User(id=user_id, email="test@example.com", current_org_id=org_id)
    db_session.add(user)
    
    # Create Membership
    from app.identity.tenants.models import Membership
    membership = Membership(
        id=str(uuid4()),
        user_id=user_id,
        org_id=org_id,
        role="owner"
    )
    db_session.add(membership)
    
    # Create Document (simulating it exists)
    doc = Document(
        id=doc_id,
        org_id=org_id,
        created_by_id=user_id,
        title="Integration Doc",
        filename="integration.pdf",
        file_type="pdf",
        file_size=1024,
        mime_type="application/pdf",
        storage_path="s3://test/doc.pdf",
        storage_provider="local",
        status="completed"
    )
    db_session.add(doc)
    await db_session.commit()
    
    print(f"\n[Setup] Created Document: {doc.title} ({doc.id})")

    # 2. Create Chat Session
    create_req = CreateSessionRequest(
        title="Chat about Integration Doc",
        document_ids=[doc_id]
    )
    session = await chat_service.create_session(org_id, user_id, create_req)
    
    assert session.id is not None
    assert session.document_ids == [doc_id]
    print(f"[Step 1] Created Session: {session.id}")
    
    # 3. Send Message
    message_content = "What is this document about?"
    send_req = SendMessageRequest(
        content=message_content,
        document_ids=[doc_id]
    )
    
    print(f"[Step 2] Sending Message: '{message_content}'")
    response = await chat_service.send_message(session.id, org_id, user_id, send_req)
    
    # 4. Verify Response
    assert response.role == "assistant"
    assert response.content == "This is a mocked response about the document."
    print(f"[Step 3] Received Response: '{response.content}'")
    
    # Verify RAG service was called
    mock_rag_service.query.assert_called_once()
    
    # 5. Get History
    history = await chat_service.get_messages(session.id, org_id)
    assert len(history.items) == 2 # User message + Assistant message
    
    print("\n[Step 4] Chat History:")
    for msg in history.items:
        role = "User" if msg.role == "user" else "AI"
        print(f"  {role}: {msg.content}")

    print("\nIntegration test passed: Chat flow verified.")
