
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
from app.identity.tenants.models import Organization, Membership
from app.identity.auth.models import RefreshToken
from app.business.rag.models import RAGQuery

from app.business.chat.service import ChatService
from app.business.chat.repository import (
    ChatSessionRepository,
    ChatMessageRepository,
    ActiveConnectionRepository,
)
from app.business.chat.schemas import CreateSessionRequest, SendMessageRequest
from app.business.rag.service import RAGService
from app.platform.llm.factory import get_llm_provider
from app.business.search.schemas import SearchResponse, SearchResult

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
    bus.publish_async = AsyncMock()
    return bus

@pytest.fixture
def real_llm_provider():
    # Use the configured LLM provider (Groq by default)
    return get_llm_provider(provider="groq")

@pytest.fixture
def mock_search_service():
    service = MagicMock()
    
    # Mock search response with a relevant chunk
    async def mock_search(*args, **kwargs):
        return SearchResponse(
            search_id=str(uuid4()),
            query="test",
            search_type="semantic",
            results=[
                SearchResult(
                    id=str(uuid4()),
                    chunk_id=str(uuid4()),
                    document_id="doc-123",
                    document_title="Apollo Project Info",
                    document_type="pdf",
                    chunk_index=0,
                    text="The Project Apollo was a series of human spaceflight missions undertaken by NASA. The goal was to land the first humans on the Moon.",
                    score=0.9,
                    metadata={"page": 1}
                )
            ],
            total_results=1,
            latency_ms=10,
            search_latency_ms=5
        )
        
    service.search = AsyncMock(side_effect=mock_search)
    return service

@pytest.fixture
def real_rag_service(db_session, mock_search_service, real_llm_provider, mock_event_bus):
    return RAGService(
        db=db_session,
        search_service=mock_search_service,
        llm_provider=real_llm_provider,
        event_bus=mock_event_bus,
        enable_caching=False
    )

@pytest.fixture
def chat_service(
    db_session,
    mock_event_bus,
    real_rag_service,
):
    return ChatService(
        session_repo=ChatSessionRepository(db_session),
        message_repo=ChatMessageRepository(db_session),
        connection_repo=ActiveConnectionRepository(db_session),
        event_bus=mock_event_bus,
        rag_service=real_rag_service,
    )

@pytest.mark.asyncio
async def test_chat_with_real_llm(
    db_session,
    chat_service,
    real_llm_provider,
):
    """
    Integration test using Real LLM (Groq) + Mocked Search.
    """
    # Check if LLM provider is available
    if not await real_llm_provider.health_check():
        pytest.skip("LLM provider is not available")

    # 1. Setup Data
    org_id = str(uuid4())
    user_id = str(uuid4())
    doc_id = "doc-123"
    
    # Create Org/User
    org = Organization(id=org_id, name="Test Org", slug="test-org")
    db_session.add(org)
    
    user = User(id=user_id, email="test@example.com", current_org_id=org_id)
    db_session.add(user)
    
    membership = Membership(id=str(uuid4()), user_id=user_id, org_id=org_id, role="owner")
    db_session.add(membership)
    
    # Create Document
    doc = Document(
        id=doc_id,
        org_id=org_id,
        created_by_id=user_id,
        title="Apollo Project Info",
        filename="apollo.pdf",
        file_type="pdf",
        file_size=1024,
        mime_type="application/pdf",
        storage_path="s3://test/apollo.pdf",
        storage_provider="local",
        status="completed"
    )
    db_session.add(doc)
    await db_session.commit()
    
    print(f"\n[Setup] Created Document: {doc.title}")

    # 2. Create Chat Session
    create_req = CreateSessionRequest(
        title="Real LLM Chat",
        document_ids=[doc_id]
    )
    session = await chat_service.create_session(org_id, user_id, create_req)
    print(f"[Step 1] Created Session: {session.id}")
    
    # 3. Send Message
    message_content = "What was the goal of Project Apollo?"
    print(f"[Step 2] Sending Message to LLM: '{message_content}'")
    
    send_req = SendMessageRequest(
        content=message_content,
        document_ids=[doc_id],
        models=["llama-3.3-70b-versatile"]
    )
    
    # This will call RAGService -> MockSearch -> Real LLM (Groq)
    response = await chat_service.send_message(session.id, org_id, user_id, send_req)
    
    # 4. Verify Response
    print(f"[Step 3] Received Response:")
    print(f"  > {response.content}")
    
    assert response.role == "assistant"
    assert len(response.content) > 10
    # The mock context mentions "Moon", so the LLM should mention it too
    assert "Moon" in response.content or "moon" in response.content

    # Verify model used by querying DB
    message_in_db = await chat_service.message_repo.get_by_id(response.id, org_id)
    print(f"[Step 4] Message Metadata in DB: {message_in_db.metadata_json}")
    assert message_in_db.metadata_json.get("model") == "llama-3.3-70b-versatile"
    
    print("\nIntegration test passed: Real LLM generated a relevant response.")
