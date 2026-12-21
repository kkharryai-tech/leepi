"""
Pytest fixtures for RAG module tests.

Provides fixtures for:
- Database sessions
- Mock services (LLM, Search, Embedding)
- Test data factories
- Pipeline component mocks
"""

import pytest
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4
from dataclasses import dataclass, field

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import StaticPool

from app.platform.database.connection import Base


# ============================================================================
# Import real models for foreign key references
# ============================================================================

# Import real models to ensure the tables exist in the SQLAlchemy metadata
from app.identity.users.models import User  # noqa: F401
from app.identity.tenants.models import Organization  # noqa: F401
from app.business.chat.models import ChatSession  # noqa: F401


# ============================================================================
# Database Fixtures
# ============================================================================


@pytest.fixture(scope="function")
def db_engine():
    """Create an in-memory SQLite engine for testing."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    yield engine
    engine.dispose()


@pytest.fixture(scope="function")
def db_session(db_engine):
    """Create a new database session for a test."""
    SessionFactory = sessionmaker(bind=db_engine)
    session = SessionFactory()
    yield session
    session.rollback()
    session.close()


# ============================================================================
# Mock LLM Provider
# ============================================================================


@dataclass
class MockLLMResponse:
    """Mock LLM response."""
    content: str
    model: str = "mock-model"
    input_tokens: int = 100
    output_tokens: int = 50
    total_tokens: int = 150
    finish_reason: str = "stop"
    latency_ms: int = 500


class MockLLMProvider:
    """Mock LLM provider for testing."""

    def __init__(
        self,
        default_response: str = "This is a test response with citation [1].",
        model_name: str = "mock-gpt-4",
    ):
        self._default_response = default_response
        self._model_name = model_name
        self._generate_called = False
        self._stream_called = False
        self._last_messages = None

    @property
    def model_name(self) -> str:
        return self._model_name

    async def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        stop: Optional[List[str]] = None,
        **kwargs,
    ) -> MockLLMResponse:
        """Generate a mock response."""
        self._generate_called = True
        self._last_messages = messages
        return MockLLMResponse(
            content=self._default_response,
            model=self._model_name,
        )

    async def generate_stream(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        stop: Optional[List[str]] = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        """Stream mock response tokens."""
        self._stream_called = True
        self._last_messages = messages
        # Stream word by word
        words = self._default_response.split()
        for word in words:
            yield word + " "

    async def get_embeddings(
        self,
        texts: List[str],
        model: Optional[str] = None,
    ) -> List[List[float]]:
        """Get mock embeddings."""
        import hashlib
        embeddings = []
        for text in texts:
            hash_bytes = hashlib.sha256(text.encode()).digest()
            embedding = [(b - 128) / 128.0 for b in hash_bytes[:384]]
            embeddings.append(embedding)
        return embeddings

    async def health_check(self) -> bool:
        return True

    async def close(self) -> None:
        pass


@pytest.fixture
def mock_llm_provider() -> MockLLMProvider:
    """Create a mock LLM provider."""
    return MockLLMProvider()


@pytest.fixture
def mock_llm_with_citations() -> MockLLMProvider:
    """Create a mock LLM that returns responses with citations."""
    return MockLLMProvider(
        default_response=(
            "Based on the documentation [1], the authentication system uses JWT tokens. "
            "The configuration is stored in the config file [2]. "
            "For more details, see the API guide [3]."
        )
    )


# ============================================================================
# Mock Embedding Service
# ============================================================================


class MockEmbeddingService:
    """Mock embedding service for testing."""

    def __init__(self, dimension: int = 384):
        self._dimension = dimension

    async def embed(self, text: str) -> List[float]:
        """Generate a deterministic mock embedding based on text."""
        import hashlib
        hash_bytes = hashlib.sha256(text.encode()).digest()
        embedding = []
        for i in range(self._dimension):
            byte_idx = i % len(hash_bytes)
            embedding.append((hash_bytes[byte_idx] - 128) / 128.0)
        return embedding

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        return [await self.embed(text) for text in texts]

    @property
    def embedding_dimension(self) -> int:
        return self._dimension


@pytest.fixture
def mock_embedding_service() -> MockEmbeddingService:
    """Create a mock embedding service."""
    return MockEmbeddingService()


# ============================================================================
# Mock Search Service
# ============================================================================


@dataclass
class MockSearchResult:
    """Mock search result."""
    chunk_id: str
    document_id: str
    document_title: str
    content: str
    score: float
    page_number: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class MockSearchService:
    """Mock search service for testing."""

    def __init__(self, results: Optional[List[MockSearchResult]] = None):
        self._results = results or self._default_results()
        self._search_called = False
        self._last_query = None

    def _default_results(self) -> List[MockSearchResult]:
        """Create default mock search results."""
        return [
            MockSearchResult(
                chunk_id="chunk-1",
                document_id="doc-1",
                document_title="Authentication Guide",
                content="JWT tokens are used for authentication. Configure the secret key in settings.",
                score=0.95,
                page_number=5,
            ),
            MockSearchResult(
                chunk_id="chunk-2",
                document_id="doc-1",
                document_title="Authentication Guide",
                content="OAuth2 integration supports Google, GitHub, and Apple providers.",
                score=0.88,
                page_number=12,
            ),
            MockSearchResult(
                chunk_id="chunk-3",
                document_id="doc-2",
                document_title="API Reference",
                content="All API endpoints require Bearer token authentication in the header.",
                score=0.82,
                page_number=3,
            ),
        ]

    async def search(
        self,
        request: Any,
        user_id: str,
        org_id: str,
    ) -> Any:
        """Execute a mock search."""
        self._search_called = True
        self._last_query = getattr(request, "query", None)

        # Return mock response object
        class MockSearchResponse:
            def __init__(self, results):
                self.results = results
                self.search_id = str(uuid4())
                self.total = len(results)

        return MockSearchResponse(self._results)


@pytest.fixture
def mock_search_service() -> MockSearchService:
    """Create a mock search service."""
    return MockSearchService()


@pytest.fixture
def mock_search_service_no_results() -> MockSearchService:
    """Create a mock search service that returns no results."""
    return MockSearchService(results=[])


# ============================================================================
# Mock Event Bus
# ============================================================================


class MockEventBus:
    """Mock event bus for testing."""

    def __init__(self):
        self.published_events: List[Any] = []

    def publish(self, event: Any) -> None:
        """Record published event."""
        self.published_events.append(event)

    def clear(self) -> None:
        """Clear recorded events."""
        self.published_events.clear()

    def get_events_by_type(self, event_type: type) -> List[Any]:
        """Get all events of a specific type."""
        return [e for e in self.published_events if isinstance(e, event_type)]


@pytest.fixture
def mock_event_bus() -> MockEventBus:
    """Create a mock event bus."""
    return MockEventBus()


# ============================================================================
# Sample Data Factories
# ============================================================================


@pytest.fixture
def sample_org_id() -> str:
    """Sample organization ID."""
    return "org-test-123"


@pytest.fixture
def sample_user_id() -> str:
    """Sample user ID."""
    return "user-test-456"


@pytest.fixture
def sample_session_id() -> str:
    """Sample session ID."""
    return "session-test-789"


@pytest.fixture
def sample_query() -> str:
    """Sample query text."""
    return "How do I configure authentication in the system?"


@pytest.fixture
def sample_context_text() -> str:
    """Sample context text for synthesis."""
    return """
[Source 1: Authentication Guide, Page 5]
JWT tokens are used for authentication. Configure the secret key in settings.

[Source 2: Authentication Guide, Page 12]
OAuth2 integration supports Google, GitHub, and Apple providers.

[Source 3: API Reference, Page 3]
All API endpoints require Bearer token authentication in the header.
"""


@pytest.fixture
def sample_response_with_citations() -> str:
    """Sample LLM response with citations."""
    return (
        "To configure authentication, you need to set up JWT tokens [1]. "
        "The system supports multiple OAuth2 providers including Google and GitHub [2]. "
        "Remember to include Bearer tokens in your API requests [3]."
    )


# ============================================================================
# Guardrail Test Data
# ============================================================================


@pytest.fixture
def hallucination_test_cases() -> List[Dict[str, Any]]:
    """Test cases for hallucination detection."""
    return [
        {
            "name": "valid_response",
            "query": "What authentication methods are supported?",
            "response": "JWT tokens and OAuth2 are supported [1].",
            "context": "JWT tokens are used. OAuth2 is available.",
            "should_pass": True,
        },
        {
            "name": "hallucinated_claim",
            "query": "What authentication methods are supported?",
            "response": "The system supports biometric authentication and retinal scans.",
            "context": "JWT tokens are used. OAuth2 is available.",
            "should_pass": False,
        },
        {
            "name": "uncited_but_correct",
            "query": "What is used for authentication?",
            "response": "JWT tokens are used for authentication.",
            "context": "JWT tokens are used for authentication. Configure the secret key.",
            "should_pass": True,  # Correct even without citation
        },
    ]


@pytest.fixture
def relevance_test_cases() -> List[Dict[str, Any]]:
    """Test cases for relevance checking."""
    return [
        {
            "name": "relevant_response",
            "query": "How to configure authentication?",
            "response": "To configure authentication, set up the JWT secret key in your config file.",
            "should_pass": True,
        },
        {
            "name": "irrelevant_response",
            "query": "How to configure authentication?",
            "response": "The weather today is sunny with a high of 75 degrees.",
            "should_pass": False,
        },
        {
            "name": "partially_relevant",
            "query": "What are the API rate limits?",
            "response": "Rate limits are configured per tier. Also, authentication uses JWT tokens.",
            "should_pass": True,  # Partially relevant is okay
        },
    ]


# ============================================================================
# Performance Testing Fixtures
# ============================================================================


@pytest.fixture
def large_context_chunks() -> List[MockSearchResult]:
    """Large number of chunks for performance testing."""
    chunks = []
    for i in range(50):
        chunks.append(
            MockSearchResult(
                chunk_id=f"chunk-{i}",
                document_id=f"doc-{i // 10}",
                document_title=f"Document {i // 10}",
                content=f"This is content chunk {i}. " * 20,  # ~200 words per chunk
                score=0.95 - (i * 0.01),
                page_number=i + 1,
            )
        )
    return chunks


@pytest.fixture
def slow_llm_provider() -> MockLLMProvider:
    """LLM provider that simulates slow responses."""
    import asyncio

    class SlowMockLLMProvider(MockLLMProvider):
        async def generate(self, *args, **kwargs):
            await asyncio.sleep(0.5)  # Simulate latency
            return await super().generate(*args, **kwargs)

        async def generate_stream(self, *args, **kwargs):
            await asyncio.sleep(0.1)  # Initial latency
            async for token in super().generate_stream(*args, **kwargs):
                await asyncio.sleep(0.01)  # Token latency
                yield token

    return SlowMockLLMProvider()


# ============================================================================
# Mock Cache
# ============================================================================


@pytest.fixture
def mock_cache():
    """Mock the cache for testing."""
    cache = AsyncMock()
    cache.get.return_value = None
    cache.set.return_value = True

    with patch("app.platform.cache.get_cache", return_value=cache):
        yield cache


# ============================================================================
# Test Helpers
# ============================================================================


def make_rag_query_request(
    query: str = "Test question",
    document_ids: Optional[List[str]] = None,
    top_k: int = 10,
    strategy: str = "simple",
    include_citations: bool = True,
    stream: bool = False,
) -> Dict[str, Any]:
    """Create a RAG query request dict for testing."""
    return {
        "query": query,
        "document_ids": document_ids,
        "top_k": top_k,
        "strategy": strategy,
        "include_citations": include_citations,
        "stream": stream,
    }


def assert_citation_format(citation: Dict[str, Any]) -> None:
    """Assert that a citation has the correct format."""
    assert "index" in citation
    assert "chunk_id" in citation
    assert "document_id" in citation
    assert "document_title" in citation
    assert "text" in citation
    assert "relevance_score" in citation
    assert "highlight_color" in citation


def assert_rag_response_format(response: Dict[str, Any]) -> None:
    """Assert that a RAG response has the correct format."""
    assert "query_id" in response
    assert "query" in response
    assert "response" in response
    assert "citations" in response
    assert "model_used" in response
    assert "total_latency_ms" in response
