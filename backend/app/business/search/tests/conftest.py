"""
Pytest fixtures for Search module tests.

Provides fixtures for:
- Database sessions
- Mock services
- Test data factories
"""

import pytest
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import StaticPool

from app.platform.database.connection import Base
from app.business.search.models import SearchHistory, SavedSearch


# Import real models for foreign key references
# These are imported to ensure the tables exist in the SQLAlchemy metadata
from app.identity.users.models import User  # noqa: F401
from app.identity.tenants.models import Organization  # noqa: F401


from app.business.search.repository import (
    SearchHistoryRepository,
    SavedSearchRepository,
)
from app.business.search.service import SearchService
from app.business.search.engines.base import (
    ISearchEngine,
    SearchEngineResult,
    SearchEngineMetrics,
    IEmbeddingService,
)
from app.business.search.engines.bm25 import BM25Index, BM25SearchEngine
from app.business.search.engines.semantic import SemanticSearchEngine
from app.business.search.engines.hybrid import HybridSearchEngine
from app.business.search.engines.factory import SearchEngineFactory
from app.business.search.reranking.base import IReranker, RerankerResult
from app.business.search.reranking.cross_encoder import MockCrossEncoderReranker
from app.business.search.reranking.cohere import MockCohereReranker
from app.business.search.reranking.factory import RerankerFactory
from app.business.search.schemas import (
    SearchRequest,
    SearchFilters,
    SavedSearchCreate,
    SearchType,
)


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
    Session = sessionmaker(bind=db_engine)
    session = Session()
    yield session
    session.rollback()
    session.close()


# ============================================================================
# Repository Fixtures
# ============================================================================


@pytest.fixture
def history_repo(db_session) -> SearchHistoryRepository:
    """Create a search history repository."""
    return SearchHistoryRepository(db_session)


@pytest.fixture
def saved_search_repo(db_session) -> SavedSearchRepository:
    """Create a saved search repository."""
    return SavedSearchRepository(db_session)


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
        # Generate embedding from hash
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
# Mock Vector Store
# ============================================================================


class MockVectorStore:
    """Mock vector store for testing."""

    def __init__(self):
        self._vectors: Dict[str, Dict[str, Any]] = {}

    async def upsert(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        contents: List[str],
        metadatas: List[Dict[str, Any]],
    ) -> None:
        """Insert or update vectors."""
        for id_, embedding, content, metadata in zip(ids, embeddings, contents, metadatas):
            self._vectors[id_] = {
                "id": id_,
                "embedding": embedding,
                "content": content,
                "metadata": metadata,
            }

    async def search(
        self,
        embedding: List[float],
        top_k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
        include_metadata: bool = True,
    ) -> List[Dict[str, Any]]:
        """Search for similar vectors."""
        results = []
        for id_, data in self._vectors.items():
            # Simple cosine similarity approximation
            if filter:
                metadata = data.get("metadata", {})
                if not self._matches_filter(metadata, filter):
                    continue

            # Calculate score (simplified)
            score = self._calculate_similarity(embedding, data["embedding"])
            results.append({
                "id": id_,
                "score": score,
                "content": data["content"],
                "metadata": data["metadata"] if include_metadata else {},
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    async def get(self, ids: List[str]) -> List[Dict[str, Any]]:
        """Get vectors by IDs."""
        return [self._vectors[id_] for id_ in ids if id_ in self._vectors]

    async def delete(self, ids: List[str]) -> None:
        """Delete vectors by IDs."""
        for id_ in ids:
            self._vectors.pop(id_, None)

    async def health_check(self) -> bool:
        """Check health."""
        return True

    def _matches_filter(self, metadata: Dict[str, Any], filter: Dict[str, Any]) -> bool:
        """Check if metadata matches filter."""
        for key, value in filter.items():
            if key not in metadata:
                if isinstance(value, dict) and "$in" in value:
                    return False
                return False
            if isinstance(value, dict):
                if "$in" in value and metadata[key] not in value["$in"]:
                    return False
            elif metadata[key] != value:
                return False
        return True

    def _calculate_similarity(self, a: List[float], b: List[float]) -> float:
        """Calculate cosine similarity."""
        if len(a) != len(b):
            return 0.0
        dot_product = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return (dot_product / (norm_a * norm_b) + 1) / 2  # Normalize to 0-1


@pytest.fixture
def mock_vector_store() -> MockVectorStore:
    """Create a mock vector store."""
    return MockVectorStore()


# ============================================================================
# Search Engine Fixtures
# ============================================================================


@pytest.fixture
def bm25_index() -> BM25Index:
    """Create a BM25 index with test data."""
    index = BM25Index()
    # Add some test documents
    test_docs = [
        ("chunk1", "How to configure authentication in the system", "org1", {
            "document_id": "doc1",
            "document_title": "Auth Guide",
            "document_type": "pdf",
        }),
        ("chunk2", "User authentication with OAuth2 and JWT tokens", "org1", {
            "document_id": "doc1",
            "document_title": "Auth Guide",
            "document_type": "pdf",
        }),
        ("chunk3", "Database configuration and connection pooling", "org1", {
            "document_id": "doc2",
            "document_title": "DB Guide",
            "document_type": "md",
        }),
        ("chunk4", "API rate limiting configuration", "org1", {
            "document_id": "doc3",
            "document_title": "API Guide",
            "document_type": "txt",
        }),
    ]
    for chunk_id, content, org_id, metadata in test_docs:
        index.add_document(chunk_id, content, org_id, metadata)
    return index


@pytest.fixture
def bm25_engine(bm25_index) -> BM25SearchEngine:
    """Create a BM25 search engine."""
    return BM25SearchEngine(bm25_index=bm25_index)


@pytest.fixture
def semantic_engine(mock_vector_store, mock_embedding_service) -> SemanticSearchEngine:
    """Create a semantic search engine."""
    return SemanticSearchEngine(
        vector_store=mock_vector_store,
        embedding_service=mock_embedding_service,
    )


@pytest.fixture
def hybrid_engine(semantic_engine, bm25_engine) -> HybridSearchEngine:
    """Create a hybrid search engine."""
    return HybridSearchEngine(
        semantic_engine=semantic_engine,
        bm25_engine=bm25_engine,
    )


# ============================================================================
# Reranker Fixtures
# ============================================================================


@pytest.fixture
def mock_cross_encoder_reranker() -> MockCrossEncoderReranker:
    """Create a mock cross-encoder reranker."""
    return MockCrossEncoderReranker()


@pytest.fixture
def mock_cohere_reranker() -> MockCohereReranker:
    """Create a mock Cohere reranker."""
    return MockCohereReranker()


# ============================================================================
# Factory Fixtures
# ============================================================================


@pytest.fixture
def search_engine_factory(
    mock_vector_store,
    mock_embedding_service,
) -> SearchEngineFactory:
    """Create a configured search engine factory."""
    factory = SearchEngineFactory()
    factory.reset()
    factory.configure(
        vector_store=mock_vector_store,
        embedding_service=mock_embedding_service,
    )
    return factory


@pytest.fixture
def reranker_factory() -> RerankerFactory:
    """Create a reranker factory."""
    factory = RerankerFactory()
    factory.reset()
    return factory


# ============================================================================
# Service Fixtures
# ============================================================================


@pytest.fixture
def search_service(
    history_repo,
    saved_search_repo,
    search_engine_factory,
    reranker_factory,
) -> SearchService:
    """Create a search service with mocked dependencies."""
    return SearchService(
        history_repo=history_repo,
        saved_search_repo=saved_search_repo,
        engine_factory=search_engine_factory,
        reranker_factory=reranker_factory,
        cache_enabled=False,  # Disable caching for tests
    )


# ============================================================================
# Test Data Factories
# ============================================================================


@pytest.fixture
def sample_search_history(db_session, history_repo) -> List[SearchHistory]:
    """Create sample search history records."""
    histories = []
    for i in range(5):
        history = history_repo.create(
            org_id="org1",
            user_id="user1",
            query=f"test query {i}",
            search_type="hybrid",
            result_count=10 - i,
            top_document_ids=[f"doc{j}" for j in range(3)],
            latency_ms=100 + i * 10,
        )
        histories.append(history)
    db_session.commit()
    return histories


@pytest.fixture
def sample_saved_search(db_session, saved_search_repo) -> SavedSearch:
    """Create a sample saved search."""
    data = SavedSearchCreate(
        name="Test Saved Search",
        description="A test saved search",
        query_template="How to {action} in {component}?",
        search_type=SearchType.HYBRID,
        top_k=10,
        rerank_enabled=True,
    )
    saved = saved_search_repo.create(
        org_id="org1",
        user_id="user1",
        data=data,
    )
    db_session.commit()
    return saved


# ============================================================================
# Request Fixtures
# ============================================================================


@pytest.fixture
def search_request() -> SearchRequest:
    """Create a sample search request."""
    return SearchRequest(
        query="How to configure authentication?",
        search_type=SearchType.HYBRID,
        top_k=10,
        rerank=True,
    )


@pytest.fixture
def search_request_with_filters() -> SearchRequest:
    """Create a search request with filters."""
    return SearchRequest(
        query="database configuration",
        search_type=SearchType.HYBRID,
        top_k=5,
        rerank=True,
        filters=SearchFilters(
            file_types=["pdf", "md"],
            tags=["important"],
        ),
    )


# ============================================================================
# Mock Event Bus
# ============================================================================


@pytest.fixture
def mock_event_bus():
    """Mock the event bus for testing."""
    with patch("app.business.search.service.publish_event") as mock:
        yield mock


# ============================================================================
# Mock Cache
# ============================================================================


@pytest.fixture
def mock_cache():
    """Mock the cache for testing."""
    cache = AsyncMock()
    cache.get.return_value = None
    cache.set.return_value = True

    with patch("app.business.search.service.get_cache", return_value=cache):
        yield cache
