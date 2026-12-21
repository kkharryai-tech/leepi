"""
Tests for vector store module.
"""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock

# Check if qdrant_client is available
try:
    import qdrant_client
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False


class TestSearchResult:
    """Tests for SearchResult class."""

    def test_result_creation(self):
        """Test creating a search result."""
        from app.platform.vector.protocol import SearchResult

        result = SearchResult(
            id="doc1",
            score=0.95,
            content="Test content",
            metadata={"source": "test"},
        )

        assert result.id == "doc1"
        assert result.score == 0.95
        assert result.content == "Test content"
        assert result.metadata["source"] == "test"

    def test_to_dict(self):
        """Test converting result to dict."""
        from app.platform.vector.protocol import SearchResult

        result = SearchResult(
            id="doc1",
            score=0.95,
            content="Test content",
        )

        data = result.to_dict()

        assert data["id"] == "doc1"
        assert data["score"] == 0.95
        assert data["content"] == "Test content"


@pytest.mark.skipif(not QDRANT_AVAILABLE, reason="qdrant_client not installed")
class TestQdrantVectorStore:
    """Tests for QdrantVectorStore."""

    @pytest.fixture
    def store(self):
        """Create a Qdrant store instance."""
        from app.platform.vector.qdrant import QdrantVectorStore

        return QdrantVectorStore(
            url="http://localhost:6333",
            api_key="test-key",
            collection="test_collection",
            vector_size=1536,
        )

    @pytest.mark.asyncio
    async def test_upsert(self, store):
        """Test upserting vectors."""
        mock_client = AsyncMock()
        mock_client.get_collections = AsyncMock(
            return_value=MagicMock(collections=[MagicMock(name="test_collection")])
        )
        mock_client.upsert = AsyncMock()

        with patch.object(store, "_get_client", return_value=mock_client):
            await store.upsert(
                ids=["1", "2"],
                embeddings=[[0.1] * 1536, [0.2] * 1536],
                contents=["Content 1", "Content 2"],
            )

            mock_client.upsert.assert_called_once()

    @pytest.mark.asyncio
    async def test_search(self, store):
        """Test searching vectors."""
        from qdrant_client.models import ScoredPoint

        mock_client = AsyncMock()
        mock_client.get_collections = AsyncMock(
            return_value=MagicMock(collections=[MagicMock(name="test_collection")])
        )
        mock_client.search = AsyncMock(
            return_value=[
                ScoredPoint(
                    id="1",
                    score=0.95,
                    payload={"content": "Test content"},
                    version=1,
                )
            ]
        )

        with patch.object(store, "_get_client", return_value=mock_client):
            results = await store.search(
                query_embedding=[0.1] * 1536,
                top_k=5,
            )

            assert len(results) == 1
            assert results[0].id == "1"
            assert results[0].score == 0.95

    @pytest.mark.asyncio
    async def test_health_check(self, store):
        """Test health check."""
        mock_client = AsyncMock()
        mock_client.get_collections = AsyncMock(
            return_value=MagicMock(collections=[])
        )

        with patch.object(store, "_get_client", return_value=mock_client):
            result = await store.health_check()
            assert result is True


@pytest.mark.skipif(not QDRANT_AVAILABLE, reason="qdrant_client not installed")
class TestVectorFactory:
    """Tests for vector store factory."""

    def test_get_qdrant_store(self):
        """Test getting Qdrant store."""
        from app.platform.vector.factory import get_vector_store
        from app.platform.vector.qdrant import QdrantVectorStore

        store = get_vector_store(provider="qdrant")

        assert isinstance(store, QdrantVectorStore)

    def test_get_pinecone_store(self):
        """Test getting Pinecone store."""
        from app.platform.vector.factory import get_vector_store
        from app.platform.vector.pinecone import PineconeVectorStore

        store = get_vector_store(provider="pinecone")

        assert isinstance(store, PineconeVectorStore)

    def test_invalid_provider(self):
        """Test getting invalid provider."""
        from app.platform.vector.factory import get_vector_store

        with pytest.raises(ValueError, match="Unknown vector store provider"):
            get_vector_store(provider="invalid")
