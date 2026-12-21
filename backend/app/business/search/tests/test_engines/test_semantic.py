"""
Tests for semantic search engine.
"""

import pytest
from unittest.mock import AsyncMock, patch

from app.business.search.engines.semantic import SemanticSearchEngine
from app.business.search.exceptions import EmbeddingError, VectorStoreError


class TestSemanticSearchEngine:
    """Tests for SemanticSearchEngine."""

    @pytest.fixture
    def populated_vector_store(self, mock_vector_store, mock_embedding_service):
        """Create a vector store with test data."""
        import asyncio

        async def populate():
            # Add test vectors
            texts = [
                "How to configure authentication in the system",
                "User authentication with OAuth2 and JWT tokens",
                "Database configuration and connection pooling",
                "API rate limiting configuration",
            ]
            embeddings = await mock_embedding_service.embed_batch(texts)

            await mock_vector_store.upsert(
                ids=["chunk1", "chunk2", "chunk3", "chunk4"],
                embeddings=embeddings,
                contents=texts,
                metadatas=[
                    {"document_id": "doc1", "document_title": "Auth Guide", "document_type": "pdf", "org_id": "org1", "chunk_index": 0},
                    {"document_id": "doc1", "document_title": "Auth Guide", "document_type": "pdf", "org_id": "org1", "chunk_index": 1},
                    {"document_id": "doc2", "document_title": "DB Guide", "document_type": "md", "org_id": "org1", "chunk_index": 0},
                    {"document_id": "doc3", "document_title": "API Guide", "document_type": "txt", "org_id": "org1", "chunk_index": 0},
                ],
            )

        asyncio.get_event_loop().run_until_complete(populate())
        return mock_vector_store

    @pytest.fixture
    def engine(self, populated_vector_store, mock_embedding_service):
        """Create a semantic search engine with populated data."""
        return SemanticSearchEngine(
            vector_store=populated_vector_store,
            embedding_service=mock_embedding_service,
        )

    @pytest.mark.asyncio
    async def test_search(self, engine):
        """Test basic search."""
        results, metrics = await engine.search(
            query="authentication",
            org_id="org1",
            top_k=10,
        )

        assert len(results) > 0
        assert metrics.latency_ms >= 0
        assert metrics.embedding_latency_ms is not None

    @pytest.mark.asyncio
    async def test_search_returns_scores(self, engine):
        """Test that search returns relevance scores."""
        results, metrics = await engine.search(
            query="authentication",
            org_id="org1",
        )

        if results:
            assert results[0].score >= 0
            assert results[0].score <= 1

    @pytest.mark.asyncio
    async def test_search_with_document_filter(self, engine):
        """Test search with document ID filter."""
        results, metrics = await engine.search(
            query="configuration",
            org_id="org1",
            document_ids=["doc1"],
        )

        # All results should be from doc1
        for result in results:
            assert result.document_id == "doc1"

    @pytest.mark.asyncio
    async def test_search_with_min_score(self, engine):
        """Test search with minimum score threshold."""
        results, metrics = await engine.search(
            query="authentication",
            org_id="org1",
            min_score=0.5,
        )

        # All results should have score >= 0.5
        for result in results:
            assert result.score >= 0.5

    @pytest.mark.asyncio
    async def test_search_by_embedding(self, engine, mock_embedding_service):
        """Test search using pre-computed embedding."""
        embedding = await mock_embedding_service.embed("authentication")

        results, metrics = await engine.search_by_embedding(
            embedding=embedding,
            org_id="org1",
            top_k=5,
        )

        assert len(results) <= 5
        # Should not have embedding latency since we provided embedding
        assert metrics.embedding_latency_ms is None

    @pytest.mark.asyncio
    async def test_get_similar(self, engine):
        """Test finding similar chunks."""
        results, metrics = await engine.get_similar(
            chunk_id="chunk1",
            org_id="org1",
            top_k=5,
        )

        # Should not include the source chunk
        assert all(r.chunk_id != "chunk1" for r in results)

    @pytest.mark.asyncio
    async def test_get_similar_exclude_same_document(self, engine):
        """Test excluding same document from similar results."""
        results, metrics = await engine.get_similar(
            chunk_id="chunk1",
            org_id="org1",
            top_k=5,
            exclude_same_document=True,
        )

        # Should not include chunks from same document (doc1)
        for result in results:
            assert result.document_id != "doc1"

    @pytest.mark.asyncio
    async def test_get_similar_include_same_document(self, engine):
        """Test including same document in similar results."""
        results, metrics = await engine.get_similar(
            chunk_id="chunk1",
            org_id="org1",
            top_k=5,
            exclude_same_document=False,
        )

        # May include chunks from same document
        # chunk2 is also from doc1 and might be in results

    @pytest.mark.asyncio
    async def test_health_check(self, engine):
        """Test health check."""
        healthy = await engine.health_check()
        assert healthy is True

    @pytest.mark.asyncio
    async def test_embedding_error_handling(self, mock_vector_store):
        """Test handling of embedding generation errors."""
        # Create engine with failing embedding service
        failing_service = AsyncMock()
        failing_service.embed.side_effect = Exception("Embedding failed")

        engine = SemanticSearchEngine(
            vector_store=mock_vector_store,
            embedding_service=failing_service,
        )

        with pytest.raises(EmbeddingError):
            await engine.search("test", "org1")

    @pytest.mark.asyncio
    async def test_vector_store_error_handling(self, mock_embedding_service):
        """Test handling of vector store errors."""
        # Create engine with failing vector store
        failing_store = AsyncMock()
        failing_store.search.side_effect = Exception("Vector store error")

        engine = SemanticSearchEngine(
            vector_store=failing_store,
            embedding_service=mock_embedding_service,
        )

        with pytest.raises(VectorStoreError):
            await engine.search("test", "org1")

    def test_engine_type(self, engine):
        """Test engine type property."""
        assert engine.engine_type == "semantic"
