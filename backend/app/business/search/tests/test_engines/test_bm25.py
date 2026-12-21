"""
Tests for BM25 search engine.
"""

import pytest

from app.business.search.engines.bm25 import BM25Index, BM25SearchEngine


class TestBM25Index:
    """Tests for BM25Index."""

    def test_add_document(self):
        """Test adding a document to the index."""
        index = BM25Index()
        index.add_document(
            chunk_id="chunk1",
            content="How to configure authentication",
            org_id="org1",
            metadata={"document_id": "doc1"},
        )

        assert index.get_document_count() == 1
        assert index.get_document_count("org1") == 1

    def test_add_multiple_documents(self):
        """Test adding multiple documents."""
        index = BM25Index()

        for i in range(5):
            index.add_document(
                chunk_id=f"chunk{i}",
                content=f"Document content {i}",
                org_id="org1",
                metadata={"document_id": f"doc{i}"},
            )

        assert index.get_document_count() == 5

    def test_remove_document(self):
        """Test removing a document."""
        index = BM25Index()
        index.add_document(
            chunk_id="chunk1",
            content="Test content",
            org_id="org1",
            metadata={},
        )

        assert index.get_document_count() == 1

        success = index.remove_document("chunk1")
        assert success is True
        assert index.get_document_count() == 0

    def test_remove_nonexistent_document(self):
        """Test removing a document that doesn't exist."""
        index = BM25Index()
        success = index.remove_document("nonexistent")
        assert success is False

    def test_search_basic(self):
        """Test basic search functionality."""
        index = BM25Index()

        index.add_document(
            chunk_id="chunk1",
            content="How to configure authentication in the system",
            org_id="org1",
            metadata={"document_id": "doc1"},
        )
        index.add_document(
            chunk_id="chunk2",
            content="Database configuration and setup guide",
            org_id="org1",
            metadata={"document_id": "doc2"},
        )

        results = index.search(
            query="configure authentication",
            org_id="org1",
            top_k=10,
        )

        assert len(results) > 0
        # First result should be chunk1 (better match)
        assert results[0][0] == "chunk1"

    def test_search_with_document_filter(self):
        """Test search with document ID filter."""
        index = BM25Index()

        index.add_document(
            chunk_id="chunk1",
            content="Configure authentication",
            org_id="org1",
            metadata={"document_id": "doc1"},
        )
        index.add_document(
            chunk_id="chunk2",
            content="Configure authentication",
            org_id="org1",
            metadata={"document_id": "doc2"},
        )

        results = index.search(
            query="configure",
            org_id="org1",
            document_ids=["doc1"],
        )

        assert len(results) == 1
        assert results[0][0] == "chunk1"

    def test_search_respects_org_scope(self):
        """Test that search respects organization scope."""
        index = BM25Index()

        index.add_document(
            chunk_id="chunk1",
            content="Test content",
            org_id="org1",
            metadata={},
        )
        index.add_document(
            chunk_id="chunk2",
            content="Test content",
            org_id="org2",
            metadata={},
        )

        results = index.search(
            query="test",
            org_id="org1",
        )

        assert len(results) == 1
        assert results[0][0] == "chunk1"

    def test_search_with_min_score(self):
        """Test search with minimum score threshold."""
        index = BM25Index()

        index.add_document(
            chunk_id="chunk1",
            content="Configure authentication system",
            org_id="org1",
            metadata={},
        )
        index.add_document(
            chunk_id="chunk2",
            content="Unrelated document about cooking",
            org_id="org1",
            metadata={},
        )

        # With high min_score, should only get good matches
        results = index.search(
            query="configure authentication",
            org_id="org1",
            min_score=0.5,
        )

        assert len(results) <= 1  # Only chunk1 should match well

    def test_tokenize_removes_stopwords(self):
        """Test that tokenization removes stopwords."""
        index = BM25Index()
        tokens = index._tokenize("The quick brown fox")

        assert "the" not in tokens
        assert "quick" in tokens
        assert "brown" in tokens
        assert "fox" in tokens


class TestBM25SearchEngine:
    """Tests for BM25SearchEngine."""

    @pytest.mark.asyncio
    async def test_search(self, bm25_engine):
        """Test basic search."""
        results, metrics = await bm25_engine.search(
            query="authentication",
            org_id="org1",
            top_k=10,
        )

        assert len(results) > 0
        assert metrics.latency_ms >= 0

    @pytest.mark.asyncio
    async def test_search_returns_highlights(self, bm25_engine):
        """Test that search returns highlights."""
        results, metrics = await bm25_engine.search(
            query="authentication",
            org_id="org1",
        )

        if results:
            assert results[0].highlights is not None or results[0].content is not None

    @pytest.mark.asyncio
    async def test_search_by_embedding_not_supported(self, bm25_engine):
        """Test that embedding search returns empty results."""
        results, metrics = await bm25_engine.search_by_embedding(
            embedding=[0.1] * 384,
            org_id="org1",
        )

        assert len(results) == 0

    @pytest.mark.asyncio
    async def test_get_similar(self, bm25_engine):
        """Test finding similar chunks."""
        results, metrics = await bm25_engine.get_similar(
            chunk_id="chunk1",
            org_id="org1",
            top_k=5,
        )

        # Should find similar chunks (excluding source)
        assert all(r.chunk_id != "chunk1" for r in results)

    @pytest.mark.asyncio
    async def test_health_check(self, bm25_engine):
        """Test health check."""
        healthy = await bm25_engine.health_check()
        assert healthy is True

    def test_add_document(self, bm25_engine):
        """Test adding a document."""
        bm25_engine.add_document(
            chunk_id="new_chunk",
            content="New document content",
            org_id="org1",
            metadata={"document_id": "new_doc"},
        )

        # Verify it was added by searching
        import asyncio
        results, _ = asyncio.get_event_loop().run_until_complete(
            bm25_engine.search("new document", "org1")
        )
        assert any(r.chunk_id == "new_chunk" for r in results)

    def test_remove_document(self, bm25_engine):
        """Test removing a document."""
        bm25_engine.add_document(
            chunk_id="temp_chunk",
            content="Temporary content",
            org_id="org1",
            metadata={},
        )

        success = bm25_engine.remove_document("temp_chunk")
        assert success is True
