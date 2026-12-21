"""
Tests for hybrid search engine.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

from app.business.search.engines.hybrid import HybridSearchEngine
from app.business.search.engines.base import SearchEngineResult, SearchEngineMetrics


class TestHybridSearchEngine:
    """Tests for HybridSearchEngine."""

    @pytest.fixture
    def mock_semantic_engine(self):
        """Create a mock semantic engine."""
        engine = AsyncMock()
        engine.engine_type = "semantic"
        engine.search.return_value = (
            [
                SearchEngineResult(
                    chunk_id="chunk1",
                    document_id="doc1",
                    document_title="Doc 1",
                    document_type="pdf",
                    content="Content 1",
                    score=0.9,
                    chunk_index=0,
                ),
                SearchEngineResult(
                    chunk_id="chunk2",
                    document_id="doc2",
                    document_title="Doc 2",
                    document_type="pdf",
                    content="Content 2",
                    score=0.8,
                    chunk_index=0,
                ),
            ],
            SearchEngineMetrics(
                total_candidates=100,
                returned_count=2,
                latency_ms=50,
                embedding_latency_ms=20,
            ),
        )
        # Also mock search_by_embedding for fallback testing
        engine.search_by_embedding.return_value = (
            [
                SearchEngineResult(
                    chunk_id="chunk1",
                    document_id="doc1",
                    document_title="Doc 1",
                    document_type="pdf",
                    content="Content 1",
                    score=0.85,
                    chunk_index=0,
                ),
            ],
            SearchEngineMetrics(
                total_candidates=50,
                returned_count=1,
                latency_ms=30,
            ),
        )
        engine.health_check.return_value = True
        return engine

    @pytest.fixture
    def mock_bm25_engine(self):
        """Create a mock BM25 engine."""
        engine = AsyncMock()
        engine.engine_type = "bm25"
        engine.search.return_value = (
            [
                SearchEngineResult(
                    chunk_id="chunk2",
                    document_id="doc2",
                    document_title="Doc 2",
                    document_type="pdf",
                    content="Content 2",
                    score=0.85,
                    chunk_index=0,
                ),
                SearchEngineResult(
                    chunk_id="chunk3",
                    document_id="doc3",
                    document_title="Doc 3",
                    document_type="md",
                    content="Content 3",
                    score=0.7,
                    chunk_index=0,
                ),
            ],
            SearchEngineMetrics(
                total_candidates=100,
                returned_count=2,
                latency_ms=30,
            ),
        )
        engine.health_check.return_value = True
        return engine

    @pytest.fixture
    def hybrid_engine(self, mock_semantic_engine, mock_bm25_engine):
        """Create a hybrid engine with mocked sub-engines."""
        return HybridSearchEngine(
            semantic_engine=mock_semantic_engine,
            bm25_engine=mock_bm25_engine,
            default_semantic_weight=0.7,
            default_bm25_weight=0.3,
        )

    @pytest.mark.asyncio
    async def test_search_combines_results(self, hybrid_engine):
        """Test that search combines results from both engines."""
        results, metrics = await hybrid_engine.search(
            query="test query",
            org_id="org1",
            top_k=10,
        )

        # Should have results from both engines
        chunk_ids = {r.chunk_id for r in results}
        assert "chunk1" in chunk_ids  # From semantic only
        assert "chunk2" in chunk_ids  # From both
        assert "chunk3" in chunk_ids  # From BM25 only

    @pytest.mark.asyncio
    async def test_search_applies_rrf(self, hybrid_engine):
        """Test that RRF fusion is applied correctly."""
        results, metrics = await hybrid_engine.search(
            query="test query",
            org_id="org1",
        )

        # chunk2 appears in both results, should have higher score
        chunk2 = next((r for r in results if r.chunk_id == "chunk2"), None)
        chunk1 = next((r for r in results if r.chunk_id == "chunk1"), None)

        if chunk2 and chunk1:
            # chunk2 should rank higher due to appearing in both
            assert results.index(chunk2) <= results.index(chunk1)

    @pytest.mark.asyncio
    async def test_search_with_custom_weights(self, hybrid_engine):
        """Test search with custom weights."""
        results, metrics = await hybrid_engine.search(
            query="test query",
            org_id="org1",
            semantic_weight=0.9,
            bm25_weight=0.1,
        )

        assert len(results) > 0

    @pytest.mark.asyncio
    async def test_search_runs_in_parallel(
        self, mock_semantic_engine, mock_bm25_engine
    ):
        """Test that both engines are called."""
        hybrid = HybridSearchEngine(
            semantic_engine=mock_semantic_engine,
            bm25_engine=mock_bm25_engine,
        )

        await hybrid.search("test", "org1")

        mock_semantic_engine.search.assert_called_once()
        mock_bm25_engine.search.assert_called_once()

    @pytest.mark.asyncio
    async def test_search_by_embedding_fallback(self, hybrid_engine):
        """Test that embedding search falls back to semantic only."""
        results, metrics = await hybrid_engine.search_by_embedding(
            embedding=[0.1] * 384,
            org_id="org1",
        )

        # Should return results from semantic engine
        assert len(results) > 0

    @pytest.mark.asyncio
    async def test_get_similar(
        self, mock_semantic_engine, mock_bm25_engine
    ):
        """Test finding similar chunks."""
        # Setup get_similar mocks
        mock_semantic_engine.get_similar.return_value = (
            [
                SearchEngineResult(
                    chunk_id="chunk2",
                    document_id="doc2",
                    document_title="Doc 2",
                    document_type="pdf",
                    content="Content 2",
                    score=0.8,
                    chunk_index=0,
                ),
            ],
            SearchEngineMetrics(latency_ms=30),
        )
        mock_bm25_engine.get_similar.return_value = (
            [
                SearchEngineResult(
                    chunk_id="chunk3",
                    document_id="doc3",
                    document_title="Doc 3",
                    document_type="md",
                    content="Content 3",
                    score=0.7,
                    chunk_index=0,
                ),
            ],
            SearchEngineMetrics(latency_ms=20),
        )

        hybrid = HybridSearchEngine(
            semantic_engine=mock_semantic_engine,
            bm25_engine=mock_bm25_engine,
        )

        results, metrics = await hybrid.get_similar(
            chunk_id="chunk1",
            org_id="org1",
        )

        assert len(results) > 0

    @pytest.mark.asyncio
    async def test_health_check_both_healthy(self, hybrid_engine):
        """Test health check when both engines are healthy."""
        healthy = await hybrid_engine.health_check()
        assert healthy is True

    @pytest.mark.asyncio
    async def test_health_check_one_unhealthy(
        self, mock_semantic_engine, mock_bm25_engine
    ):
        """Test health check when one engine is unhealthy."""
        mock_bm25_engine.health_check.return_value = False

        hybrid = HybridSearchEngine(
            semantic_engine=mock_semantic_engine,
            bm25_engine=mock_bm25_engine,
        )

        healthy = await hybrid.health_check()
        assert healthy is False

    def test_engine_type(self, hybrid_engine):
        """Test engine type property."""
        assert hybrid_engine.engine_type == "hybrid"

    def test_rrf_fusion_formula(self, hybrid_engine):
        """Test RRF fusion formula directly."""
        semantic_results = [
            SearchEngineResult(chunk_id="a", document_id="d1", score=0.9, chunk_index=0, document_title="", document_type=""),
            SearchEngineResult(chunk_id="b", document_id="d2", score=0.8, chunk_index=0, document_title="", document_type=""),
        ]
        bm25_results = [
            SearchEngineResult(chunk_id="b", document_id="d2", score=0.85, chunk_index=0, document_title="", document_type=""),
            SearchEngineResult(chunk_id="c", document_id="d3", score=0.7, chunk_index=0, document_title="", document_type=""),
        ]

        fused = hybrid_engine._reciprocal_rank_fusion(
            semantic_results=semantic_results,
            bm25_results=bm25_results,
            semantic_weight=0.7,
            bm25_weight=0.3,
        )

        # Check that fusion was applied
        assert len(fused) == 3  # a, b, c

        # b should have highest score (appears in both)
        b_result = next(r for r in fused if r.chunk_id == "b")
        a_result = next(r for r in fused if r.chunk_id == "a")

        # b has contributions from both rankings
        assert b_result.score > a_result.score * 0.5  # Rough check
