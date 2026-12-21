"""
Tests for mock cross-encoder reranker.
"""

import pytest

from app.business.search.reranking.cross_encoder import MockCrossEncoderReranker
from app.business.search.reranking.base import RerankerResult


class TestMockCrossEncoderReranker:
    """Tests for MockCrossEncoderReranker."""

    @pytest.fixture
    def reranker(self):
        """Create a mock reranker."""
        return MockCrossEncoderReranker()

    @pytest.fixture
    def sample_results(self):
        """Create sample results for reranking."""
        return [
            {
                "chunk_id": "chunk1",
                "document_id": "doc1",
                "content": "How to configure authentication in the system",
                "score": 0.8,
                "metadata": {},
            },
            {
                "chunk_id": "chunk2",
                "document_id": "doc2",
                "content": "Database connection configuration guide",
                "score": 0.7,
                "metadata": {},
            },
            {
                "chunk_id": "chunk3",
                "document_id": "doc3",
                "content": "User authentication with OAuth2",
                "score": 0.6,
                "metadata": {},
            },
        ]

    @pytest.mark.asyncio
    async def test_rerank_returns_results(self, reranker, sample_results):
        """Test that rerank returns results."""
        results = await reranker.rerank(
            query="authentication configuration",
            results=sample_results,
            top_n=10,
        )

        assert len(results) > 0
        assert all(isinstance(r, RerankerResult) for r in results)

    @pytest.mark.asyncio
    async def test_rerank_respects_top_n(self, reranker, sample_results):
        """Test that rerank respects top_n limit."""
        results = await reranker.rerank(
            query="test",
            results=sample_results,
            top_n=2,
        )

        assert len(results) <= 2

    @pytest.mark.asyncio
    async def test_rerank_updates_scores(self, reranker, sample_results):
        """Test that rerank updates scores."""
        results = await reranker.rerank(
            query="authentication",
            results=sample_results,
        )

        for result in results:
            assert result.rerank_score >= 0
            assert result.original_score >= 0

    @pytest.mark.asyncio
    async def test_rerank_tracks_rank_changes(self, reranker, sample_results):
        """Test that rerank tracks rank changes."""
        results = await reranker.rerank(
            query="authentication",
            results=sample_results,
        )

        for i, result in enumerate(results):
            assert result.new_rank == i
            assert result.original_rank >= 0

    @pytest.mark.asyncio
    async def test_rerank_empty_results(self, reranker):
        """Test reranking empty results."""
        results = await reranker.rerank(
            query="test",
            results=[],
        )

        assert results == []

    @pytest.mark.asyncio
    async def test_score_pair(self, reranker):
        """Test scoring a single pair."""
        score = await reranker.score_pair(
            query="authentication configuration",
            document="How to configure authentication in the system",
        )

        assert 0 <= score <= 1

    @pytest.mark.asyncio
    async def test_health_check(self, reranker):
        """Test health check."""
        healthy = await reranker.health_check()
        assert healthy is True

    def test_reranker_type(self, reranker):
        """Test reranker type property."""
        assert reranker.reranker_type == "mock_cross_encoder"

    @pytest.mark.asyncio
    async def test_rerank_favors_matching_content(self, reranker):
        """Test that content matching query gets higher scores."""
        results = [
            {
                "chunk_id": "good_match",
                "document_id": "doc1",
                "content": "authentication configuration guide",
                "score": 0.5,
                "metadata": {},
            },
            {
                "chunk_id": "bad_match",
                "document_id": "doc2",
                "content": "completely unrelated content about cooking",
                "score": 0.9,
                "metadata": {},
            },
        ]

        reranked = await reranker.rerank(
            query="authentication configuration",
            results=results,
        )

        # Good match should be ranked higher despite lower original score
        good = next(r for r in reranked if r.chunk_id == "good_match")
        bad = next(r for r in reranked if r.chunk_id == "bad_match")

        assert good.rerank_score > bad.rerank_score
