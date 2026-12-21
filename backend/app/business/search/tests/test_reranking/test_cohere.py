"""
Tests for Cohere reranker.
"""

import pytest

from app.business.search.reranking.cohere import (
    CohereReranker,
    MockCohereReranker,
)
from app.business.search.reranking.base import RerankerResult


class TestMockCohereReranker:
    """Tests for MockCohereReranker."""

    @pytest.fixture
    def reranker(self):
        """Create a mock Cohere reranker."""
        return MockCohereReranker()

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
            query="authentication",
            results=sample_results,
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
    async def test_rerank_scores_in_range(self, reranker, sample_results):
        """Test that scores are in 0-1 range (Cohere style)."""
        results = await reranker.rerank(
            query="authentication",
            results=sample_results,
        )

        for result in results:
            assert 0 <= result.rerank_score <= 1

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
            query="authentication",
            document="How to configure authentication",
        )

        assert 0 <= score <= 1

    @pytest.mark.asyncio
    async def test_health_check(self, reranker):
        """Test health check."""
        healthy = await reranker.health_check()
        assert healthy is True

    def test_reranker_type(self, reranker):
        """Test reranker type property."""
        assert reranker.reranker_type == "mock_cohere"


class TestCohereReranker:
    """Tests for CohereReranker (without actual API calls)."""

    def test_initialization_without_api_key(self):
        """Test initialization without API key."""
        reranker = CohereReranker(api_key=None)
        assert reranker._api_key is None
        assert reranker._initialized is False

    def test_reranker_type(self):
        """Test reranker type property."""
        reranker = CohereReranker()
        assert reranker.reranker_type == "cohere"

    def test_default_model(self):
        """Test default model name."""
        reranker = CohereReranker()
        assert reranker._model == CohereReranker.RERANK_ENGLISH_V3

    def test_custom_model(self):
        """Test custom model selection."""
        reranker = CohereReranker(model=CohereReranker.RERANK_MULTILINGUAL_V3)
        assert reranker._model == CohereReranker.RERANK_MULTILINGUAL_V3
