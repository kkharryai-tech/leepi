"""Tests for Relevance Feedback integration in SearchService.

Verifies that SearchService runs a second Qdrant pass after reranking
when rag_relevance_feedback_enabled=True, merges results, and falls
back gracefully when disabled or on error.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.business.search.engines.base import SearchEngineResult
from app.platform.vector.protocol import SearchResult


def _make_engine_result(chunk_id: str, score: float, content: str = "text") -> SearchEngineResult:
    return SearchEngineResult(
        chunk_id=chunk_id,
        document_id="doc-1",
        document_title="Test Doc",
        document_type="pdf",
        content=content,
        page_number=1,
        chunk_index=0,
        score=score,
        metadata={"org_id": "org-1"},
    )


def _make_settings(**overrides):
    settings = MagicMock()
    settings.rag_relevance_feedback_enabled = overrides.get("enabled", False)
    settings.rag_relevance_feedback_positive_n = overrides.get("positive_n", 3)
    settings.rag_relevance_feedback_negative_n = overrides.get("negative_n", 3)
    settings.rag_relevance_feedback_limit = overrides.get("limit", 10)
    return settings


def _make_service_with_mocks(vector_store=None, embedding_service=None):
    """Create a SearchService with mocked vector store and embedding service."""
    from app.business.search.service import SearchService

    service = SearchService.__new__(SearchService)

    mock_factory = MagicMock()
    mock_factory._vector_store = vector_store or AsyncMock()
    mock_factory._embedding_service = embedding_service or AsyncMock(
        embed=AsyncMock(return_value=[0.1] * 1536)
    )
    service._engine_factory = mock_factory

    return service


class TestRelevanceFeedbackIntegration:

    @pytest.mark.asyncio
    async def test_feedback_disabled_skips_second_pass(self):
        """When feature flag is off, no second Qdrant call happens."""
        mock_vs = AsyncMock()
        mock_vs.search_with_relevance_feedback = AsyncMock()
        service = _make_service_with_mocks(vector_store=mock_vs)

        reranked = [
            _make_engine_result("chunk-1", 0.94),
            _make_engine_result("chunk-2", 0.88),
        ]

        result = await service._apply_relevance_feedback(
            reranked_results=reranked,
            query="how does photosynthesis work",
            original_filter={"org_id": "org-1"},
            settings=_make_settings(enabled=False),
        )

        assert result == reranked
        mock_vs.search_with_relevance_feedback.assert_not_called()

    @pytest.mark.asyncio
    async def test_feedback_enabled_runs_second_pass_and_merges(self):
        """When enabled, runs feedback query and merges new results."""
        feedback_results = [
            SearchResult(id="new-1", score=0.82, content="discovered", metadata={"org_id": "org-1"}),
            SearchResult(id="new-2", score=0.75, content="also found", metadata={"org_id": "org-1"}),
        ]

        mock_vs = AsyncMock()
        mock_vs.search_with_relevance_feedback = AsyncMock(return_value=feedback_results)
        service = _make_service_with_mocks(vector_store=mock_vs)

        reranked = [
            _make_engine_result("chunk-1", 0.94),
            _make_engine_result("chunk-2", 0.88),
            _make_engine_result("chunk-3", 0.05),
        ]

        result = await service._apply_relevance_feedback(
            reranked_results=reranked,
            query="how does photosynthesis work",
            original_filter={"org_id": "org-1"},
            settings=_make_settings(enabled=True, positive_n=2, negative_n=1),
        )

        # Original 3 + 2 new = 5
        assert len(result) == 5
        result_ids = [r.chunk_id for r in result]
        assert "new-1" in result_ids
        assert "new-2" in result_ids

    @pytest.mark.asyncio
    async def test_feedback_deduplicates_overlapping_results(self):
        """If feedback returns a chunk already in first pass, keep the higher score."""
        feedback_results = [
            SearchResult(id="chunk-1", score=0.70, content="text", metadata={}),
            SearchResult(id="new-1", score=0.82, content="new", metadata={}),
        ]

        mock_vs = AsyncMock()
        mock_vs.search_with_relevance_feedback = AsyncMock(return_value=feedback_results)
        service = _make_service_with_mocks(vector_store=mock_vs)

        reranked = [
            _make_engine_result("chunk-1", 0.94),
            _make_engine_result("chunk-2", 0.88),
        ]

        result = await service._apply_relevance_feedback(
            reranked_results=reranked,
            query="test query",
            original_filter=None,
            settings=_make_settings(enabled=True, positive_n=1, negative_n=1),
        )

        result_ids = [r.chunk_id for r in result]
        assert result_ids.count("chunk-1") == 1
        chunk1 = next(r for r in result if r.chunk_id == "chunk-1")
        assert chunk1.score == 0.94  # kept higher score from first pass

    @pytest.mark.asyncio
    async def test_feedback_passes_correct_positive_negative_split(self):
        """Top-N become positive, bottom-N become negative — all sent as feedback_items."""
        mock_vs = AsyncMock()
        mock_vs.search_with_relevance_feedback = AsyncMock(return_value=[])
        service = _make_service_with_mocks(vector_store=mock_vs)

        reranked = [
            _make_engine_result("best", 0.95),
            _make_engine_result("good", 0.85),
            _make_engine_result("ok", 0.60),
            _make_engine_result("bad", 0.15),
            _make_engine_result("worst", 0.05),
        ]

        await service._apply_relevance_feedback(
            reranked_results=reranked,
            query="test query",
            original_filter=None,
            settings=_make_settings(enabled=True, positive_n=2, negative_n=2),
        )

        call_kwargs = mock_vs.search_with_relevance_feedback.call_args[1]
        feedback_items = call_kwargs["feedback_items"]

        # Top-2 + bottom-2 = 4 items
        assert len(feedback_items) == 4
        scores = [item["score"] for item in feedback_items]
        assert 0.95 in scores
        assert 0.85 in scores
        assert 0.15 in scores
        assert 0.05 in scores

    @pytest.mark.asyncio
    async def test_feedback_fallback_on_error(self):
        """If feedback query fails, return original reranked results unchanged."""
        mock_vs = AsyncMock()
        mock_vs.search_with_relevance_feedback = AsyncMock(
            side_effect=Exception("Qdrant down")
        )
        service = _make_service_with_mocks(vector_store=mock_vs)

        reranked = [
            _make_engine_result("chunk-1", 0.94),
            _make_engine_result("chunk-2", 0.88),
        ]

        result = await service._apply_relevance_feedback(
            reranked_results=reranked,
            query="test query",
            original_filter=None,
            settings=_make_settings(enabled=True, positive_n=1, negative_n=1),
        )

        assert len(result) == 2
        assert result[0].chunk_id == "chunk-1"
