"""Tests for Qdrant v1.17 Relevance Feedback Query.

Unit tests for QdrantVectorStore.search_with_relevance_feedback().
Uses reranker scores as relevance signals for a second Qdrant pass
that finds chunks cosine similarity alone missed.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.platform.vector.protocol import SearchResult


def _make_scored_point(point_id: str, score: float, content: str = "chunk text"):
    """Build a mock ScoredPoint matching Qdrant query_points response."""
    point = MagicMock()
    point.id = point_id
    point.score = score
    point.payload = {
        "content": content,
        "metadata": {"org_id": "org-1", "document_id": "doc-1"},
    }
    return point


def _make_query_response(points):
    """Build a mock QueryResponse."""
    response = MagicMock()
    response.points = points
    return response


class TestSearchWithRelevanceFeedback:

    @pytest.mark.asyncio
    async def test_returns_search_results(self):
        """Basic call returns list of SearchResult from feedback query."""
        from app.platform.vector.qdrant import QdrantVectorStore

        store = QdrantVectorStore(
            url="http://localhost:6333", api_key="test", collection="documents"
        )

        mock_client = AsyncMock()
        mock_client.query_points = AsyncMock(
            return_value=_make_query_response([
                _make_scored_point("new-1", 0.82, "discovered chunk"),
                _make_scored_point("new-2", 0.75, "another chunk"),
            ])
        )
        store._client = mock_client

        results = await store.search_with_relevance_feedback(
            query_embedding=[0.1] * 1536,
            feedback_items=[
                {"point_id": "pos-1", "score": 0.94},
                {"point_id": "pos-2", "score": 0.91},
                {"point_id": "neg-1", "score": 0.05},
            ],
            top_k=10,
        )

        assert len(results) == 2
        assert isinstance(results[0], SearchResult)
        assert results[0].id == "new-1"
        assert results[0].score == 0.82
        assert results[0].content == "discovered chunk"

    @pytest.mark.asyncio
    async def test_excludes_already_retrieved_ids(self):
        """Points already in first-pass results are excluded via filter."""
        from app.platform.vector.qdrant import QdrantVectorStore

        store = QdrantVectorStore(
            url="http://localhost:6333", api_key="test", collection="documents"
        )

        mock_client = AsyncMock()
        mock_client.query_points = AsyncMock(
            return_value=_make_query_response([])
        )
        store._client = mock_client

        await store.search_with_relevance_feedback(
            query_embedding=[0.1] * 1536,
            feedback_items=[
                {"point_id": "pos-1", "score": 0.9},
            ],
            top_k=10,
            exclude_ids=["pos-1", "pos-2", "neg-1"],
        )

        # Verify query_points was called
        mock_client.query_points.assert_called_once()
        call_kwargs = mock_client.query_points.call_args[1]
        # Should have a filter that excludes the already-retrieved IDs
        assert call_kwargs.get("query_filter") is not None

    @pytest.mark.asyncio
    async def test_respects_org_id_filter(self):
        """Tenant isolation filter is applied on the feedback pass."""
        from app.platform.vector.qdrant import QdrantVectorStore

        store = QdrantVectorStore(
            url="http://localhost:6333", api_key="test", collection="documents"
        )

        mock_client = AsyncMock()
        mock_client.query_points = AsyncMock(
            return_value=_make_query_response([])
        )
        store._client = mock_client

        await store.search_with_relevance_feedback(
            query_embedding=[0.1] * 1536,
            feedback_items=[{"point_id": "pos-1", "score": 0.9}],
            top_k=5,
            filter={"org_id": "org-123"},
        )

        call_kwargs = mock_client.query_points.call_args[1]
        assert call_kwargs.get("query_filter") is not None

    @pytest.mark.asyncio
    async def test_graceful_fallback_on_error(self):
        """Returns empty list on Qdrant error instead of crashing."""
        from app.platform.vector.qdrant import QdrantVectorStore

        store = QdrantVectorStore(
            url="http://localhost:6333", api_key="test", collection="documents"
        )

        mock_client = AsyncMock()
        mock_client.query_points = AsyncMock(side_effect=Exception("Qdrant timeout"))
        store._client = mock_client

        results = await store.search_with_relevance_feedback(
            query_embedding=[0.1] * 1536,
            feedback_items=[{"point_id": "pos-1", "score": 0.9}],
            top_k=10,
        )

        assert results == []

    @pytest.mark.asyncio
    async def test_empty_feedback_items_returns_empty(self):
        """No feedback items means no point in running the query."""
        from app.platform.vector.qdrant import QdrantVectorStore

        store = QdrantVectorStore(
            url="http://localhost:6333", api_key="test", collection="documents"
        )
        store._client = AsyncMock()

        results = await store.search_with_relevance_feedback(
            query_embedding=[0.1] * 1536,
            feedback_items=[],
            top_k=10,
        )

        assert results == []
        # Should not even call Qdrant
        store._client.query_points.assert_not_called()
