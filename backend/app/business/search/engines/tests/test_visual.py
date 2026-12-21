"""Tests for VisualSearchEngine."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.business.search.engines.visual import VisualSearchEngine
from app.platform.visual.modal_client import VisualServiceError


class TestVisualSearchEngine:
    """Tests for the ColPali visual search engine."""

    def setup_method(self):
        self.mock_client = AsyncMock()
        self.mock_store = MagicMock()
        self.engine = VisualSearchEngine(client=self.mock_client, store=self.mock_store)

    @pytest.mark.asyncio
    async def test_search_happy_path(self):
        """Happy path: returns results from MaxSim search."""
        self.mock_client.embed_query.return_value = {
            "vectors": [[0.1] * 128 for _ in range(5)],
            "processing_time_ms": 80,
        }
        self.mock_store.search_maxsim.return_value = [
            {"document_id": "doc-1", "score": 0.85, "page_numbers": [0, 1]},
            {"document_id": "doc-2", "score": 0.72, "page_numbers": [3]},
        ]

        results, metrics = await self.engine.search(
            query="financial data", org_id="org-1", top_k=10
        )

        assert len(results) == 2
        assert results[0].document_id == "doc-1"
        assert results[0].visual_score == 0.85
        assert metrics.returned_count == 2

    @pytest.mark.asyncio
    async def test_search_visual_service_timeout_returns_empty(self):
        """Visual service timeout returns empty results (graceful degradation)."""
        self.mock_client.embed_query.side_effect = VisualServiceError("timeout")

        results, metrics = await self.engine.search(
            query="test", org_id="org-1", top_k=10
        )

        assert len(results) == 0
        assert metrics.returned_count == 0

    @pytest.mark.asyncio
    async def test_search_min_score_filter(self):
        """Results below min_score are filtered out."""
        self.mock_client.embed_query.return_value = {"vectors": [[0.1] * 128], "processing_time_ms": 50}
        self.mock_store.search_maxsim.return_value = [
            {"document_id": "doc-1", "score": 0.85, "page_numbers": [0]},
            {"document_id": "doc-2", "score": 0.3, "page_numbers": [1]},
        ]

        results, metrics = await self.engine.search(
            query="test", org_id="org-1", top_k=10, min_score=0.5
        )

        assert len(results) == 1
        assert results[0].document_id == "doc-1"

    @pytest.mark.asyncio
    async def test_search_passes_document_ids(self):
        """document_ids filter is passed to store."""
        self.mock_client.embed_query.return_value = {"vectors": [[0.1] * 128], "processing_time_ms": 50}
        self.mock_store.search_maxsim.return_value = []

        await self.engine.search(
            query="test", org_id="org-1", top_k=10, document_ids=["doc-1", "doc-2"]
        )

        call_kwargs = self.mock_store.search_maxsim.call_args.kwargs
        assert call_kwargs["document_ids"] == ["doc-1", "doc-2"]

    @pytest.mark.asyncio
    async def test_health_check_success(self):
        """Health check returns True when service is healthy."""
        self.mock_client.health.return_value = {"status": "ok", "model_loaded": True}
        assert await self.engine.health_check() is True

    @pytest.mark.asyncio
    async def test_health_check_failure(self):
        """Health check returns False when service is down."""
        self.mock_client.health.side_effect = VisualServiceError("connection refused")
        assert await self.engine.health_check() is False
