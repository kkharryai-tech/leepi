"""Tests for retriever min_score safety net.

When all retrieved chunks score below min_score after reranking, the retriever
should progressively relax the threshold instead of returning zero context.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.business.rag.pipeline.retriever import Retriever
from app.business.rag.pipeline.base import RetrievedChunk, RetrievalResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_search_result(chunk_id: str, score: float) -> MagicMock:
    """Create a mock SearchResult with given score."""
    r = MagicMock()
    r.chunk_id = chunk_id
    r.document_id = "doc-1"
    r.document_title = "Test Doc"
    r.content = f"Content for {chunk_id}"
    r.score = score
    r.page_number = 1
    r.chunk_index = 0
    r.document_type = "text"
    r.semantic_score = score
    r.bm25_score = 0.0
    r.rerank_score = score
    r.highlights = []
    r.metadata = {}
    return r


def _make_search_response(results: list) -> MagicMock:
    """Wrap results in a search response object."""
    resp = MagicMock()
    resp.results = results
    resp.total = len(results)
    return resp


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_search_service():
    """Mock search service."""
    service = AsyncMock()
    return service


@pytest.fixture
def retriever(mock_search_service):
    """Basic retriever without two-stage or graph."""
    return Retriever(search_service=mock_search_service)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestMinScoreSafetyNet:
    """Tests for progressive min_score relaxation."""

    @pytest.mark.asyncio
    async def test_normal_filtering_unchanged(self, retriever, mock_search_service):
        """When chunks pass min_score, no relaxation occurs."""
        results = [
            _make_search_result("c1", 0.8),
            _make_search_result("c2", 0.6),
        ]
        mock_search_service.search = AsyncMock(
            return_value=_make_search_response(results),
        )

        result = await retriever.retrieve(
            query="test", org_id="org-1", min_score=0.5, rerank=False,
        )
        assert result.total_after_filter == 2
        assert len(result.chunks) == 2

    @pytest.mark.asyncio
    async def test_relaxed_threshold_recovers_chunks(
        self, retriever, mock_search_service,
    ):
        """When all chunks below min_score but some above 50% of it, recover."""
        results = [
            _make_search_result("c1", 0.4),
            _make_search_result("c2", 0.35),
            _make_search_result("c3", 0.2),
        ]
        mock_search_service.search = AsyncMock(
            return_value=_make_search_response(results),
        )

        result = await retriever.retrieve(
            query="test", org_id="org-1", min_score=0.5, rerank=False,
        )
        # 0.5 * 0.5 = 0.25, so c1 (0.4) and c2 (0.35) recovered
        assert result.total_after_filter == 2
        assert result.total_retrieved == 3

    @pytest.mark.asyncio
    async def test_top_n_fallback_when_all_below_relaxed(
        self, retriever, mock_search_service,
    ):
        """When all chunks below relaxed threshold too, take top 5."""
        results = [
            _make_search_result(f"c{i}", 0.1 - i * 0.01)
            for i in range(8)
        ]
        mock_search_service.search = AsyncMock(
            return_value=_make_search_response(results),
        )

        result = await retriever.retrieve(
            query="test", org_id="org-1", min_score=0.5, rerank=False,
        )
        # All below 0.25 (relaxed), so top 5 taken
        assert result.total_after_filter == 5
        assert result.total_retrieved == 8
        # Chunks should be sorted by score descending
        scores = [c.score for c in result.chunks]
        assert scores == sorted(scores, reverse=True)

    @pytest.mark.asyncio
    async def test_no_safety_net_when_some_pass(
        self, retriever, mock_search_service,
    ):
        """Safety net only activates when total_after_filter == 0."""
        results = [
            _make_search_result("c1", 0.6),
            _make_search_result("c2", 0.2),
        ]
        mock_search_service.search = AsyncMock(
            return_value=_make_search_response(results),
        )

        result = await retriever.retrieve(
            query="test", org_id="org-1", min_score=0.5, rerank=False,
        )
        # c1 passes, c2 doesn't — no safety net needed
        assert result.total_after_filter == 1
        assert len(result.chunks) == 1
        assert result.chunks[0].chunk_id == "c1"

    @pytest.mark.asyncio
    async def test_no_safety_net_when_zero_retrieved(
        self, retriever, mock_search_service,
    ):
        """Safety net does NOT activate when total_retrieved == 0."""
        mock_search_service.search = AsyncMock(
            return_value=_make_search_response([]),
        )

        result = await retriever.retrieve(
            query="test", org_id="org-1", min_score=0.5, rerank=False,
        )
        assert result.total_retrieved == 0
        assert result.total_after_filter == 0
        assert len(result.chunks) == 0

    @pytest.mark.asyncio
    async def test_top_n_capped_at_available(
        self, retriever, mock_search_service,
    ):
        """Top-N fallback returns fewer than 5 if fewer chunks available."""
        results = [
            _make_search_result(f"c{i}", 0.01)
            for i in range(3)
        ]
        mock_search_service.search = AsyncMock(
            return_value=_make_search_response(results),
        )

        result = await retriever.retrieve(
            query="test", org_id="org-1", min_score=0.5, rerank=False,
        )
        # Only 3 chunks available, so top 3 (not 5)
        assert result.total_after_filter == 3
        assert len(result.chunks) == 3


class TestSettingsMinScore:
    """Tests for configurable min_score via settings."""

    def test_settings_default_min_score(self):
        """settings.agent_retriever_min_score defaults to 0.3."""
        from app.platform.config.settings import Settings

        s = Settings()
        assert s.agent_retriever_min_score == 0.3

    def test_settings_min_score_bounds(self):
        """settings.agent_retriever_min_score respects ge=0, le=1."""
        from app.platform.config.settings import Settings

        s = Settings(agent_retriever_min_score=0.0)
        assert s.agent_retriever_min_score == 0.0

        s = Settings(agent_retriever_min_score=1.0)
        assert s.agent_retriever_min_score == 1.0

    def test_rag_config_schema_default(self):
        """RAGConfig default min_score is 0.3."""
        from app.features.agents.schemas import RAGConfig

        config = RAGConfig()
        assert config.min_score == 0.3

    def test_retriever_agent_default_min_score(self):
        """RetrieverAgent default_min_score is 0.3."""
        from app.features.agents.core.retriever import RetrieverAgent

        agent = RetrieverAgent(
            agent_retriever=AsyncMock(),
            llm_provider=AsyncMock(),
            circuit_breaker=MagicMock(),
        )
        assert agent._default_min_score == 0.3
