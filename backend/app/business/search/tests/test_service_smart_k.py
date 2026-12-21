"""Integration tests for Smart K adaptive cutoff in rerank_results."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from dataclasses import dataclass

from app.business.search.service import SearchService
from app.business.search.engines.base import SearchEngineResult
from app.business.search.reranking.base import RerankerResult


def _make_engine_result(chunk_id: str, score: float) -> SearchEngineResult:
    """Helper to build a SearchEngineResult."""
    return SearchEngineResult(
        chunk_id=chunk_id,
        document_id=f"doc_{chunk_id}",
        document_title="Test Doc",
        document_type="pdf",
        content=f"Content for {chunk_id}",
        score=score,
        chunk_index=0,
        metadata={},
    )


def _make_reranker_result(
    chunk_id: str, rerank_score: float, original_score: float = 0.5
) -> RerankerResult:
    """Helper to build a RerankerResult."""
    return RerankerResult(
        chunk_id=chunk_id,
        document_id=f"doc_{chunk_id}",
        content=f"Content for {chunk_id}",
        rerank_score=rerank_score,
        original_score=original_score,
        original_rank=0,
        new_rank=0,
    )


class TestSmartKInRerank:
    """Tests for Smart K integration in rerank_results."""

    @pytest.fixture
    def service(self):
        """Create SearchService with mock dependencies."""
        service = SearchService(
            history_repo=AsyncMock(),
            saved_search_repo=AsyncMock(),
            engine_factory=MagicMock(),
            reranker_factory=MagicMock(),
        )
        return service

    @pytest.fixture
    def smart_k_settings(self):
        """Settings with Smart K enabled."""
        settings = MagicMock()
        settings.rag_smart_k_enabled = True
        settings.rag_smart_k_min = 3
        settings.rag_smart_k_max = 25
        settings.rag_smart_k_z_threshold = 1.5
        settings.rag_smart_k_score_floor = 0.3
        settings.rag_smart_k_max_candidates = 50
        settings.reranker_type = "remote"
        return settings

    @pytest.fixture
    def disabled_settings(self):
        """Settings with Smart K disabled."""
        settings = MagicMock()
        settings.rag_smart_k_enabled = False
        settings.reranker_type = "remote"
        return settings

    @pytest.mark.asyncio
    async def test_smart_k_trims_at_score_gap(self, service, smart_k_settings):
        """Sharp score drop after 3 → Smart K keeps only 3."""
        # 3 high + 4 low → clear elbow
        reranker_results = [
            _make_reranker_result("c1", 0.95),
            _make_reranker_result("c2", 0.91),
            _make_reranker_result("c3", 0.88),
            _make_reranker_result("c4", 0.41),
            _make_reranker_result("c5", 0.38),
            _make_reranker_result("c6", 0.35),
            _make_reranker_result("c7", 0.22),
        ]

        engine_results = [_make_engine_result(f"c{i}", 0.5) for i in range(1, 8)]

        mock_reranker = AsyncMock()
        mock_reranker.rerank.return_value = reranker_results
        mock_reranker.reranker_type = "remote"
        service._reranker_factory.get_reranker.return_value = mock_reranker

        with patch(
            "app.platform.config.get_settings",
            return_value=smart_k_settings,
        ):
            results, latency, rtype = await service.rerank_results(
                results=engine_results,
                query="test query",
                top_n=10,
            )

        assert len(results) == 3
        assert results[0].chunk_id == "c1"
        assert results[2].chunk_id == "c3"

    @pytest.mark.asyncio
    async def test_smart_k_disabled_returns_full_reranked(
        self, service, disabled_settings
    ):
        """When Smart K is disabled, all reranked results pass through."""
        reranker_results = [
            _make_reranker_result(f"c{i}", 0.9 - 0.05 * i) for i in range(7)
        ]
        engine_results = [_make_engine_result(f"c{i}", 0.5) for i in range(7)]

        mock_reranker = AsyncMock()
        mock_reranker.rerank.return_value = reranker_results
        mock_reranker.reranker_type = "remote"
        service._reranker_factory.get_reranker.return_value = mock_reranker

        with patch(
            "app.platform.config.get_settings",
            return_value=disabled_settings,
        ):
            results, latency, rtype = await service.rerank_results(
                results=engine_results,
                query="test query",
                top_n=10,
            )

        assert len(results) == 7

    @pytest.mark.asyncio
    async def test_smart_k_respects_score_floor(self, service, smart_k_settings):
        """Gradual decay with no elbow — floor at 0.3 decides cutoff."""
        # Uniform gaps, floor kicks in at index 6 (0.28 < 0.3)
        scores = [0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.28, 0.22]
        reranker_results = [
            _make_reranker_result(f"c{i}", s) for i, s in enumerate(scores)
        ]
        engine_results = [_make_engine_result(f"c{i}", 0.5) for i in range(len(scores))]

        mock_reranker = AsyncMock()
        mock_reranker.rerank.return_value = reranker_results
        mock_reranker.reranker_type = "remote"
        service._reranker_factory.get_reranker.return_value = mock_reranker

        with patch(
            "app.platform.config.get_settings",
            return_value=smart_k_settings,
        ):
            results, latency, rtype = await service.rerank_results(
                results=engine_results,
                query="floor test",
                top_n=10,
            )

        # Floor cuts at index 6 (0.28 < 0.3), min_k=3 respected
        assert len(results) == 6

    @pytest.mark.asyncio
    async def test_smart_k_preserves_metadata(self, service, smart_k_settings):
        """Smart K trimming preserves original metadata on kept results."""
        reranker_results = [
            _make_reranker_result("c1", 0.95),
            _make_reranker_result("c2", 0.90),
            _make_reranker_result("c3", 0.85),
            _make_reranker_result("c4", 0.20),  # below floor
        ]

        engine_results = []
        for i in range(1, 5):
            r = _make_engine_result(f"c{i}", 0.5)
            r.metadata = {"custom_field": f"value_{i}"}
            r.highlights = [f"highlight_{i}"]
            engine_results.append(r)

        mock_reranker = AsyncMock()
        mock_reranker.rerank.return_value = reranker_results
        mock_reranker.reranker_type = "remote"
        service._reranker_factory.get_reranker.return_value = mock_reranker

        with patch(
            "app.platform.config.get_settings",
            return_value=smart_k_settings,
        ):
            results, _, _ = await service.rerank_results(
                results=engine_results,
                query="metadata test",
                top_n=10,
            )

        assert len(results) == 3
        # Check metadata merged correctly
        assert results[0].metadata["custom_field"] == "value_1"
        assert results[0].metadata["rerank_score"] == 0.95
        assert results[0].highlights == ["highlight_1"]

    @pytest.mark.asyncio
    async def test_smart_k_with_empty_reranked(self, service, smart_k_settings):
        """Empty reranked list → Smart K not applied, returns empty."""
        mock_reranker = AsyncMock()
        mock_reranker.rerank.return_value = []
        mock_reranker.reranker_type = "remote"
        service._reranker_factory.get_reranker.return_value = mock_reranker

        with patch(
            "app.platform.config.get_settings",
            return_value=smart_k_settings,
        ):
            results, _, _ = await service.rerank_results(
                results=[],
                query="empty test",
                top_n=10,
            )

        assert len(results) == 0

    @pytest.mark.asyncio
    async def test_smart_k_all_high_scores_keeps_all(
        self, service, smart_k_settings
    ):
        """All high scores with no gap → Smart K keeps all up to max_k."""
        scores = [0.95 - 0.01 * i for i in range(8)]  # 0.95, 0.94, ..., 0.88
        reranker_results = [
            _make_reranker_result(f"c{i}", s) for i, s in enumerate(scores)
        ]
        engine_results = [
            _make_engine_result(f"c{i}", 0.5) for i in range(len(scores))
        ]

        mock_reranker = AsyncMock()
        mock_reranker.rerank.return_value = reranker_results
        mock_reranker.reranker_type = "remote"
        service._reranker_factory.get_reranker.return_value = mock_reranker

        with patch(
            "app.platform.config.get_settings",
            return_value=smart_k_settings,
        ):
            results, _, _ = await service.rerank_results(
                results=engine_results,
                query="high scores test",
                top_n=10,
            )

        assert len(results) == 8  # All kept — no gap, all above floor
