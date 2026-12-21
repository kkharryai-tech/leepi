"""Tests for 3-way RRF in HybridSearchEngine."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from app.business.search.engines.base import SearchEngineResult, SearchEngineMetrics
from app.business.search.engines.hybrid import HybridSearchEngine


def _make_result(chunk_id: str, doc_id: str, score: float, **kwargs) -> SearchEngineResult:
    """Helper to create a SearchEngineResult."""
    return SearchEngineResult(
        chunk_id=chunk_id,
        document_id=doc_id,
        score=score,
        **kwargs,
    )


def _make_metrics(count: int = 0) -> SearchEngineMetrics:
    return SearchEngineMetrics(total_candidates=count, returned_count=count, latency_ms=10)


class TestHybrid3WayRRF:
    """Tests for 3-way Reciprocal Rank Fusion."""

    def setup_method(self):
        self.bm25_engine = AsyncMock()
        self.semantic_engine = AsyncMock()
        self.visual_engine = AsyncMock()

    def _make_engine(self, visual=True, visual_weight=0.3):
        return HybridSearchEngine(
            bm25_engine=self.bm25_engine,
            semantic_engine=self.semantic_engine,
            visual_engine=self.visual_engine if visual else None,
            rrf_k=60,
            default_semantic_weight=0.42,
            default_bm25_weight=0.28,
            default_visual_weight=visual_weight if visual else 0.0,
        )

    @pytest.mark.asyncio
    async def test_3way_all_succeed(self):
        """All 3 engines succeed — results from all are fused."""
        self.semantic_engine.search = AsyncMock(return_value=(
            [_make_result("c1", "d1", 0.9)], _make_metrics(1)
        ))
        self.bm25_engine.search = AsyncMock(return_value=(
            [_make_result("c1", "d1", 0.8)], _make_metrics(1)
        ))
        self.visual_engine.search = AsyncMock(return_value=(
            [_make_result("v1", "d1", 0.85, visual_score=0.85)], _make_metrics(1)
        ))

        engine = self._make_engine()
        results, metrics = await engine.search("test", "org-1", top_k=10)

        assert len(results) >= 1
        assert metrics.total_candidates == 3

    @pytest.mark.asyncio
    async def test_visual_failure_falls_back_to_2way(self):
        """Visual engine failure → results from semantic + BM25 only."""
        self.semantic_engine.search = AsyncMock(return_value=(
            [_make_result("c1", "d1", 0.9)], _make_metrics(1)
        ))
        self.bm25_engine.search = AsyncMock(return_value=(
            [_make_result("c2", "d2", 0.8)], _make_metrics(1)
        ))
        self.visual_engine.search = AsyncMock(side_effect=RuntimeError("service down"))

        engine = self._make_engine()
        results, metrics = await engine.search("test", "org-1", top_k=10)

        assert len(results) == 2
        # Visual didn't contribute
        assert all(r.visual_score is None for r in results)

    @pytest.mark.asyncio
    async def test_visual_disabled_identical_to_2way(self):
        """When visual_engine is None, behavior is identical to 2-way."""
        self.semantic_engine.search = AsyncMock(return_value=(
            [_make_result("c1", "d1", 0.9)], _make_metrics(1)
        ))
        self.bm25_engine.search = AsyncMock(return_value=(
            [_make_result("c2", "d2", 0.8)], _make_metrics(1)
        ))

        engine = self._make_engine(visual=False)
        results, metrics = await engine.search("test", "org-1", top_k=10)

        assert len(results) == 2
        # Visual engine was never called
        self.visual_engine.search.assert_not_called()

    @pytest.mark.asyncio
    async def test_semantic_and_visual_fail_bm25_only(self):
        """Semantic + visual fail → BM25 results only."""
        self.semantic_engine.search = AsyncMock(side_effect=RuntimeError("semantic error"))
        self.bm25_engine.search = AsyncMock(return_value=(
            [_make_result("c1", "d1", 0.8)], _make_metrics(1)
        ))
        self.visual_engine.search = AsyncMock(side_effect=RuntimeError("visual error"))

        engine = self._make_engine()
        results, metrics = await engine.search("test", "org-1", top_k=10)

        assert len(results) == 1
        assert results[0].chunk_id == "c1"

    @pytest.mark.asyncio
    async def test_overlapping_chunks_across_engines(self):
        """Same chunk from all 3 engines gets accumulated RRF score."""
        self.semantic_engine.search = AsyncMock(return_value=(
            [_make_result("c1", "d1", 0.9)], _make_metrics(1)
        ))
        self.bm25_engine.search = AsyncMock(return_value=(
            [_make_result("c1", "d1", 0.8)], _make_metrics(1)
        ))
        self.visual_engine.search = AsyncMock(return_value=(
            [_make_result("c1", "d1", 0.85, visual_score=0.85)], _make_metrics(1)
        ))

        engine = self._make_engine()
        results, _ = await engine.search("test", "org-1", top_k=10)

        # c1 appears once but has contributions from all 3 engines
        assert len(results) == 1
        assert results[0].chunk_id == "c1"
        # Score should be higher than any single engine's contribution
        single_rrf = 0.42 / (60 + 0 + 1)  # ~0.00689
        assert results[0].score > single_rrf

    def test_n_way_rrf_weights(self):
        """N-way RRF correctly applies weights to each engine's results."""
        engine = self._make_engine()

        semantic = [_make_result("s1", "d1", 0.9)]
        bm25 = [_make_result("b1", "d2", 0.8)]
        visual = [_make_result("v1", "d3", 0.7, visual_score=0.7)]

        fused = engine._reciprocal_rank_fusion_n_way(
            semantic_results=semantic,
            bm25_results=bm25,
            visual_results=visual,
            semantic_weight=0.5,
            bm25_weight=0.3,
            visual_weight=0.2,
        )

        assert len(fused) == 3
        # First result should be from semantic (highest weight for rank 0)
        scores = {r.chunk_id: r.score for r in fused}
        assert scores["s1"] > scores["b1"] > scores["v1"]

    def test_n_way_rrf_empty_visual(self):
        """N-way RRF with empty visual results is equivalent to 2-way."""
        engine = self._make_engine()

        semantic = [_make_result("c1", "d1", 0.9)]
        bm25 = [_make_result("c1", "d1", 0.8)]

        fused_2way = engine._reciprocal_rank_fusion(
            semantic_results=semantic,
            bm25_results=bm25,
            semantic_weight=0.6,
            bm25_weight=0.4,
        )

        fused_nway = engine._reciprocal_rank_fusion_n_way(
            semantic_results=semantic,
            bm25_results=bm25,
            visual_results=[],
            semantic_weight=0.6,
            bm25_weight=0.4,
            visual_weight=0.0,
        )

        assert len(fused_2way) == len(fused_nway)
        assert abs(fused_2way[0].score - fused_nway[0].score) < 0.0001

    @pytest.mark.asyncio
    async def test_visual_weight_zero_no_visual_task(self):
        """When visual_weight is 0, visual engine is not called."""
        self.semantic_engine.search = AsyncMock(return_value=(
            [_make_result("c1", "d1", 0.9)], _make_metrics(1)
        ))
        self.bm25_engine.search = AsyncMock(return_value=(
            [_make_result("c1", "d1", 0.8)], _make_metrics(1)
        ))

        engine = self._make_engine(visual=True, visual_weight=0.0)
        await engine.search("test", "org-1", top_k=10)

        self.visual_engine.search.assert_not_called()

    def test_engine_type(self):
        """Engine type is 'hybrid'."""
        engine = self._make_engine()
        assert engine.engine_type == "hybrid"
