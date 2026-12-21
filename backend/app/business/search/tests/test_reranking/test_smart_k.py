"""Tests for Smart K adaptive reranker cutoff."""

import pytest

from app.business.search.reranking.smart_k import compute_smart_k


class TestComputeSmartK:
    """Tests for compute_smart_k() pure function."""

    def test_clear_elbow_cuts_at_gap(self):
        """Sharp drop after 3 high scores → K=3."""
        scores = [0.95, 0.91, 0.88, 0.41, 0.38, 0.35, 0.22]
        result = compute_smart_k(scores, min_k=3, max_k=25, z_threshold=1.5, score_floor=0.3)
        assert result == 3

    def test_gradual_decay_floor_kicks_in(self):
        """Uniform gaps, no elbow — score floor at 0.3 decides."""
        scores = [0.72, 0.68, 0.64, 0.60, 0.56, 0.52, 0.48, 0.44, 0.40, 0.36, 0.32, 0.28, 0.24]
        result = compute_smart_k(scores, min_k=3, max_k=25, z_threshold=1.5, score_floor=0.3)
        # Floor at index 11 (0.28 < 0.3)
        assert result == 11

    def test_all_high_scores_returns_max_k(self):
        """All scores > 0.8, no gaps — keeps up to max_k."""
        scores = [0.95, 0.93, 0.92, 0.91, 0.90, 0.89, 0.88, 0.87, 0.86, 0.85]
        result = compute_smart_k(scores, min_k=3, max_k=8, z_threshold=1.5, score_floor=0.3)
        assert result == 8  # max_k caps it

    def test_all_identical_scores_returns_max_k(self):
        """Identical scores → std=0, no elbow → max_k."""
        scores = [0.75, 0.75, 0.75, 0.75, 0.75]
        result = compute_smart_k(scores, min_k=3, max_k=25, z_threshold=1.5, score_floor=0.3)
        assert result == 5  # all scores, capped by len(scores) since < max_k

    def test_single_chunk_returns_1(self):
        """Single chunk → K=1."""
        scores = [0.88]
        result = compute_smart_k(scores, min_k=3, max_k=25)
        assert result == 1  # len(scores) <= min_k → returns len(scores)

    def test_min_k_respected_with_early_gap(self):
        """Gap at position 0 but min_k=3 → floor decides at index 4 (0.22<0.3) → keeps 4."""
        scores = [0.95, 0.40, 0.38, 0.35, 0.22]
        result = compute_smart_k(scores, min_k=3, max_k=25, z_threshold=1.5, score_floor=0.3)
        # z-gap at i=0 skipped (i+1=1 < min_k=3), floor cuts at index 4 (0.22<0.3)
        assert result == 4

    def test_max_k_caps_all_high_scores(self):
        """30 high scores, no gap, no floor — max_k=10 caps."""
        scores = [0.90 - 0.01 * i for i in range(30)]  # 0.90, 0.89, ..., 0.61
        result = compute_smart_k(scores, min_k=3, max_k=10, z_threshold=1.5, score_floor=0.3)
        assert result == 10

    def test_empty_scores_returns_0(self):
        """Empty list → K=0."""
        result = compute_smart_k([], min_k=3, max_k=25)
        assert result == 0

    def test_scores_below_floor_fewer_than_min_k(self):
        """All scores below floor but fewer than min_k → min_k wins."""
        scores = [0.25, 0.20, 0.15]
        result = compute_smart_k(scores, min_k=3, max_k=25, z_threshold=1.5, score_floor=0.3)
        # len(scores) == 3 <= min_k → returns len(scores) = 3
        assert result == 3

    def test_two_chunks_returns_2(self):
        """Two chunks ≤ min_k(3) → returns 2."""
        scores = [0.90, 0.85]
        result = compute_smart_k(scores, min_k=3, max_k=25)
        assert result == 2

    def test_medical_dense_document_keeps_14(self):
        """Realistic medical query: 14 good chunks, gap at 0.62→0.41."""
        scores = [
            0.95, 0.91, 0.88, 0.85, 0.83, 0.81, 0.79, 0.77,
            0.75, 0.73, 0.71, 0.68, 0.65, 0.62, 0.41, 0.22,
        ]
        result = compute_smart_k(scores, min_k=3, max_k=25, z_threshold=1.5, score_floor=0.3)
        assert result == 14

    def test_specific_factual_query_keeps_3(self):
        """Specific query: only 3 chunks are relevant."""
        scores = [0.92, 0.88, 0.85, 0.41, 0.38, 0.35, 0.22, 0.18]
        result = compute_smart_k(scores, min_k=3, max_k=25, z_threshold=1.5, score_floor=0.3)
        assert result == 3

    def test_default_parameters(self):
        """Verify default parameters work correctly."""
        scores = [0.90, 0.85, 0.80, 0.20, 0.15]
        result = compute_smart_k(scores)
        assert result == 3  # gap after position 3, floor also cuts
