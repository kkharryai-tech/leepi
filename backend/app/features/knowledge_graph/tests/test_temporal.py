"""Tests for temporal KG freshness scoring."""

import math
from datetime import datetime, timedelta, timezone

from app.features.knowledge_graph.temporal import compute_freshness_score


class TestComputeFreshnessScore:
    """Tests for compute_freshness_score()."""

    def test_recent_high_count_high_score(self):
        """Entity seen recently with many observations scores high."""
        last_seen = datetime.now(timezone.utc) - timedelta(hours=1)
        score = compute_freshness_score(last_seen, observation_count=10)
        assert score > 9.9  # Almost no decay

    def test_old_low_count_low_score(self):
        """Entity seen long ago with few observations scores low."""
        last_seen = datetime.now(timezone.utc) - timedelta(days=200)
        score = compute_freshness_score(last_seen, observation_count=1)
        assert score < 0.2

    def test_zero_days_returns_count(self):
        """Entity just seen returns approximately observation_count."""
        last_seen = datetime.now(timezone.utc)
        score = compute_freshness_score(last_seen, observation_count=5)
        assert abs(score - 5.0) < 0.01

    def test_half_life_approximately_70_days(self):
        """With default lambda=0.01, half-life is ~70 days."""
        last_seen = datetime.now(timezone.utc) - timedelta(days=70)
        score = compute_freshness_score(last_seen, observation_count=10)
        expected = 10 * math.exp(-0.01 * 70)  # ~4.97
        assert abs(score - expected) < 0.1

    def test_zero_observation_count_returns_zero(self):
        """Zero observations always returns 0."""
        last_seen = datetime.now(timezone.utc)
        score = compute_freshness_score(last_seen, observation_count=0)
        assert score == 0.0

    def test_negative_observation_count_returns_zero(self):
        """Negative observations returns 0."""
        last_seen = datetime.now(timezone.utc)
        score = compute_freshness_score(last_seen, observation_count=-1)
        assert score == 0.0

    def test_naive_datetime_treated_as_utc(self):
        """Naive datetime (no tzinfo) is treated as UTC."""
        last_seen = datetime.utcnow() - timedelta(days=1)
        score = compute_freshness_score(last_seen, observation_count=5)
        expected = 5 * math.exp(-0.01 * 1)
        assert abs(score - expected) < 0.1

    def test_custom_decay_lambda(self):
        """Custom lambda changes decay rate."""
        last_seen = datetime.now(timezone.utc) - timedelta(days=10)
        # High lambda = faster decay
        score_fast = compute_freshness_score(
            last_seen, observation_count=10, decay_lambda=0.1
        )
        # Low lambda = slower decay
        score_slow = compute_freshness_score(
            last_seen, observation_count=10, decay_lambda=0.001
        )
        assert score_slow > score_fast
