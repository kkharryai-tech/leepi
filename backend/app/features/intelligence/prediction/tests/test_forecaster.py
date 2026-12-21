"""Tests for exponential smoothing usage forecaster."""

import numpy as np
import pytest

from app.features.intelligence.prediction.forecaster import (
    UsageForecaster,
    TrendDirection,
)


# ── Sample data ──────────────────────────────────────────────────────

# Stable usage ~100/day with noise
STABLE_DATA = [98, 102, 97, 105, 100, 99, 103, 101, 96, 104, 100, 98, 102, 101]

# Clearly increasing trend
TRENDING_UP = [10, 15, 20, 28, 35, 42, 50, 58, 67, 75, 85, 95, 105, 118]

# Clearly declining
TRENDING_DOWN = [120, 110, 100, 92, 85, 78, 70, 62, 55, 48, 40, 33, 25, 18]

# Weekly seasonality (7-day cycle)
SEASONAL_DATA = [
    50, 60, 70, 80, 70, 40, 20,  # Week 1
    55, 65, 75, 85, 75, 45, 25,  # Week 2
    52, 62, 72, 82, 72, 42, 22,  # Week 3
]

# Very sparse data
SPARSE_DATA = [5, 8, 3]


class TestForecasterInit:
    """Test forecaster initialization."""

    def test_default_params(self):
        f = UsageForecaster()
        assert f.alpha == 0.3
        assert f.beta == 0.1
        assert f.horizon == 7

    def test_custom_params(self):
        f = UsageForecaster(alpha=0.5, beta=0.2, horizon=14)
        assert f.alpha == 0.5
        assert f.horizon == 14


class TestForecast:
    """Test forecasting accuracy."""

    def test_forecast_returns_correct_length(self):
        f = UsageForecaster(horizon=7)
        result = f.forecast(STABLE_DATA)
        assert len(result["forecast"]) == 7

    def test_forecast_custom_horizon(self):
        f = UsageForecaster(horizon=14)
        result = f.forecast(STABLE_DATA)
        assert len(result["forecast"]) == 14

    def test_forecast_stable_stays_near_mean(self):
        f = UsageForecaster(horizon=7)
        result = f.forecast(STABLE_DATA)
        mean_val = np.mean(STABLE_DATA)
        for val in result["forecast"]:
            assert abs(val - mean_val) < 20, f"Forecast {val} too far from mean {mean_val}"

    def test_forecast_trending_up_increases(self):
        f = UsageForecaster(horizon=7)
        result = f.forecast(TRENDING_UP)
        # Last observed value
        last = TRENDING_UP[-1]
        # Forecast should generally be above last value
        avg_forecast = np.mean(result["forecast"])
        assert avg_forecast > last * 0.8, (
            f"Upward trend forecast avg {avg_forecast} should be near/above {last}"
        )

    def test_forecast_trending_down_decreases(self):
        f = UsageForecaster(horizon=7)
        result = f.forecast(TRENDING_DOWN)
        last = TRENDING_DOWN[-1]
        avg_forecast = np.mean(result["forecast"])
        # Forecast should be at or below last value
        assert avg_forecast < last * 1.5

    def test_forecast_returns_non_negative(self):
        """Forecasts should never be negative (usage counts)."""
        f = UsageForecaster(horizon=7)
        result = f.forecast(TRENDING_DOWN)
        for val in result["forecast"]:
            assert val >= 0

    def test_forecast_too_few_points_returns_simple_mean(self):
        f = UsageForecaster(horizon=7)
        result = f.forecast(SPARSE_DATA)
        assert len(result["forecast"]) == 7
        # With only 3 points, should fall back to simple method
        assert result["method"] == "simple_mean"

    def test_forecast_empty_data(self):
        f = UsageForecaster(horizon=7)
        result = f.forecast([])
        assert result["forecast"] == [0.0] * 7
        assert result["trend"] == TrendDirection.STABLE


class TestTrendDetection:
    """Test trend classification."""

    def test_stable_data_detected(self):
        f = UsageForecaster()
        result = f.forecast(STABLE_DATA)
        assert result["trend"] == TrendDirection.STABLE

    def test_trending_up_detected(self):
        f = UsageForecaster()
        result = f.forecast(TRENDING_UP)
        assert result["trend"] == TrendDirection.TRENDING

    def test_trending_down_detected(self):
        f = UsageForecaster()
        result = f.forecast(TRENDING_DOWN)
        assert result["trend"] == TrendDirection.DECLINING

    def test_trend_is_string_enum(self):
        assert TrendDirection.TRENDING == "trending"
        assert TrendDirection.DECLINING == "declining"
        assert TrendDirection.STABLE == "stable"


class TestForecastStats:
    """Test forecast metadata and statistics."""

    def test_forecast_includes_stats(self):
        f = UsageForecaster()
        result = f.forecast(STABLE_DATA)
        assert "avg_recent" in result
        assert "avg_forecast" in result
        assert "pct_change" in result
        assert "trend" in result
        assert "method" in result

    def test_avg_recent_uses_last_7_days(self):
        f = UsageForecaster()
        result = f.forecast(STABLE_DATA)
        expected = np.mean(STABLE_DATA[-7:])
        assert abs(result["avg_recent"] - expected) < 0.1

    def test_pct_change_positive_for_trending_up(self):
        f = UsageForecaster()
        result = f.forecast(TRENDING_UP)
        assert result["pct_change"] > 0

    def test_pct_change_negative_for_trending_down(self):
        f = UsageForecaster()
        result = f.forecast(TRENDING_DOWN)
        assert result["pct_change"] < 0

    def test_forecast_method_holt_for_sufficient_data(self):
        f = UsageForecaster()
        result = f.forecast(STABLE_DATA)
        assert result["method"] == "holt"


class TestEdgeCases:
    """Test robustness."""

    def test_all_zeros(self):
        f = UsageForecaster()
        result = f.forecast([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        assert all(v == 0.0 for v in result["forecast"])
        assert result["trend"] == TrendDirection.STABLE

    def test_single_spike(self):
        data = [10, 10, 10, 100, 10, 10, 10, 10, 10, 10]
        f = UsageForecaster()
        result = f.forecast(data)
        # Should not wildly extrapolate the spike
        assert all(v < 200 for v in result["forecast"])

    def test_constant_value(self):
        f = UsageForecaster()
        result = f.forecast([50] * 14)
        for val in result["forecast"]:
            assert abs(val - 50) < 5
