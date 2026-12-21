"""Holt's double exponential smoothing forecaster — pure numpy.

Forecasts usage metrics (query counts, uploads, etc.) using Holt's
linear trend method. Zero external deps beyond numpy.

Supports:
- 7-day (or custom) horizon forecasting
- Trend detection (trending / declining / stable)
- Percentage change calculation
- Graceful fallback for sparse data
"""

from enum import StrEnum

import numpy as np


class TrendDirection(StrEnum):
    """Usage trend classification."""

    TRENDING = "trending"
    DECLINING = "declining"
    STABLE = "stable"


# Minimum data points for Holt's method (need enough for trend estimation)
_MIN_HOLT_POINTS = 5

# Threshold for trend detection: if |pct_change| > this, it's trending
_TREND_THRESHOLD_PCT = 15.0


class UsageForecaster:
    """Holt's double exponential smoothing for usage forecasting.

    Attributes:
        alpha: Level smoothing factor (0-1). Higher = more reactive.
        beta: Trend smoothing factor (0-1). Higher = more reactive to trend changes.
        horizon: Number of periods (days) to forecast.
    """

    def __init__(
        self,
        alpha: float = 0.3,
        beta: float = 0.1,
        horizon: int = 7,
    ) -> None:
        self.alpha = alpha
        self.beta = beta
        self.horizon = horizon

    def forecast(self, data: list[float | int]) -> dict:
        """Generate forecast from historical daily usage data.

        Args:
            data: Historical daily values (oldest first). At least 1 value needed.

        Returns:
            Dict with: forecast (list), trend (TrendDirection), avg_recent, avg_forecast,
            pct_change (float), method (str).
        """
        if not data:
            return {
                "forecast": [0.0] * self.horizon,
                "trend": TrendDirection.STABLE,
                "avg_recent": 0.0,
                "avg_forecast": 0.0,
                "pct_change": 0.0,
                "method": "empty",
            }

        values = np.array(data, dtype=np.float64)

        if len(values) < _MIN_HOLT_POINTS:
            forecast_values = self._simple_mean_forecast(values)
            method = "simple_mean"
        else:
            forecast_values = self._holt_forecast(values)
            method = "holt"

        # Clamp to non-negative (usage counts can't be negative)
        forecast_values = np.maximum(forecast_values, 0.0)

        # Compute statistics
        recent_window = min(7, len(values))
        avg_recent = float(np.mean(values[-recent_window:]))
        avg_forecast = float(np.mean(forecast_values))

        # Percentage change
        if avg_recent > 0:
            pct_change = round(
                ((avg_forecast - avg_recent) / avg_recent) * 100, 1
            )
        else:
            pct_change = 0.0

        # Trend detection
        trend = self._detect_trend(pct_change)

        return {
            "forecast": [round(float(v), 1) for v in forecast_values],
            "trend": trend,
            "avg_recent": round(avg_recent, 1),
            "avg_forecast": round(avg_forecast, 1),
            "pct_change": pct_change,
            "method": method,
        }

    def _holt_forecast(self, values: np.ndarray) -> np.ndarray:
        """Holt's double exponential smoothing.

        Level: l_t = α * y_t + (1-α) * (l_{t-1} + b_{t-1})
        Trend: b_t = β * (l_t - l_{t-1}) + (1-β) * b_{t-1}
        Forecast: F_{t+h} = l_t + h * b_t
        """
        n = len(values)

        # Initialize level and trend
        level = values[0]
        trend = np.mean(np.diff(values[:min(5, n)])) if n > 1 else 0.0

        # Fit over observed data
        for t in range(1, n):
            prev_level = level
            level = self.alpha * values[t] + (1 - self.alpha) * (level + trend)
            trend = self.beta * (level - prev_level) + (1 - self.beta) * trend

        # Forecast h steps ahead
        forecast = np.array([
            level + (h + 1) * trend for h in range(self.horizon)
        ])

        return forecast

    def _simple_mean_forecast(self, values: np.ndarray) -> np.ndarray:
        """Simple mean fallback for sparse data."""
        mean_val = float(np.mean(values))
        return np.full(self.horizon, mean_val)

    def _detect_trend(self, pct_change: float) -> TrendDirection:
        """Classify trend based on percentage change."""
        if pct_change > _TREND_THRESHOLD_PCT:
            return TrendDirection.TRENDING
        elif pct_change < -_TREND_THRESHOLD_PCT:
            return TrendDirection.DECLINING
        return TrendDirection.STABLE
