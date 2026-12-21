"""Pydantic DTOs for usage forecasting API."""

from typing import Optional

from pydantic import BaseModel, Field


class ForecastResponse(BaseModel):
    """Usage forecast for a specific metric.

    Attributes:
        metric: Metric being forecast (queries_executed, chat_messages, etc.).
        forecast: Predicted daily values for the horizon period.
        trend: Trend direction (trending, declining, stable).
        avg_recent: Average of last 7 days of actual data.
        avg_forecast: Average of forecast values.
        pct_change: Percentage change from recent to forecast.
        horizon_days: Number of days forecast.
        data_points_used: Number of historical data points used.
    """

    metric: str
    forecast: list[float]
    trend: str
    avg_recent: float
    avg_forecast: float
    pct_change: float
    horizon_days: int
    data_points_used: int


class ForecastListResponse(BaseModel):
    """Collection of forecasts for all tracked metrics.

    Attributes:
        org_id: Organization ID.
        forecasts: List of metric forecasts.
        alerts: Trending/declining alerts.
    """

    org_id: str
    forecasts: list[ForecastResponse]
    alerts: list[dict] = Field(default_factory=list)
