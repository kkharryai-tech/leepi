"""Usage forecast service — loads daily aggregates, runs exponential smoothing.

Reads from existing UsageAggregate table (period_type='daily'), forecasts
queries, chats, searches, and uploads. Generates trending/declining alerts.
"""

from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.intelligence.prediction.forecaster import (
    TrendDirection,
    UsageForecaster,
)
from app.observability.analytics.models import UsageAggregate
from app.platform.logging import get_logger

logger = get_logger(__name__)

# Metrics to forecast from UsageAggregate columns
_FORECAST_METRICS = [
    "queries_executed",
    "chat_messages",
    "searches_executed",
    "document_uploads",
]

# How many days of history to load
_HISTORY_DAYS = 30


class UsageForecastService:
    """Generates usage forecasts from daily aggregate data.

    Attributes:
        _session: Async SQLAlchemy session.
        _horizon: Forecast horizon in days.
    """

    def __init__(
        self,
        session: AsyncSession,
        horizon: int = 7,
    ) -> None:
        self._session = session
        self._horizon = horizon
        self._forecaster = UsageForecaster(horizon=horizon)

    async def _load_daily_aggregates(
        self, org_id: str, days: int = _HISTORY_DAYS
    ) -> list:
        """Load daily UsageAggregate rows for the last N days.

        Args:
            org_id: Organization ID.
            days: Number of days of history.

        Returns:
            List of UsageAggregate rows ordered by period_start ascending.
        """
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        stmt = (
            select(UsageAggregate)
            .where(
                UsageAggregate.organization_id == org_id,
                UsageAggregate.period_type == "daily",
                UsageAggregate.period_start >= cutoff,
            )
            .order_by(UsageAggregate.period_start.asc())
        )
        result = await self._session.execute(stmt)
        return result.scalars().all()

    async def get_forecasts(self, org_id: str) -> dict:
        """Generate forecasts for all tracked metrics.

        Args:
            org_id: Organization ID.

        Returns:
            Dict with forecasts list and alerts.
        """
        aggregates = await self._load_daily_aggregates(org_id)

        forecasts = []
        alerts = []

        for metric in _FORECAST_METRICS:
            # Extract time series for this metric
            values = [getattr(agg, metric, 0) for agg in aggregates]

            # Run forecast
            result = self._forecaster.forecast(values)

            forecast_entry = {
                "metric": metric,
                "forecast": result["forecast"],
                "trend": result["trend"],
                "avg_recent": result["avg_recent"],
                "avg_forecast": result["avg_forecast"],
                "pct_change": result["pct_change"],
                "horizon_days": self._horizon,
                "data_points_used": len(values),
            }
            forecasts.append(forecast_entry)

            # Generate alert for non-stable trends
            if result["trend"] != TrendDirection.STABLE:
                alerts.append({
                    "metric": metric,
                    "trend": result["trend"],
                    "pct_change": result["pct_change"],
                    "avg_recent": result["avg_recent"],
                    "avg_forecast": result["avg_forecast"],
                })

        logger.info(
            f"forecasts_generated org_id={org_id} "
            f"metrics={len(forecasts)} alerts={len(alerts)} "
            f"data_points={len(aggregates)}"
        )

        return {
            "org_id": org_id,
            "forecasts": forecasts,
            "alerts": alerts,
        }
