"""Tests for usage forecast service."""

import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock, MagicMock

from app.features.intelligence.prediction.service import UsageForecastService


# ── Helpers ──────────────────────────────────────────────────────────

def _make_aggregate(period_start: datetime, queries: int = 10, chats: int = 5,
                    searches: int = 3, uploads: int = 1):
    """Create a mock UsageAggregate row."""
    agg = MagicMock()
    agg.period_start = period_start
    agg.queries_executed = queries
    agg.chat_messages = chats
    agg.searches_executed = searches
    agg.document_uploads = uploads
    return agg


def _daily_aggregates(n_days: int = 14, base_queries: int = 50):
    """Generate n_days of mock daily aggregates."""
    now = datetime.now(timezone.utc)
    return [
        _make_aggregate(
            period_start=now - timedelta(days=n_days - i),
            queries=base_queries + i * 2,  # slight upward trend
            chats=20 + i,
            searches=15,
            uploads=3,
        )
        for i in range(n_days)
    ]


@pytest.fixture
def mock_session():
    return AsyncMock()


@pytest.fixture
def service(mock_session):
    return UsageForecastService(session=mock_session)


# ── Tests ────────────────────────────────────────────────────────────

class TestGetForecasts:
    """Test forecast generation from aggregate data."""

    @pytest.mark.asyncio
    async def test_returns_forecasts_for_all_metrics(self, service, mock_session):
        aggregates = _daily_aggregates(14)
        service._load_daily_aggregates = AsyncMock(return_value=aggregates)

        result = await service.get_forecasts("org1")

        assert result["org_id"] == "org1"
        metrics = [f["metric"] for f in result["forecasts"]]
        assert "queries_executed" in metrics
        assert "chat_messages" in metrics
        assert "searches_executed" in metrics
        assert "document_uploads" in metrics

    @pytest.mark.asyncio
    async def test_forecast_has_7_day_horizon(self, service, mock_session):
        aggregates = _daily_aggregates(14)
        service._load_daily_aggregates = AsyncMock(return_value=aggregates)

        result = await service.get_forecasts("org1")

        for f in result["forecasts"]:
            assert len(f["forecast"]) == 7
            assert f["horizon_days"] == 7

    @pytest.mark.asyncio
    async def test_data_points_used_matches_input(self, service, mock_session):
        aggregates = _daily_aggregates(14)
        service._load_daily_aggregates = AsyncMock(return_value=aggregates)

        result = await service.get_forecasts("org1")

        for f in result["forecasts"]:
            assert f["data_points_used"] == 14

    @pytest.mark.asyncio
    async def test_empty_data_returns_zero_forecasts(self, service, mock_session):
        service._load_daily_aggregates = AsyncMock(return_value=[])

        result = await service.get_forecasts("org1")

        assert len(result["forecasts"]) == 4
        for f in result["forecasts"]:
            assert all(v == 0.0 for v in f["forecast"])

    @pytest.mark.asyncio
    async def test_alerts_generated_for_trending_metrics(self, service, mock_session):
        """Trending or declining metrics should generate alerts."""
        # Strong upward trend
        now = datetime.now(timezone.utc)
        aggregates = [
            _make_aggregate(
                period_start=now - timedelta(days=14 - i),
                queries=10 + i * 10,  # 10, 20, 30... strong trend
                chats=5,
                searches=5,
                uploads=1,
            )
            for i in range(14)
        ]
        service._load_daily_aggregates = AsyncMock(return_value=aggregates)

        result = await service.get_forecasts("org1")

        # Should have at least one alert for the trending queries
        trending_alerts = [
            a for a in result["alerts"]
            if a["metric"] == "queries_executed"
        ]
        assert len(trending_alerts) >= 1
        assert trending_alerts[0]["trend"] in ("trending", "declining")


class TestCustomHorizon:
    """Test custom forecast horizon."""

    @pytest.mark.asyncio
    async def test_custom_horizon_14_days(self, mock_session):
        service = UsageForecastService(session=mock_session, horizon=14)
        aggregates = _daily_aggregates(21)
        service._load_daily_aggregates = AsyncMock(return_value=aggregates)

        result = await service.get_forecasts("org1")

        for f in result["forecasts"]:
            assert len(f["forecast"]) == 14
            assert f["horizon_days"] == 14
