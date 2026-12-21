"""
Tests for time period aggregators (hourly, daily, weekly, monthly).

TDD: These tests are written FIRST, before implementation.
"""

import pytest
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from app.observability.analytics.models import (
    UsageEvent,
    UsageAggregate,
    PeriodType,
    EventType,
)


@pytest.fixture
def mock_event_repo():
    """Create a mock event repository."""
    return AsyncMock()


@pytest.fixture
def mock_aggregate_repo():
    """Create a mock aggregate repository."""
    return AsyncMock()


@pytest.fixture
def sample_events():
    """Create sample usage events."""
    org_id = "org-123"
    base_time = datetime(2024, 1, 15, 10, 30, 0)

    return [
        MagicMock(
            id=str(uuid4()),
            organization_id=org_id,
            user_id="user-1",
            event_type=EventType.QUERY_EXECUTED,
            tokens_used=100,
            storage_bytes=0,
            estimated_cost_usd=0.05,
            event_timestamp=base_time,
        ),
        MagicMock(
            id=str(uuid4()),
            organization_id=org_id,
            user_id="user-2",
            event_type=EventType.DOCUMENT_UPLOADED,
            tokens_used=0,
            storage_bytes=5000,
            estimated_cost_usd=0.0,
            event_timestamp=base_time + timedelta(minutes=15),
        ),
        MagicMock(
            id=str(uuid4()),
            organization_id=org_id,
            user_id="user-1",
            event_type=EventType.SEARCH_EXECUTED,
            tokens_used=50,
            storage_bytes=0,
            estimated_cost_usd=0.02,
            event_timestamp=base_time + timedelta(minutes=30),
        ),
    ]


class TestHourlyAggregator:
    """Tests for HourlyAggregator."""

    @pytest.mark.asyncio
    async def test_aggregate_hour(self, mock_event_repo, mock_aggregate_repo, sample_events):
        """Test aggregating events for a single hour."""
        from app.observability.analytics.aggregators.time_periods import HourlyAggregator

        mock_event_repo.get_events.return_value = sample_events
        mock_aggregate_repo.upsert.return_value = MagicMock()

        aggregator = HourlyAggregator(mock_event_repo, mock_aggregate_repo)
        timestamp = datetime(2024, 1, 15, 10, 0, 0)

        result = await aggregator.aggregate(
            org_id="org-123",
            timestamp=timestamp,
        )

        assert result is not None
        mock_event_repo.get_events.assert_called_once()
        mock_aggregate_repo.upsert.assert_called_once()

    @pytest.mark.asyncio
    async def test_aggregate_hour_no_events(self, mock_event_repo, mock_aggregate_repo):
        """Test aggregating when no events exist."""
        from app.observability.analytics.aggregators.time_periods import HourlyAggregator

        mock_event_repo.get_events.return_value = []
        mock_aggregate_repo.upsert.return_value = MagicMock()

        aggregator = HourlyAggregator(mock_event_repo, mock_aggregate_repo)

        result = await aggregator.aggregate(
            org_id="org-123",
            timestamp=datetime(2024, 1, 15, 10, 0, 0),
        )

        assert result is not None
        # Aggregate should still be created even with no events
        mock_aggregate_repo.upsert.assert_called_once()

    def test_get_period_bounds_hourly(self):
        """Test hourly period bounds calculation."""
        from app.observability.analytics.aggregators.time_periods import HourlyAggregator

        aggregator = HourlyAggregator(MagicMock(), MagicMock())
        timestamp = datetime(2024, 1, 15, 14, 35, 22)

        start, end = aggregator.get_period_bounds(timestamp)

        assert start == datetime(2024, 1, 15, 14, 0, 0)
        assert end == datetime(2024, 1, 15, 15, 0, 0)

    @pytest.mark.asyncio
    async def test_aggregate_multiple_hours(self, mock_event_repo, mock_aggregate_repo, sample_events):
        """Test aggregating across multiple hours."""
        from app.observability.analytics.aggregators.time_periods import HourlyAggregator

        mock_event_repo.get_events.return_value = sample_events
        mock_aggregate_repo.upsert.return_value = MagicMock()

        aggregator = HourlyAggregator(mock_event_repo, mock_aggregate_repo)

        results = await aggregator.aggregate_range(
            org_id="org-123",
            start=datetime(2024, 1, 15, 8, 0, 0),
            end=datetime(2024, 1, 15, 12, 0, 0),
        )

        # Should aggregate 4 hours (8, 9, 10, 11)
        assert mock_event_repo.get_events.call_count == 4


class TestDailyAggregator:
    """Tests for DailyAggregator."""

    @pytest.mark.asyncio
    async def test_aggregate_day(self, mock_event_repo, mock_aggregate_repo, sample_events):
        """Test aggregating events for a single day."""
        from app.observability.analytics.aggregators.time_periods import DailyAggregator

        mock_event_repo.get_events.return_value = sample_events
        mock_aggregate_repo.upsert.return_value = MagicMock()

        aggregator = DailyAggregator(mock_event_repo, mock_aggregate_repo)

        result = await aggregator.aggregate(
            org_id="org-123",
            timestamp=datetime(2024, 1, 15, 10, 0, 0),
        )

        assert result is not None
        mock_event_repo.get_events.assert_called_once()

    def test_get_period_bounds_daily(self):
        """Test daily period bounds calculation."""
        from app.observability.analytics.aggregators.time_periods import DailyAggregator

        aggregator = DailyAggregator(MagicMock(), MagicMock())
        timestamp = datetime(2024, 1, 15, 14, 35, 22)

        start, end = aggregator.get_period_bounds(timestamp)

        assert start == datetime(2024, 1, 15, 0, 0, 0)
        assert end == datetime(2024, 1, 16, 0, 0, 0)

    @pytest.mark.asyncio
    async def test_aggregate_multiple_days(self, mock_event_repo, mock_aggregate_repo, sample_events):
        """Test aggregating across multiple days."""
        from app.observability.analytics.aggregators.time_periods import DailyAggregator

        mock_event_repo.get_events.return_value = sample_events
        mock_aggregate_repo.upsert.return_value = MagicMock()

        aggregator = DailyAggregator(mock_event_repo, mock_aggregate_repo)

        results = await aggregator.aggregate_range(
            org_id="org-123",
            start=datetime(2024, 1, 10, 0, 0, 0),
            end=datetime(2024, 1, 15, 0, 0, 0),
        )

        # Should aggregate 5 days (10, 11, 12, 13, 14)
        assert mock_event_repo.get_events.call_count == 5


class TestWeeklyAggregator:
    """Tests for WeeklyAggregator."""

    @pytest.mark.asyncio
    async def test_aggregate_week(self, mock_event_repo, mock_aggregate_repo, sample_events):
        """Test aggregating events for a single week."""
        from app.observability.analytics.aggregators.time_periods import WeeklyAggregator

        mock_event_repo.get_events.return_value = sample_events
        mock_aggregate_repo.upsert.return_value = MagicMock()

        aggregator = WeeklyAggregator(mock_event_repo, mock_aggregate_repo)

        result = await aggregator.aggregate(
            org_id="org-123",
            timestamp=datetime(2024, 1, 17, 10, 0, 0),  # Wednesday
        )

        assert result is not None
        mock_event_repo.get_events.assert_called_once()

    def test_get_period_bounds_weekly(self):
        """Test weekly period bounds calculation."""
        from app.observability.analytics.aggregators.time_periods import WeeklyAggregator

        aggregator = WeeklyAggregator(MagicMock(), MagicMock())
        timestamp = datetime(2024, 1, 17, 14, 35, 22)  # Wednesday

        start, end = aggregator.get_period_bounds(timestamp)

        assert start == datetime(2024, 1, 15, 0, 0, 0)  # Monday
        assert end == datetime(2024, 1, 22, 0, 0, 0)  # Next Monday

    def test_get_period_bounds_weekly_monday(self):
        """Test weekly period bounds when timestamp is Monday."""
        from app.observability.analytics.aggregators.time_periods import WeeklyAggregator

        aggregator = WeeklyAggregator(MagicMock(), MagicMock())
        timestamp = datetime(2024, 1, 15, 10, 0, 0)  # Monday

        start, end = aggregator.get_period_bounds(timestamp)

        assert start == datetime(2024, 1, 15, 0, 0, 0)
        assert end == datetime(2024, 1, 22, 0, 0, 0)

    @pytest.mark.asyncio
    async def test_aggregate_multiple_weeks(self, mock_event_repo, mock_aggregate_repo, sample_events):
        """Test aggregating across multiple weeks."""
        from app.observability.analytics.aggregators.time_periods import WeeklyAggregator

        mock_event_repo.get_events.return_value = sample_events
        mock_aggregate_repo.upsert.return_value = MagicMock()

        aggregator = WeeklyAggregator(mock_event_repo, mock_aggregate_repo)

        results = await aggregator.aggregate_range(
            org_id="org-123",
            start=datetime(2024, 1, 1, 0, 0, 0),
            end=datetime(2024, 1, 22, 0, 0, 0),
        )

        # Should aggregate 3 weeks
        assert mock_event_repo.get_events.call_count == 3


class TestMonthlyAggregator:
    """Tests for MonthlyAggregator."""

    @pytest.mark.asyncio
    async def test_aggregate_month(self, mock_event_repo, mock_aggregate_repo, sample_events):
        """Test aggregating events for a single month."""
        from app.observability.analytics.aggregators.time_periods import MonthlyAggregator

        mock_event_repo.get_events.return_value = sample_events
        mock_aggregate_repo.upsert.return_value = MagicMock()

        aggregator = MonthlyAggregator(mock_event_repo, mock_aggregate_repo)

        result = await aggregator.aggregate(
            org_id="org-123",
            timestamp=datetime(2024, 1, 15, 10, 0, 0),
        )

        assert result is not None
        mock_event_repo.get_events.assert_called_once()

    def test_get_period_bounds_monthly(self):
        """Test monthly period bounds calculation."""
        from app.observability.analytics.aggregators.time_periods import MonthlyAggregator

        aggregator = MonthlyAggregator(MagicMock(), MagicMock())
        timestamp = datetime(2024, 1, 15, 14, 35, 22)

        start, end = aggregator.get_period_bounds(timestamp)

        assert start == datetime(2024, 1, 1, 0, 0, 0)
        assert end == datetime(2024, 2, 1, 0, 0, 0)

    def test_get_period_bounds_monthly_december(self):
        """Test monthly period bounds for December."""
        from app.observability.analytics.aggregators.time_periods import MonthlyAggregator

        aggregator = MonthlyAggregator(MagicMock(), MagicMock())
        timestamp = datetime(2024, 12, 15, 14, 35, 22)

        start, end = aggregator.get_period_bounds(timestamp)

        assert start == datetime(2024, 12, 1, 0, 0, 0)
        assert end == datetime(2025, 1, 1, 0, 0, 0)

    @pytest.mark.asyncio
    async def test_aggregate_multiple_months(self, mock_event_repo, mock_aggregate_repo, sample_events):
        """Test aggregating across multiple months."""
        from app.observability.analytics.aggregators.time_periods import MonthlyAggregator

        mock_event_repo.get_events.return_value = sample_events
        mock_aggregate_repo.upsert.return_value = MagicMock()

        aggregator = MonthlyAggregator(mock_event_repo, mock_aggregate_repo)

        results = await aggregator.aggregate_range(
            org_id="org-123",
            start=datetime(2024, 1, 1, 0, 0, 0),
            end=datetime(2024, 4, 1, 0, 0, 0),
        )

        # Should aggregate 3 months (Jan, Feb, Mar)
        assert mock_event_repo.get_events.call_count == 3


class TestAggregatorFactory:
    """Tests for aggregator factory."""

    def test_create_hourly_aggregator(self, mock_event_repo, mock_aggregate_repo):
        """Test creating hourly aggregator via factory."""
        from app.observability.analytics.aggregators.factory import create_aggregator

        aggregator = create_aggregator(
            period_type=PeriodType.HOURLY,
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
        )

        from app.observability.analytics.aggregators.time_periods import HourlyAggregator
        assert isinstance(aggregator, HourlyAggregator)

    def test_create_daily_aggregator(self, mock_event_repo, mock_aggregate_repo):
        """Test creating daily aggregator via factory."""
        from app.observability.analytics.aggregators.factory import create_aggregator

        aggregator = create_aggregator(
            period_type=PeriodType.DAILY,
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
        )

        from app.observability.analytics.aggregators.time_periods import DailyAggregator
        assert isinstance(aggregator, DailyAggregator)

    def test_create_weekly_aggregator(self, mock_event_repo, mock_aggregate_repo):
        """Test creating weekly aggregator via factory."""
        from app.observability.analytics.aggregators.factory import create_aggregator

        aggregator = create_aggregator(
            period_type=PeriodType.WEEKLY,
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
        )

        from app.observability.analytics.aggregators.time_periods import WeeklyAggregator
        assert isinstance(aggregator, WeeklyAggregator)

    def test_create_monthly_aggregator(self, mock_event_repo, mock_aggregate_repo):
        """Test creating monthly aggregator via factory."""
        from app.observability.analytics.aggregators.factory import create_aggregator

        aggregator = create_aggregator(
            period_type=PeriodType.MONTHLY,
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
        )

        from app.observability.analytics.aggregators.time_periods import MonthlyAggregator
        assert isinstance(aggregator, MonthlyAggregator)

    def test_create_invalid_period_type(self, mock_event_repo, mock_aggregate_repo):
        """Test creating aggregator with invalid period type."""
        from app.observability.analytics.aggregators.factory import create_aggregator

        with pytest.raises(ValueError):
            create_aggregator(
                period_type="invalid",
                event_repo=mock_event_repo,
                aggregate_repo=mock_aggregate_repo,
            )
