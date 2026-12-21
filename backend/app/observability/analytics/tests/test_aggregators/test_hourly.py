"""
Tests for hourly aggregator.

TDD: These tests are written FIRST, before implementation.
"""

import pytest
from datetime import datetime, date
from unittest.mock import AsyncMock, MagicMock

from app.observability.analytics.models import PeriodType, EventType


@pytest.fixture
def mock_event_repo():
    """Create a mock event repository."""
    return AsyncMock()


@pytest.fixture
def mock_aggregate_repo():
    """Create a mock aggregate repository."""
    return AsyncMock()


class TestHourlyAggregator:
    """Tests for HourlyAggregator."""

    def test_get_period_bounds(self, mock_event_repo, mock_aggregate_repo):
        """Test hourly period boundary calculation."""
        from app.observability.analytics.aggregators.hourly import HourlyAggregator

        aggregator = HourlyAggregator(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
        )

        timestamp = datetime(2024, 1, 15, 14, 35, 22)
        start, end = aggregator.get_period_bounds(timestamp)

        assert start == datetime(2024, 1, 15, 14, 0, 0)
        assert end == datetime(2024, 1, 15, 15, 0, 0)

    def test_get_period_bounds_midnight(self, mock_event_repo, mock_aggregate_repo):
        """Test hourly boundary at midnight."""
        from app.observability.analytics.aggregators.hourly import HourlyAggregator

        aggregator = HourlyAggregator(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
        )

        timestamp = datetime(2024, 1, 15, 0, 30, 0)
        start, end = aggregator.get_period_bounds(timestamp)

        assert start == datetime(2024, 1, 15, 0, 0, 0)
        assert end == datetime(2024, 1, 15, 1, 0, 0)

    def test_get_period_bounds_end_of_day(self, mock_event_repo, mock_aggregate_repo):
        """Test hourly boundary at end of day."""
        from app.observability.analytics.aggregators.hourly import HourlyAggregator

        aggregator = HourlyAggregator(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
        )

        timestamp = datetime(2024, 1, 15, 23, 45, 0)
        start, end = aggregator.get_period_bounds(timestamp)

        assert start == datetime(2024, 1, 15, 23, 0, 0)
        assert end == datetime(2024, 1, 16, 0, 0, 0)

    @pytest.mark.asyncio
    async def test_aggregate_with_events(self, mock_event_repo, mock_aggregate_repo):
        """Test aggregating events for an hour."""
        from app.observability.analytics.aggregators.hourly import HourlyAggregator

        # Create proper mock events with actual values (not MagicMock)
        event1 = MagicMock()
        event1.event_type = EventType.QUERY_EXECUTED
        event1.tokens_used = 100
        event1.storage_bytes = 0
        event1.estimated_cost_usd = 0.05
        event1.user_id = "user-1"
        event1.duration_ms = 150

        event2 = MagicMock()
        event2.event_type = EventType.QUERY_EXECUTED
        event2.tokens_used = 150
        event2.storage_bytes = 0
        event2.estimated_cost_usd = 0.07
        event2.user_id = "user-2"
        event2.duration_ms = 200

        mock_event_repo.get_events.return_value = [event1, event2]
        mock_aggregate_repo.upsert.return_value = MagicMock(id="agg-123")

        aggregator = HourlyAggregator(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
        )

        result = await aggregator.aggregate(
            org_id="org-123",
            target_datetime=datetime(2024, 1, 15, 14, 0, 0),
        )

        assert result is not None
        mock_event_repo.get_events.assert_called_once()
        mock_aggregate_repo.upsert.assert_called_once()

    @pytest.mark.asyncio
    async def test_aggregate_empty_period(self, mock_event_repo, mock_aggregate_repo):
        """Test aggregating when no events exist."""
        from app.observability.analytics.aggregators.hourly import HourlyAggregator

        mock_event_repo.get_events.return_value = []
        mock_aggregate_repo.upsert.return_value = MagicMock(id="agg-123")

        aggregator = HourlyAggregator(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
        )

        result = await aggregator.aggregate(
            org_id="org-123",
            target_datetime=datetime(2024, 1, 15, 14, 0, 0),
        )

        assert result is not None
        mock_aggregate_repo.upsert.assert_called_once()


class TestWeeklyAggregator:
    """Tests for WeeklyAggregator."""

    def test_get_period_bounds(self, mock_event_repo, mock_aggregate_repo):
        """Test weekly period boundary calculation."""
        from app.observability.analytics.aggregators.weekly import WeeklyAggregator

        aggregator = WeeklyAggregator(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
        )

        # January 17, 2024 is Wednesday
        timestamp = datetime(2024, 1, 17, 14, 35, 22)
        start, end = aggregator.get_period_bounds(timestamp.date())

        # Should return Monday to next Monday
        assert start == datetime(2024, 1, 15, 0, 0, 0)  # Monday
        assert end == datetime(2024, 1, 22, 0, 0, 0)  # Next Monday

    def test_get_period_bounds_monday(self, mock_event_repo, mock_aggregate_repo):
        """Test weekly boundary when timestamp is Monday."""
        from app.observability.analytics.aggregators.weekly import WeeklyAggregator

        aggregator = WeeklyAggregator(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
        )

        timestamp = date(2024, 1, 15)  # Monday
        start, end = aggregator.get_period_bounds(timestamp)

        assert start == datetime(2024, 1, 15, 0, 0, 0)
        assert end == datetime(2024, 1, 22, 0, 0, 0)

    def test_get_period_bounds_sunday(self, mock_event_repo, mock_aggregate_repo):
        """Test weekly boundary when timestamp is Sunday."""
        from app.observability.analytics.aggregators.weekly import WeeklyAggregator

        aggregator = WeeklyAggregator(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
        )

        timestamp = date(2024, 1, 21)  # Sunday
        start, end = aggregator.get_period_bounds(timestamp)

        assert start == datetime(2024, 1, 15, 0, 0, 0)
        assert end == datetime(2024, 1, 22, 0, 0, 0)

    @pytest.mark.asyncio
    async def test_aggregate_with_events(self, mock_event_repo, mock_aggregate_repo):
        """Test aggregating events for a week."""
        from app.observability.analytics.aggregators.weekly import WeeklyAggregator

        # Create proper mock event with actual values
        event1 = MagicMock()
        event1.event_type = EventType.QUERY_EXECUTED
        event1.tokens_used = 500
        event1.storage_bytes = 0
        event1.estimated_cost_usd = 0.25
        event1.user_id = "user-1"
        event1.duration_ms = 200

        mock_event_repo.get_events.return_value = [event1]
        mock_aggregate_repo.upsert.return_value = MagicMock(id="agg-123")

        aggregator = WeeklyAggregator(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
        )

        result = await aggregator.aggregate(
            org_id="org-123",
            target_date=date(2024, 1, 15),
        )

        assert result is not None


class TestMonthlyAggregator:
    """Tests for MonthlyAggregator."""

    def test_get_period_bounds(self, mock_event_repo, mock_aggregate_repo):
        """Test monthly period boundary calculation."""
        from app.observability.analytics.aggregators.monthly import MonthlyAggregator

        aggregator = MonthlyAggregator(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
        )

        timestamp = datetime(2024, 1, 15, 14, 35, 22)
        start, end = aggregator.get_period_bounds(timestamp.date())

        assert start == datetime(2024, 1, 1, 0, 0, 0)
        assert end == datetime(2024, 2, 1, 0, 0, 0)

    def test_get_period_bounds_december(self, mock_event_repo, mock_aggregate_repo):
        """Test monthly boundary for December (year rollover)."""
        from app.observability.analytics.aggregators.monthly import MonthlyAggregator

        aggregator = MonthlyAggregator(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
        )

        timestamp = date(2024, 12, 15)
        start, end = aggregator.get_period_bounds(timestamp)

        assert start == datetime(2024, 12, 1, 0, 0, 0)
        assert end == datetime(2025, 1, 1, 0, 0, 0)

    def test_get_period_bounds_february_leap_year(self, mock_event_repo, mock_aggregate_repo):
        """Test monthly boundary for February in leap year."""
        from app.observability.analytics.aggregators.monthly import MonthlyAggregator

        aggregator = MonthlyAggregator(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
        )

        timestamp = date(2024, 2, 15)  # 2024 is a leap year
        start, end = aggregator.get_period_bounds(timestamp)

        assert start == datetime(2024, 2, 1, 0, 0, 0)
        assert end == datetime(2024, 3, 1, 0, 0, 0)

    @pytest.mark.asyncio
    async def test_aggregate_with_events(self, mock_event_repo, mock_aggregate_repo):
        """Test aggregating events for a month."""
        from app.observability.analytics.aggregators.monthly import MonthlyAggregator

        # Create proper mock event with actual values
        event1 = MagicMock()
        event1.event_type = EventType.DOCUMENT_UPLOADED
        event1.tokens_used = 0
        event1.storage_bytes = 10000
        event1.estimated_cost_usd = 0.01
        event1.user_id = "user-1"
        event1.duration_ms = None

        mock_event_repo.get_events.return_value = [event1]
        mock_aggregate_repo.upsert.return_value = MagicMock(id="agg-123")

        aggregator = MonthlyAggregator(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
        )

        result = await aggregator.aggregate(
            org_id="org-123",
            target_date=date(2024, 1, 1),
        )

        assert result is not None
