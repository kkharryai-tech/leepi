"""
Tests for daily aggregator.

TDD: These tests are written FIRST, before implementation.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from datetime import datetime, date, timedelta
from uuid import uuid4

from app.observability.analytics.models import EventType, PeriodType


class TestDailyAggregator:
    """Test DailyAggregator implementation."""

    @pytest.fixture
    def mock_event_repo(self):
        """Create a mock usage event repository."""
        return AsyncMock()

    @pytest.fixture
    def mock_aggregate_repo(self):
        """Create a mock usage aggregate repository."""
        return AsyncMock()

    @pytest.fixture
    def aggregator(self, mock_event_repo, mock_aggregate_repo):
        """Create a DailyAggregator with mocked dependencies."""
        from app.observability.analytics.aggregators.daily import DailyAggregator
        return DailyAggregator(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
        )

    def test_get_period_bounds_today(self, aggregator):
        """Test getting period bounds for today."""
        target_date = date.today()
        start, end = aggregator.get_period_bounds(target_date)

        assert start.date() == target_date
        assert start.hour == 0
        assert start.minute == 0
        assert start.second == 0

        expected_end = target_date + timedelta(days=1)
        assert end.date() == expected_end
        assert end.hour == 0
        assert end.minute == 0

    def test_get_period_bounds_specific_date(self, aggregator):
        """Test getting period bounds for a specific date."""
        target_date = date(2024, 6, 15)
        start, end = aggregator.get_period_bounds(target_date)

        assert start == datetime(2024, 6, 15, 0, 0, 0)
        assert end == datetime(2024, 6, 16, 0, 0, 0)

    @pytest.mark.asyncio
    async def test_aggregate_daily_usage(self, aggregator, mock_event_repo, mock_aggregate_repo, org_id):
        """Test aggregating daily usage."""
        events = [
            MagicMock(
                event_type=EventType.DOCUMENT_UPLOADED,
                storage_bytes=1024,
                tokens_used=0,
                duration_ms=None,
                user_id=str(uuid4()),
            ),
            MagicMock(
                event_type=EventType.DOCUMENT_UPLOADED,
                storage_bytes=2048,
                tokens_used=0,
                duration_ms=None,
                user_id=str(uuid4()),
            ),
            MagicMock(
                event_type=EventType.QUERY_EXECUTED,
                storage_bytes=0,
                tokens_used=1000,
                duration_ms=250,
                user_id=str(uuid4()),
            ),
        ]
        mock_event_repo.get_events.return_value = events
        mock_aggregate_repo.upsert.return_value = MagicMock()

        target_date = date.today()
        result = await aggregator.aggregate(org_id, target_date)

        mock_event_repo.get_events.assert_called_once()
        mock_aggregate_repo.upsert.assert_called_once()

        # Check that aggregate was called with correct values
        call_args = mock_aggregate_repo.upsert.call_args[0][0]
        assert call_args.document_uploads == 2
        assert call_args.queries_executed == 1
        assert call_args.total_tokens_used == 1000

    @pytest.mark.asyncio
    async def test_aggregate_calculates_unique_users(self, aggregator, mock_event_repo, mock_aggregate_repo, org_id):
        """Test that aggregate calculates unique users correctly."""
        user1 = str(uuid4())
        user2 = str(uuid4())

        events = [
            MagicMock(event_type=EventType.QUERY_EXECUTED, storage_bytes=0, tokens_used=100, duration_ms=50, user_id=user1),
            MagicMock(event_type=EventType.QUERY_EXECUTED, storage_bytes=0, tokens_used=100, duration_ms=50, user_id=user1),
            MagicMock(event_type=EventType.QUERY_EXECUTED, storage_bytes=0, tokens_used=100, duration_ms=50, user_id=user2),
        ]
        mock_event_repo.get_events.return_value = events
        mock_aggregate_repo.upsert.return_value = MagicMock()

        await aggregator.aggregate(org_id, date.today())

        call_args = mock_aggregate_repo.upsert.call_args[0][0]
        assert call_args.active_users == 2
        assert set(call_args.unique_users) == {user1, user2}

    @pytest.mark.asyncio
    async def test_aggregate_calculates_avg_latency(self, aggregator, mock_event_repo, mock_aggregate_repo, org_id):
        """Test that aggregate calculates average latency correctly."""
        events = [
            MagicMock(event_type=EventType.QUERY_EXECUTED, storage_bytes=0, tokens_used=100, duration_ms=100, user_id=str(uuid4())),
            MagicMock(event_type=EventType.QUERY_EXECUTED, storage_bytes=0, tokens_used=100, duration_ms=200, user_id=str(uuid4())),
            MagicMock(event_type=EventType.QUERY_EXECUTED, storage_bytes=0, tokens_used=100, duration_ms=300, user_id=str(uuid4())),
        ]
        mock_event_repo.get_events.return_value = events
        mock_aggregate_repo.upsert.return_value = MagicMock()

        await aggregator.aggregate(org_id, date.today())

        call_args = mock_aggregate_repo.upsert.call_args[0][0]
        assert call_args.avg_query_latency_ms == pytest.approx(200.0, rel=0.01)

    @pytest.mark.asyncio
    async def test_aggregate_empty_events(self, aggregator, mock_event_repo, mock_aggregate_repo, org_id):
        """Test aggregating when there are no events."""
        mock_event_repo.get_events.return_value = []
        mock_aggregate_repo.upsert.return_value = MagicMock()

        await aggregator.aggregate(org_id, date.today())

        call_args = mock_aggregate_repo.upsert.call_args[0][0]
        assert call_args.document_uploads == 0
        assert call_args.queries_executed == 0
        assert call_args.total_tokens_used == 0
        assert call_args.active_users == 0

    @pytest.mark.asyncio
    async def test_aggregate_sets_period_type(self, aggregator, mock_event_repo, mock_aggregate_repo, org_id):
        """Test that aggregate sets the correct period type."""
        mock_event_repo.get_events.return_value = []
        mock_aggregate_repo.upsert.return_value = MagicMock()

        await aggregator.aggregate(org_id, date.today())

        call_args = mock_aggregate_repo.upsert.call_args[0][0]
        assert call_args.period_type == PeriodType.DAILY
