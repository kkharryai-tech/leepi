"""
Tests for base aggregator.

TDD: These tests are written FIRST, before implementation.
"""

import pytest
from datetime import datetime
from unittest.mock import MagicMock

from app.observability.analytics.models import PeriodType, EventType


class TestIAggregatorProtocol:
    """Test IAggregator protocol definition."""

    def test_protocol_exists(self):
        """Test that IAggregator protocol is defined."""
        from app.observability.analytics.aggregators.base import IAggregator
        assert IAggregator is not None

    def test_protocol_has_aggregate_method(self):
        """Test that IAggregator has aggregate method."""
        from app.observability.analytics.aggregators.base import IAggregator
        assert hasattr(IAggregator, 'aggregate')

    def test_protocol_has_get_period_bounds_method(self):
        """Test that IAggregator has get_period_bounds method."""
        from app.observability.analytics.aggregators.base import IAggregator
        assert hasattr(IAggregator, 'get_period_bounds')


class TestPeriodBoundaries:
    """Tests for period boundary calculation."""

    def test_period_boundaries_hourly(self):
        """Test hourly period boundary calculation."""
        from app.observability.analytics.aggregators.base import get_period_boundaries

        timestamp = datetime(2024, 1, 15, 14, 35, 22)
        start, end = get_period_boundaries(timestamp, PeriodType.HOURLY)

        assert start == datetime(2024, 1, 15, 14, 0, 0)
        assert end == datetime(2024, 1, 15, 15, 0, 0)

    def test_period_boundaries_daily(self):
        """Test daily period boundary calculation."""
        from app.observability.analytics.aggregators.base import get_period_boundaries

        timestamp = datetime(2024, 1, 15, 14, 35, 22)
        start, end = get_period_boundaries(timestamp, PeriodType.DAILY)

        assert start == datetime(2024, 1, 15, 0, 0, 0)
        assert end == datetime(2024, 1, 16, 0, 0, 0)

    def test_period_boundaries_weekly(self):
        """Test weekly period boundary calculation (week starts Monday)."""
        from app.observability.analytics.aggregators.base import get_period_boundaries

        # January 17, 2024 is a Wednesday
        timestamp = datetime(2024, 1, 17, 14, 35, 22)
        start, end = get_period_boundaries(timestamp, PeriodType.WEEKLY)

        assert start == datetime(2024, 1, 15, 0, 0, 0)  # Monday
        assert end == datetime(2024, 1, 22, 0, 0, 0)  # Next Monday

    def test_period_boundaries_monthly(self):
        """Test monthly period boundary calculation."""
        from app.observability.analytics.aggregators.base import get_period_boundaries

        timestamp = datetime(2024, 1, 15, 14, 35, 22)
        start, end = get_period_boundaries(timestamp, PeriodType.MONTHLY)

        assert start == datetime(2024, 1, 1, 0, 0, 0)
        assert end == datetime(2024, 2, 1, 0, 0, 0)

    def test_period_boundaries_monthly_december(self):
        """Test monthly period boundary for December (year rollover)."""
        from app.observability.analytics.aggregators.base import get_period_boundaries

        timestamp = datetime(2024, 12, 15, 14, 35, 22)
        start, end = get_period_boundaries(timestamp, PeriodType.MONTHLY)

        assert start == datetime(2024, 12, 1, 0, 0, 0)
        assert end == datetime(2025, 1, 1, 0, 0, 0)

    def test_period_boundaries_weekly_monday(self):
        """Test weekly period boundary when timestamp is Monday."""
        from app.observability.analytics.aggregators.base import get_period_boundaries

        timestamp = datetime(2024, 1, 15, 10, 0, 0)  # Monday
        start, end = get_period_boundaries(timestamp, PeriodType.WEEKLY)

        assert start == datetime(2024, 1, 15, 0, 0, 0)
        assert end == datetime(2024, 1, 22, 0, 0, 0)

    def test_period_boundaries_weekly_sunday(self):
        """Test weekly period boundary when timestamp is Sunday."""
        from app.observability.analytics.aggregators.base import get_period_boundaries

        timestamp = datetime(2024, 1, 21, 23, 59, 59)  # Sunday
        start, end = get_period_boundaries(timestamp, PeriodType.WEEKLY)

        assert start == datetime(2024, 1, 15, 0, 0, 0)  # Previous Monday
        assert end == datetime(2024, 1, 22, 0, 0, 0)


class TestAggregationHelpers:
    """Tests for aggregation helper functions."""

    def test_sum_tokens_from_events(self):
        """Test summing tokens from events."""
        from app.observability.analytics.aggregators.base import sum_tokens

        events = [
            MagicMock(tokens_used=100),
            MagicMock(tokens_used=200),
            MagicMock(tokens_used=50),
        ]

        assert sum_tokens(events) == 350

    def test_sum_tokens_empty_list(self):
        """Test summing tokens from empty list."""
        from app.observability.analytics.aggregators.base import sum_tokens

        assert sum_tokens([]) == 0

    def test_sum_storage_from_events(self):
        """Test summing storage bytes from events."""
        from app.observability.analytics.aggregators.base import sum_storage

        events = [
            MagicMock(storage_bytes=1000),
            MagicMock(storage_bytes=2000),
            MagicMock(storage_bytes=500),
        ]

        assert sum_storage(events) == 3500

    def test_sum_storage_empty_list(self):
        """Test summing storage from empty list."""
        from app.observability.analytics.aggregators.base import sum_storage

        assert sum_storage([]) == 0

    def test_sum_cost_from_events(self):
        """Test summing estimated cost from events."""
        from app.observability.analytics.aggregators.base import sum_cost

        events = [
            MagicMock(estimated_cost_usd=0.05),
            MagicMock(estimated_cost_usd=0.10),
            MagicMock(estimated_cost_usd=0.02),
        ]

        result = sum_cost(events)
        assert abs(result - 0.17) < 0.001

    def test_sum_cost_empty_list(self):
        """Test summing cost from empty list."""
        from app.observability.analytics.aggregators.base import sum_cost

        assert sum_cost([]) == 0.0

    def test_count_events_by_type(self):
        """Test counting events by type."""
        from app.observability.analytics.aggregators.base import count_by_type

        events = [
            MagicMock(event_type=EventType.QUERY_EXECUTED),
            MagicMock(event_type=EventType.QUERY_EXECUTED),
            MagicMock(event_type=EventType.SEARCH_EXECUTED),
            MagicMock(event_type=EventType.DOCUMENT_UPLOADED),
        ]

        counts = count_by_type(events)

        assert counts[EventType.QUERY_EXECUTED] == 2
        assert counts[EventType.SEARCH_EXECUTED] == 1
        assert counts[EventType.DOCUMENT_UPLOADED] == 1
        assert counts.get(EventType.CHAT_MESSAGE, 0) == 0

    def test_count_events_by_type_empty(self):
        """Test counting events by type from empty list."""
        from app.observability.analytics.aggregators.base import count_by_type

        assert count_by_type([]) == {}

    def test_count_unique_users(self):
        """Test counting unique users."""
        from app.observability.analytics.aggregators.base import count_unique_users

        events = [
            MagicMock(user_id="user-1"),
            MagicMock(user_id="user-2"),
            MagicMock(user_id="user-1"),
            MagicMock(user_id=None),
            MagicMock(user_id="user-3"),
        ]

        assert count_unique_users(events) == 3

    def test_count_unique_users_empty(self):
        """Test counting unique users from empty list."""
        from app.observability.analytics.aggregators.base import count_unique_users

        assert count_unique_users([]) == 0

    def test_count_unique_users_all_none(self):
        """Test counting unique users when all are None."""
        from app.observability.analytics.aggregators.base import count_unique_users

        events = [
            MagicMock(user_id=None),
            MagicMock(user_id=None),
        ]

        assert count_unique_users(events) == 0


class TestAggregateBuilder:
    """Tests for building UsageAggregate objects."""

    def test_build_aggregate_from_events(self):
        """Test building an aggregate from events."""
        from app.observability.analytics.aggregators.base import build_aggregate

        events = [
            MagicMock(
                event_type=EventType.QUERY_EXECUTED,
                tokens_used=100,
                storage_bytes=0,
                estimated_cost_usd=0.05,
                user_id="user-1",
            ),
            MagicMock(
                event_type=EventType.DOCUMENT_UPLOADED,
                tokens_used=0,
                storage_bytes=5000,
                estimated_cost_usd=0.00,
                user_id="user-2",
            ),
        ]

        org_id = "org-123"
        period_start = datetime(2024, 1, 15, 0, 0, 0)
        period_end = datetime(2024, 1, 16, 0, 0, 0)

        aggregate = build_aggregate(
            org_id=org_id,
            period_type=PeriodType.DAILY,
            period_start=period_start,
            period_end=period_end,
            events=events,
        )

        assert aggregate.organization_id == org_id
        assert aggregate.period_type == PeriodType.DAILY
        assert aggregate.period_start == period_start
        assert aggregate.period_end == period_end
        assert aggregate.total_events == 2
        assert aggregate.total_tokens_used == 100
        assert aggregate.total_storage_bytes == 5000
        assert aggregate.total_cost_usd == 0.05
        assert aggregate.unique_users == 2
        assert aggregate.event_counts[EventType.QUERY_EXECUTED] == 1
        assert aggregate.event_counts[EventType.DOCUMENT_UPLOADED] == 1

    def test_build_aggregate_empty_events(self):
        """Test building an aggregate from empty events."""
        from app.observability.analytics.aggregators.base import build_aggregate

        org_id = "org-123"
        period_start = datetime(2024, 1, 15, 0, 0, 0)
        period_end = datetime(2024, 1, 16, 0, 0, 0)

        aggregate = build_aggregate(
            org_id=org_id,
            period_type=PeriodType.DAILY,
            period_start=period_start,
            period_end=period_end,
            events=[],
        )

        assert aggregate.total_events == 0
        assert aggregate.total_tokens_used == 0
        assert aggregate.unique_users == 0
        assert aggregate.event_counts == {}

    def test_build_aggregate_with_same_user(self):
        """Test building aggregate where events are from same user."""
        from app.observability.analytics.aggregators.base import build_aggregate

        events = [
            MagicMock(
                event_type=EventType.QUERY_EXECUTED,
                tokens_used=100,
                storage_bytes=0,
                estimated_cost_usd=0.05,
                user_id="user-1",
            ),
            MagicMock(
                event_type=EventType.QUERY_EXECUTED,
                tokens_used=150,
                storage_bytes=0,
                estimated_cost_usd=0.07,
                user_id="user-1",
            ),
        ]

        aggregate = build_aggregate(
            org_id="org-123",
            period_type=PeriodType.DAILY,
            period_start=datetime(2024, 1, 15, 0, 0, 0),
            period_end=datetime(2024, 1, 16, 0, 0, 0),
            events=events,
        )

        assert aggregate.unique_users == 1
        assert aggregate.total_tokens_used == 250
        assert aggregate.event_counts[EventType.QUERY_EXECUTED] == 2
