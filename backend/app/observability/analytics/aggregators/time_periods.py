"""
Time period aggregators for analytics.

Provides hourly, daily, weekly, and monthly aggregation of usage events.
"""

from datetime import datetime
from typing import Tuple, List

from app.observability.analytics.models import UsageAggregate, PeriodType
from app.observability.analytics.repository import (
    IUsageEventRepository,
    IUsageAggregateRepository,
)
from app.observability.analytics.aggregators.base import (
    get_period_boundaries,
    build_aggregate,
)


class BaseTimeAggregator:
    """Base class for time-based aggregators."""

    period_type: str = ""

    def __init__(
        self,
        event_repo: IUsageEventRepository,
        aggregate_repo: IUsageAggregateRepository,
    ):
        self.event_repo = event_repo
        self.aggregate_repo = aggregate_repo

    def get_period_bounds(self, timestamp: datetime) -> Tuple[datetime, datetime]:
        """Get the start and end bounds for this aggregator's period type."""
        return get_period_boundaries(timestamp, self.period_type)

    async def aggregate(
        self,
        org_id: str,
        timestamp: datetime,
    ) -> UsageAggregate:
        """
        Aggregate events for a single period.

        Args:
            org_id: Organization ID
            timestamp: Any timestamp within the target period

        Returns:
            The created/updated UsageAggregate
        """
        start, end = self.get_period_bounds(timestamp)

        events = await self.event_repo.get_events(
            org_id=org_id,
            start=start,
            end=end,
            limit=100000,
        )

        aggregate = build_aggregate(
            org_id=org_id,
            period_type=self.period_type,
            period_start=start,
            period_end=end,
            events=events,
        )

        return await self.aggregate_repo.upsert(aggregate)

    async def aggregate_range(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
    ) -> List[UsageAggregate]:
        """
        Aggregate events for multiple periods within a range.

        Args:
            org_id: Organization ID
            start: Start of the range
            end: End of the range

        Returns:
            List of created/updated UsageAggregates
        """
        results = []
        current = start

        while current < end:
            aggregate = await self.aggregate(org_id, current)
            results.append(aggregate)
            _, period_end = self.get_period_bounds(current)
            current = period_end

        return results


class HourlyAggregator(BaseTimeAggregator):
    """Aggregator for hourly time periods."""

    period_type = PeriodType.HOURLY


class DailyAggregator(BaseTimeAggregator):
    """Aggregator for daily time periods."""

    period_type = PeriodType.DAILY


class WeeklyAggregator(BaseTimeAggregator):
    """Aggregator for weekly time periods."""

    period_type = PeriodType.WEEKLY


class MonthlyAggregator(BaseTimeAggregator):
    """Aggregator for monthly time periods."""

    period_type = PeriodType.MONTHLY
