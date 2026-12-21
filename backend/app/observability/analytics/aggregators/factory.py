"""
Factory for creating aggregators.

Provides a unified interface for creating the appropriate aggregator based on period type.
"""

from app.observability.analytics.models import PeriodType
from app.observability.analytics.repository import (
    IUsageEventRepository,
    IUsageAggregateRepository,
)
from app.observability.analytics.aggregators.base import IAggregator
from app.observability.analytics.aggregators.time_periods import (
    HourlyAggregator,
    DailyAggregator,
    WeeklyAggregator,
    MonthlyAggregator,
)


def create_aggregator(
    period_type: str,
    event_repo: IUsageEventRepository,
    aggregate_repo: IUsageAggregateRepository,
) -> IAggregator:
    """
    Create an aggregator for the specified period type.

    Args:
        period_type: Type of aggregation period (hourly, daily, weekly, monthly)
        event_repo: Repository for usage events
        aggregate_repo: Repository for usage aggregates

    Returns:
        The appropriate aggregator instance

    Raises:
        ValueError: If period_type is not recognized
    """
    aggregators = {
        PeriodType.HOURLY: HourlyAggregator,
        PeriodType.DAILY: DailyAggregator,
        PeriodType.WEEKLY: WeeklyAggregator,
        PeriodType.MONTHLY: MonthlyAggregator,
    }

    aggregator_class = aggregators.get(period_type)
    if aggregator_class is None:
        raise ValueError(f"Unknown period type: {period_type}")

    return aggregator_class(event_repo, aggregate_repo)
