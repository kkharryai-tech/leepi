"""
Base aggregator protocol for analytics.

Defines the interface for all data aggregators.
"""

from typing import Protocol, Tuple, List, Dict, Any
from datetime import datetime, timedelta
from collections import defaultdict
from dataclasses import dataclass, field

from app.observability.analytics.models import PeriodType, UsageAggregate


@dataclass
class AggregateResult:
    """
    Result object for build_aggregate function.

    This is a simple dataclass for computing aggregate statistics.
    It's separate from the SQLAlchemy UsageAggregate model to allow
    for flexible intermediate computations.
    """

    organization_id: str
    period_type: str
    period_start: datetime
    period_end: datetime
    total_events: int = 0
    total_tokens_used: int = 0
    total_storage_bytes: int = 0
    total_cost_usd: float = 0.0
    unique_users: int = 0
    event_counts: Dict[str, int] = field(default_factory=dict)


class IAggregator(Protocol):
    """Protocol for analytics aggregators."""

    def get_period_bounds(self, timestamp: datetime) -> Tuple[datetime, datetime]:
        """
        Get the start and end datetime bounds for a period.

        Args:
            timestamp: The target timestamp

        Returns:
            Tuple of (start_datetime, end_datetime)
        """
        ...

    async def aggregate(self, org_id: str, timestamp: datetime) -> UsageAggregate:
        """
        Aggregate data for the specified period.

        Args:
            org_id: Organization ID
            timestamp: The target timestamp for aggregation

        Returns:
            The created/updated UsageAggregate
        """
        ...


def get_period_boundaries(timestamp: datetime, period_type: str) -> Tuple[datetime, datetime]:
    """
    Calculate period boundaries for a given timestamp.

    Args:
        timestamp: The reference timestamp
        period_type: Type of period (hourly, daily, weekly, monthly)

    Returns:
        Tuple of (start, end) datetime
    """
    if period_type == PeriodType.HOURLY:
        start = timestamp.replace(minute=0, second=0, microsecond=0)
        end = start + timedelta(hours=1)
    elif period_type == PeriodType.DAILY:
        start = timestamp.replace(hour=0, minute=0, second=0, microsecond=0)
        end = start + timedelta(days=1)
    elif period_type == PeriodType.WEEKLY:
        # Week starts on Monday
        days_since_monday = timestamp.weekday()
        start = (timestamp - timedelta(days=days_since_monday)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        end = start + timedelta(weeks=1)
    elif period_type == PeriodType.MONTHLY:
        start = timestamp.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        # Calculate next month
        if timestamp.month == 12:
            end = start.replace(year=timestamp.year + 1, month=1)
        else:
            end = start.replace(month=timestamp.month + 1)
    else:
        raise ValueError(f"Unknown period type: {period_type}")

    return start, end


def sum_tokens(events: List[Any]) -> int:
    """Sum tokens_used from a list of events."""
    return sum(e.tokens_used for e in events)


def sum_storage(events: List[Any]) -> int:
    """Sum storage_bytes from a list of events."""
    return sum(e.storage_bytes for e in events)


def sum_cost(events: List[Any]) -> float:
    """Sum estimated_cost_usd from a list of events."""
    return sum(e.estimated_cost_usd for e in events)


def count_by_type(events: List[Any]) -> Dict[str, int]:
    """Count events by their event_type."""
    counts: Dict[str, int] = defaultdict(int)
    for e in events:
        counts[e.event_type] += 1
    return dict(counts)


def count_unique_users(events: List[Any]) -> int:
    """Count unique non-null user_ids from events."""
    user_ids = {e.user_id for e in events if e.user_id is not None}
    return len(user_ids)


def build_aggregate(
    org_id: str,
    period_type: str,
    period_start: datetime,
    period_end: datetime,
    events: List[Any],
) -> AggregateResult:
    """
    Build an AggregateResult from a list of events.

    Args:
        org_id: Organization ID
        period_type: Type of aggregation period
        period_start: Start of the period
        period_end: End of the period
        events: List of usage events to aggregate

    Returns:
        AggregateResult object with computed statistics
    """
    return AggregateResult(
        organization_id=org_id,
        period_type=period_type,
        period_start=period_start,
        period_end=period_end,
        total_events=len(events),
        total_tokens_used=sum_tokens(events),
        total_storage_bytes=sum_storage(events),
        total_cost_usd=sum_cost(events),
        unique_users=count_unique_users(events),
        event_counts=count_by_type(events),
    )
