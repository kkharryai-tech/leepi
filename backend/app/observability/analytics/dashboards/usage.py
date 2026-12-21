"""
Usage dashboard for analytics.

Provides detailed usage statistics.
"""

from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional

from app.observability.analytics.repository import (
    IUsageAggregateRepository,
    IUsageEventRepository,
    IDashboardSnapshotRepository,
)
from app.observability.analytics.models import PeriodType, DashboardSnapshot


class UsageDashboard:
    """
    Dashboard for displaying detailed usage analytics.

    Provides token usage, query counts, and user activity breakdowns.
    """

    DASHBOARD_TYPE = "usage_overview"
    CACHE_TTL_MINUTES = 15

    def __init__(
        self,
        event_repo: IUsageEventRepository,
        aggregate_repo: IUsageAggregateRepository,
        snapshot_repo: Optional[IDashboardSnapshotRepository] = None,
    ):
        self.event_repo = event_repo
        self.aggregate_repo = aggregate_repo
        self.snapshot_repo = snapshot_repo

    async def get_usage_breakdown(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
    ) -> Dict[str, Any]:
        """
        Get detailed usage breakdown.

        Args:
            org_id: Organization ID
            start: Start datetime
            end: End datetime

        Returns:
            Usage breakdown dictionary
        """
        aggregates = await self.aggregate_repo.get_for_period(
            org_id=org_id,
            start=start,
            end=end,
        )

        total_tokens = sum(a.total_tokens_used for a in aggregates)
        total_queries = sum(a.queries_executed for a in aggregates)
        total_documents = sum(a.document_uploads for a in aggregates)
        total_chat = sum(a.chat_messages for a in aggregates)
        total_searches = sum(a.searches_executed for a in aggregates)

        return {
            "total_tokens": total_tokens,
            "total_queries": total_queries,
            "total_documents": total_documents,
            "total_chat_messages": total_chat,
            "total_searches": total_searches,
            "breakdown_by_type": {
                "queries": total_queries,
                "documents": total_documents,
                "chat": total_chat,
                "searches": total_searches,
            },
        }

    async def get_usage_time_series(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
    ) -> List[Dict[str, Any]]:
        """
        Get usage time series data.

        Args:
            org_id: Organization ID
            start: Start datetime
            end: End datetime

        Returns:
            List of usage data points
        """
        aggregates = await self.aggregate_repo.get_for_period(
            org_id=org_id,
            start=start,
            end=end,
        )

        return [
            {
                "timestamp": agg.period_start.isoformat(),
                "tokens": agg.total_tokens_used,
                "queries": agg.queries_executed,
                "documents": agg.document_uploads,
                "searches": agg.searches_executed,
            }
            for agg in aggregates
        ]

    async def get_top_users(
        self,
        org_id: str,
        period_days: int = 7,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Get top users by usage.

        Args:
            org_id: Organization ID
            period_days: Number of days to include
            limit: Number of users to return

        Returns:
            List of top users with their usage stats
        """
        end = datetime.utcnow()
        start = end - timedelta(days=period_days)

        events = await self.event_repo.get_events(
            org_id=org_id,
            start=start,
            end=end,
            limit=100000,
        )

        # Aggregate by user
        user_stats: Dict[str, Dict[str, int]] = {}
        for event in events:
            user_id = getattr(event, "user_id", None)
            if user_id:
                if user_id not in user_stats:
                    user_stats[user_id] = {
                        "tokens": 0,
                        "events": 0,
                    }
                user_stats[user_id]["tokens"] += getattr(event, "tokens_used", 0) or 0
                user_stats[user_id]["events"] += 1

        # Sort by tokens and return top users
        sorted_users = sorted(
            user_stats.items(),
            key=lambda x: x[1]["tokens"],
            reverse=True,
        )[:limit]

        return [
            {
                "user_id": user_id,
                "total_tokens": stats["tokens"],
                "total_events": stats["events"],
            }
            for user_id, stats in sorted_users
        ]

    async def generate_snapshot(self, org_id: str) -> Dict[str, Any]:
        """
        Generate a complete usage dashboard snapshot.

        Args:
            org_id: Organization ID

        Returns:
            Complete dashboard data
        """
        now = datetime.utcnow()
        start = now - timedelta(days=7)

        breakdown = await self.get_usage_breakdown(org_id, start, now)
        time_series = await self.get_usage_time_series(org_id, start, now)
        top_users = await self.get_top_users(org_id, period_days=7)

        return {
            "breakdown": breakdown,
            "time_series": time_series,
            "top_users": top_users,
            "generated_at": now.isoformat(),
        }

    async def get_overview(
        self,
        org_id: str,
        period_days: int = 7,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """
        Get usage overview for an organization.

        Args:
            org_id: Organization ID
            period_days: Number of days to include
            use_cache: Whether to use cached snapshot

        Returns:
            Dictionary with usage overview data
        """
        # Try to use cached snapshot
        if use_cache and self.snapshot_repo:
            snapshot = await self.snapshot_repo.get_valid_snapshot(
                org_id=org_id,
                dashboard_type=self.DASHBOARD_TYPE,
            )
            if snapshot:
                return snapshot.snapshot_data

        # Calculate from aggregates
        end = datetime.utcnow()
        start = end - timedelta(days=period_days)

        aggregates = await self.aggregate_repo.get_aggregates(
            org_id=org_id,
            period_type=PeriodType.DAILY,
            start=start,
            end=end,
        )

        result = {
            "total_events": sum(getattr(a, "total_events", 0) for a in aggregates),
            "total_tokens": sum(
                getattr(a, "total_tokens_used", 0) for a in aggregates
            ),
            "total_cost": sum(getattr(a, "total_cost_usd", 0.0) for a in aggregates),
            "active_users": len(
                set(getattr(a, "unique_users", 0) for a in aggregates)
            ),
            "period_days": period_days,
            "generated_at": datetime.utcnow().isoformat(),
        }

        # Cache the result
        if use_cache and self.snapshot_repo:
            await self._cache_snapshot(org_id, result)

        return result

    async def get_trend_data(
        self,
        org_id: str,
        metric: str,
        period_type: str = PeriodType.DAILY,
        period_days: int = 7,
    ) -> List[Dict[str, Any]]:
        """
        Get trend data for charts.

        Args:
            org_id: Organization ID
            metric: Metric to track ('events', 'tokens', 'cost', 'users')
            period_type: Aggregation period type
            period_days: Number of days to include

        Returns:
            List of data points for charting
        """
        end = datetime.utcnow()
        start = end - timedelta(days=period_days)

        aggregates = await self.aggregate_repo.get_aggregates(
            org_id=org_id,
            period_type=period_type,
            start=start,
            end=end,
        )

        metric_map = {
            "events": "total_events",
            "tokens": "total_tokens_used",
            "cost": "total_cost_usd",
            "users": "unique_users",
        }

        attr_name = metric_map.get(metric, "total_events")

        return [
            {
                "date": getattr(agg, "period_start", None),
                "value": getattr(agg, attr_name, 0),
            }
            for agg in aggregates
        ]

    async def get_breakdown_by_event_type(
        self,
        org_id: str,
        period_days: int = 7,
    ) -> Dict[str, int]:
        """
        Get breakdown of events by type.

        Args:
            org_id: Organization ID
            period_days: Number of days to include

        Returns:
            Dictionary mapping event types to counts
        """
        end = datetime.utcnow()
        start = end - timedelta(days=period_days)

        aggregates = await self.aggregate_repo.get_aggregates(
            org_id=org_id,
            period_type=PeriodType.DAILY,
            start=start,
            end=end,
        )

        # Combine event counts from all aggregates
        total_counts: Dict[str, int] = {}
        for agg in aggregates:
            event_counts = getattr(agg, "event_counts", {}) or {}
            for event_type, count in event_counts.items():
                total_counts[event_type] = total_counts.get(event_type, 0) + count

        return total_counts

    async def get_hourly_distribution(
        self,
        org_id: str,
        period_days: int = 7,
    ) -> Dict[int, int]:
        """
        Get hourly distribution of events.

        Args:
            org_id: Organization ID
            period_days: Number of days to include

        Returns:
            Dictionary mapping hour (0-23) to event count
        """
        end = datetime.utcnow()
        start = end - timedelta(days=period_days)

        events = await self.event_repo.get_events(
            org_id=org_id,
            start=start,
            end=end,
            limit=100000,
        )

        # Count events by hour
        hourly_counts = {hour: 0 for hour in range(24)}
        for event in events:
            timestamp = getattr(event, "event_timestamp", None)
            if timestamp:
                hourly_counts[timestamp.hour] += 1

        return hourly_counts

    async def get_period_comparison(
        self,
        org_id: str,
        period_days: int = 7,
    ) -> Dict[str, Any]:
        """
        Compare current period with previous period.

        Args:
            org_id: Organization ID
            period_days: Number of days in each period

        Returns:
            Dictionary with current, previous, and change data
        """
        now = datetime.utcnow()
        current_start = now - timedelta(days=period_days)
        previous_start = current_start - timedelta(days=period_days)

        # Get current period aggregates
        current_aggregates = await self.aggregate_repo.get_aggregates(
            org_id=org_id,
            period_type=PeriodType.DAILY,
            start=current_start,
            end=now,
        )

        # Get previous period aggregates
        previous_aggregates = await self.aggregate_repo.get_aggregates(
            org_id=org_id,
            period_type=PeriodType.DAILY,
            start=previous_start,
            end=current_start,
        )

        current_events = sum(getattr(a, "total_events", 0) for a in current_aggregates)
        current_tokens = sum(
            getattr(a, "total_tokens_used", 0) for a in current_aggregates
        )

        previous_events = sum(
            getattr(a, "total_events", 0) for a in previous_aggregates
        )
        previous_tokens = sum(
            getattr(a, "total_tokens_used", 0) for a in previous_aggregates
        )

        def calc_change(current: float, previous: float) -> float:
            if previous == 0:
                return 100.0 if current > 0 else 0.0
            return ((current - previous) / previous) * 100

        return {
            "current": {
                "events": current_events,
                "tokens": current_tokens,
            },
            "previous": {
                "events": previous_events,
                "tokens": previous_tokens,
            },
            "change_percent": {
                "events": calc_change(current_events, previous_events),
                "tokens": calc_change(current_tokens, previous_tokens),
            },
        }

    async def invalidate_cache(
        self,
        org_id: str,
        dashboard_type: Optional[str] = None,
    ) -> None:
        """
        Invalidate cached dashboard snapshot.

        Args:
            org_id: Organization ID
            dashboard_type: Optional specific dashboard type to invalidate
        """
        if self.snapshot_repo:
            await self.snapshot_repo.delete_snapshot(
                org_id=org_id,
                dashboard_type=dashboard_type or self.DASHBOARD_TYPE,
            )

    async def _cache_snapshot(
        self,
        org_id: str,
        snapshot_data: Dict[str, Any],
    ) -> None:
        """Cache a dashboard snapshot."""
        if not self.snapshot_repo:
            return

        snapshot = DashboardSnapshot(
            organization_id=org_id,
            dashboard_type=self.DASHBOARD_TYPE,
            data=snapshot_data,
            generated_at=datetime.utcnow(),
            valid_until=datetime.utcnow() + timedelta(minutes=self.CACHE_TTL_MINUTES),
        )
        await self.snapshot_repo.upsert(snapshot)
