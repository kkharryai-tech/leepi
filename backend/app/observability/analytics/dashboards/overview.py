"""
Overview dashboard for analytics.

Provides a high-level summary of analytics data.
"""

from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional

from app.observability.analytics.repository import (
    IUsageAggregateRepository,
    IUsageEventRepository,
)


class OverviewDashboard:
    """
    Dashboard for displaying overview analytics.

    Provides summary statistics, time series data, and recent activity.
    """

    def __init__(
        self,
        aggregate_repo: IUsageAggregateRepository,
        event_repo: IUsageEventRepository,
    ):
        self.aggregate_repo = aggregate_repo
        self.event_repo = event_repo

    async def get_summary(self, org_id: str) -> Dict[str, Any]:
        """
        Get summary statistics for an organization.

        Args:
            org_id: Organization ID

        Returns:
            Dictionary with summary statistics
        """
        latest = await self.aggregate_repo.get_latest(org_id)

        if not latest:
            return {
                "total_tokens": 0,
                "total_cost": 0.0,
                "query_count": 0,
                "document_count": 0,
                "active_users": 0,
            }

        return {
            "total_tokens": getattr(latest, "total_tokens_used", 0),
            "total_cost": getattr(latest, "total_cost_usd", 0.0),
            "query_count": getattr(latest, "queries_executed", 0),
            "document_count": getattr(latest, "document_uploads", 0),
            "active_users": getattr(latest, "active_users", 0),
        }

    async def get_time_series(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
    ) -> List[Dict[str, Any]]:
        """
        Get time series data for an organization.

        Args:
            org_id: Organization ID
            start: Start datetime
            end: End datetime

        Returns:
            List of data points
        """
        aggregates = await self.aggregate_repo.get_for_period(
            org_id=org_id,
            start=start,
            end=end,
        )

        return [
            {
                "timestamp": agg.period_start.isoformat(),
                "tokens": getattr(agg, "total_tokens_used", 0),
                "queries": getattr(agg, "queries_executed", 0),
                "cost": getattr(agg, "total_cost_usd", 0.0),
            }
            for agg in aggregates
        ]

    async def get_recent_activity(
        self,
        org_id: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Get recent activity for an organization.

        Args:
            org_id: Organization ID
            limit: Maximum number of events to return

        Returns:
            List of recent events
        """
        events = await self.event_repo.get_recent(org_id=org_id, limit=limit)

        return [
            {
                "event_type": event.event_type,
                "timestamp": event.event_timestamp.isoformat(),
                "user_id": event.user_id,
            }
            for event in events
        ]

    async def generate_snapshot(self, org_id: str) -> Dict[str, Any]:
        """
        Generate a complete dashboard snapshot.

        Args:
            org_id: Organization ID

        Returns:
            Complete dashboard data
        """
        now = datetime.utcnow()
        start = now - timedelta(days=7)

        summary = await self.get_summary(org_id)
        time_series = await self.get_time_series(org_id, start, now)
        recent_activity = await self.get_recent_activity(org_id)

        return {
            "summary": summary,
            "time_series": time_series,
            "recent_activity": recent_activity,
            "generated_at": now.isoformat(),
        }
