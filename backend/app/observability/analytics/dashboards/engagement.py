"""
Engagement dashboard for analytics.

Provides user engagement analytics.
"""

from datetime import datetime, timedelta
from typing import Dict, Any, List

from app.observability.analytics.repository import (
    IUserEngagementRepository,
    IUsageEventRepository,
)


class EngagementDashboard:
    """
    Dashboard for displaying user engagement analytics.

    Provides engagement scores, session data, and user activity patterns.
    """

    def __init__(
        self,
        engagement_repo: IUserEngagementRepository,
        event_repo: IUsageEventRepository,
    ):
        self.engagement_repo = engagement_repo
        self.event_repo = event_repo

    async def get_engagement_summary(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
    ) -> Dict[str, Any]:
        """
        Get engagement summary for a period.

        Args:
            org_id: Organization ID
            start: Start datetime
            end: End datetime

        Returns:
            Engagement summary dictionary
        """
        engagements = await self.engagement_repo.get_for_period(
            org_id=org_id,
            start=start.date(),
            end=end.date(),
        )

        if not engagements:
            return {
                "total_sessions": 0,
                "total_queries": 0,
                "total_documents": 0,
                "avg_engagement_score": 0.0,
                "active_users": 0,
            }

        total_sessions = sum(e.sessions for e in engagements)
        total_queries = sum(e.queries for e in engagements)
        total_documents = sum(e.documents_uploaded for e in engagements)
        avg_score = sum(e.engagement_score for e in engagements) / len(engagements)
        active_users = len(set(e.user_id for e in engagements))

        return {
            "total_sessions": total_sessions,
            "total_queries": total_queries,
            "total_documents": total_documents,
            "avg_engagement_score": avg_score,
            "active_users": active_users,
        }

    async def get_top_engaged_users(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Get top engaged users.

        Args:
            org_id: Organization ID
            start: Start datetime
            end: End datetime
            limit: Number of users to return

        Returns:
            List of top engaged users
        """
        engagements = await self.engagement_repo.get_for_period(
            org_id=org_id,
            start=start.date(),
            end=end.date(),
        )

        # Aggregate by user
        user_stats: Dict[str, Dict[str, Any]] = {}
        for eng in engagements:
            if eng.user_id not in user_stats:
                user_stats[eng.user_id] = {
                    "sessions": 0,
                    "queries": 0,
                    "score_sum": 0.0,
                    "count": 0,
                }
            user_stats[eng.user_id]["sessions"] += eng.sessions
            user_stats[eng.user_id]["queries"] += eng.queries
            user_stats[eng.user_id]["score_sum"] += eng.engagement_score
            user_stats[eng.user_id]["count"] += 1

        # Calculate average score and sort
        sorted_users = sorted(
            [
                {
                    "user_id": user_id,
                    "total_sessions": stats["sessions"],
                    "total_queries": stats["queries"],
                    "avg_engagement_score": stats["score_sum"] / stats["count"],
                }
                for user_id, stats in user_stats.items()
            ],
            key=lambda x: x["avg_engagement_score"],
            reverse=True,
        )[:limit]

        return sorted_users

    async def get_engagement_time_series(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
    ) -> List[Dict[str, Any]]:
        """
        Get engagement time series data.

        Args:
            org_id: Organization ID
            start: Start datetime
            end: End datetime

        Returns:
            List of engagement data points
        """
        engagements = await self.engagement_repo.get_for_period(
            org_id=org_id,
            start=start.date(),
            end=end.date(),
        )

        # Group by date
        by_date: Dict[str, Dict[str, Any]] = {}
        for eng in engagements:
            date_str = eng.date.isoformat()
            if date_str not in by_date:
                by_date[date_str] = {
                    "sessions": 0,
                    "queries": 0,
                    "score_sum": 0.0,
                    "count": 0,
                }
            by_date[date_str]["sessions"] += eng.sessions
            by_date[date_str]["queries"] += eng.queries
            by_date[date_str]["score_sum"] += eng.engagement_score
            by_date[date_str]["count"] += 1

        return [
            {
                "date": date_str,
                "sessions": stats["sessions"],
                "queries": stats["queries"],
                "avg_engagement_score": stats["score_sum"] / stats["count"] if stats["count"] > 0 else 0,
            }
            for date_str, stats in sorted(by_date.items())
        ]

    async def generate_snapshot(self, org_id: str) -> Dict[str, Any]:
        """
        Generate a complete engagement dashboard snapshot.

        Args:
            org_id: Organization ID

        Returns:
            Complete dashboard data
        """
        now = datetime.utcnow()
        start = now - timedelta(days=7)

        summary = await self.get_engagement_summary(org_id, start, now)
        top_users = await self.get_top_engaged_users(org_id, start, now)
        time_series = await self.get_engagement_time_series(org_id, start, now)

        return {
            "summary": summary,
            "top_users": top_users,
            "time_series": time_series,
            "generated_at": now.isoformat(),
        }
