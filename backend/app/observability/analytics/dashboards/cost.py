"""
Cost dashboard for analytics.

Provides detailed cost analytics.
"""

from datetime import datetime, timedelta
from typing import Dict, Any, List
import statistics

from app.observability.analytics.repository import (
    ICostBreakdownRepository,
    IDashboardSnapshotRepository,
)


class CostDashboard:
    """
    Dashboard for displaying cost analytics.

    Provides cost breakdowns by model, feature, and user with caching support.
    """

    def __init__(
        self,
        cost_repo: ICostBreakdownRepository,
        snapshot_repo: IDashboardSnapshotRepository,
    ):
        self.cost_repo = cost_repo
        self.snapshot_repo = snapshot_repo

    async def get_cost_overview(
        self,
        org_id: str,
        period_days: int = 7,
    ) -> Dict[str, Any]:
        """
        Get cost overview for a period.

        Args:
            org_id: Organization ID
            period_days: Number of days to look back

        Returns:
            Cost overview dictionary
        """
        # Check for cached snapshot first
        cached = await self.snapshot_repo.get_valid_snapshot(
            org_id=org_id,
            dashboard_type="cost_overview",
        )
        if cached:
            return cached.snapshot_data

        now = datetime.utcnow()
        start = now - timedelta(days=period_days)

        breakdowns = await self.cost_repo.get_breakdowns(
            org_id=org_id,
            period_type="daily",
            start=start,
            end=now,
        )

        total_cost = sum(b.total_cost_usd for b in breakdowns)
        llm_cost = sum(b.llm_cost_usd for b in breakdowns)
        embedding_cost = sum(b.embedding_cost_usd for b in breakdowns)
        storage_cost = sum(b.storage_cost_usd for b in breakdowns)

        return {
            "total_cost": total_cost,
            "llm_cost": llm_cost,
            "embedding_cost": embedding_cost,
            "storage_cost": storage_cost,
        }

    async def get_cost_by_model(
        self,
        org_id: str,
        period_days: int = 7,
    ) -> Dict[str, float]:
        """
        Get cost breakdown by model.

        Args:
            org_id: Organization ID
            period_days: Number of days to look back

        Returns:
            Dictionary mapping model names to costs
        """
        now = datetime.utcnow()
        start = now - timedelta(days=period_days)

        breakdowns = await self.cost_repo.get_breakdowns(
            org_id=org_id,
            period_type="daily",
            start=start,
            end=now,
        )

        by_model: Dict[str, float] = {}
        for breakdown in breakdowns:
            for model, cost in breakdown.cost_by_model.items():
                by_model[model] = by_model.get(model, 0.0) + cost

        return by_model

    async def get_cost_trend(
        self,
        org_id: str,
        period_type: str = "daily",  # noqa: ARG002
        period_days: int = 7,
    ) -> List[Dict[str, Any]]:
        """
        Get cost trend data.

        Args:
            org_id: Organization ID
            period_type: Type of period (daily, weekly, monthly)
            period_days: Number of days to look back

        Returns:
            List of cost trend data points
        """
        now = datetime.utcnow()
        start = now - timedelta(days=period_days)

        breakdowns = await self.cost_repo.get_breakdowns(
            org_id=org_id,
            period_type="daily",
            start=start,
            end=now,
        )

        return [
            {
                "date": b.period_start.isoformat(),
                "cost": b.total_cost_usd,
            }
            for b in breakdowns
        ]

    async def get_projected_cost(
        self,
        org_id: str,
        period_days: int = 7,
    ) -> Dict[str, float]:
        """
        Get projected monthly cost based on recent usage.

        Args:
            org_id: Organization ID
            period_days: Number of days to analyze

        Returns:
            Dictionary with daily average and projected monthly cost
        """
        now = datetime.utcnow()
        start = now - timedelta(days=period_days)

        breakdowns = await self.cost_repo.get_breakdowns(
            org_id=org_id,
            period_type="daily",
            start=start,
            end=now,
        )

        total_cost = sum(b.total_cost_usd for b in breakdowns)
        days = len(breakdowns) if breakdowns else period_days

        daily_average = total_cost / days if days > 0 else 0.0
        projected_monthly = daily_average * 30

        return {
            "daily_average": daily_average,
            "projected_monthly": projected_monthly,
        }

    async def check_budget_threshold(
        self,
        org_id: str,
        budget_usd: float,
        period_days: int = 30,
    ) -> Dict[str, Any]:
        """
        Check if budget threshold is exceeded.

        Args:
            org_id: Organization ID
            budget_usd: Budget amount in USD
            period_days: Period to check

        Returns:
            Budget status dictionary
        """
        now = datetime.utcnow()
        start = now - timedelta(days=period_days)

        breakdowns = await self.cost_repo.get_breakdowns(
            org_id=org_id,
            period_type="daily",
            start=start,
            end=now,
        )

        current_spend = sum(b.total_cost_usd for b in breakdowns)
        percent_used = (current_spend / budget_usd * 100) if budget_usd > 0 else 0.0

        return {
            "current_spend": current_spend,
            "budget": budget_usd,
            "percent_used": percent_used,
            "exceeded": current_spend > budget_usd,
        }

    async def get_cost_anomalies(
        self,
        org_id: str,
        period_days: int = 7,
        threshold_multiplier: float = 3.0,
    ) -> List[Dict[str, Any]]:
        """
        Detect cost anomalies (spikes above normal).

        Args:
            org_id: Organization ID
            period_days: Period to analyze
            threshold_multiplier: Multiple of average to flag as anomaly

        Returns:
            List of anomaly records
        """
        now = datetime.utcnow()
        start = now - timedelta(days=period_days)

        breakdowns = await self.cost_repo.get_breakdowns(
            org_id=org_id,
            period_type="daily",
            start=start,
            end=now,
        )

        if not breakdowns:
            return []

        costs = [b.total_cost_usd for b in breakdowns]
        avg_cost = statistics.mean(costs) if costs else 0.0
        threshold = avg_cost * threshold_multiplier

        anomalies = []
        for breakdown in breakdowns:
            if breakdown.total_cost_usd > threshold:
                anomalies.append({
                    "date": breakdown.period_start,
                    "cost": breakdown.total_cost_usd,
                    "average": avg_cost,
                    "multiplier": breakdown.total_cost_usd / avg_cost if avg_cost > 0 else 0,
                })

        return anomalies
