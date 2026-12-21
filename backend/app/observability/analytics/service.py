"""
Analytics service.

Provides the main entry point for analytics functionality.
"""

from datetime import datetime, timedelta
from typing import Dict, Any, List, Protocol, Optional, Union
from io import StringIO

from app.observability.analytics.repository import (
    IUsageEventRepository,
    IUsageAggregateRepository,
    ICostBreakdownRepository,
    IUserEngagementRepository,
    IDashboardSnapshotRepository,
)
from app.observability.analytics.models import UsageAggregate, PeriodType
from app.observability.analytics.exporters import CSVExporter, JSONExporter, PDFExporter


class IAnalyticsService(Protocol):
    """Protocol for analytics service."""

    async def get_usage_summary(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
    ) -> Dict[str, Any]:
        """Get usage summary for a period."""
        ...

    async def get_cost_summary(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
    ) -> Dict[str, Any]:
        """Get cost summary for a period."""
        ...

    async def get_dashboard_data(
        self,
        org_id: str,
        dashboard_type: str,
        period_days: int = 7,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """Get dashboard data."""
        ...

    async def export_data(
        self,
        org_id: str,
        export_type: str,
        format: str,
        start: datetime,
        end: datetime,
    ) -> Union[str, bytes]:
        """Export analytics data."""
        ...

    async def run_aggregation(
        self,
        org_id: str,
        period_type: str,
        target_date: datetime,
    ) -> UsageAggregate:
        """Run aggregation for a period."""
        ...

    async def invalidate_cache(self, org_id: str) -> None:
        """Invalidate dashboard cache."""
        ...

    async def generate_report(
        self,
        org_id: str,
        title: str,
        start: datetime,
        end: datetime,
    ) -> bytes:
        """Generate a PDF report."""
        ...

    async def get_trend_data(
        self,
        org_id: str,
        metric: str,
        period_type: str,
        period_days: int,
    ) -> List[Dict[str, Any]]:
        """Get trend data for charts."""
        ...

    async def get_top_users(
        self,
        org_id: str,
        period_days: int = 7,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Get top users by usage."""
        ...

    async def check_budget(
        self,
        org_id: str,
        budget_usd: float,
        period_days: int = 30,
    ) -> Dict[str, Any]:
        """Check budget status."""
        ...

    async def run_aggregation_range(
        self,
        org_id: str,
        period_type: str,
        start: datetime,
        end: datetime,
    ) -> List[UsageAggregate]:
        """Run aggregation for a date range."""
        ...

    # Get daily usage statistics.
    async def get_daily_usage_stats(
        self,
        org_id: str,
        period_days: int = 7,
    ) -> List[Dict[str, Any]]:
        """Get daily usage statistics."""
        ...

    # Get active sessions with stats.
    async def get_active_sessions_stats(
        self,
        org_id: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Get active sessions with stats."""
        ...

    # Get popular documents by query count.
    async def get_popular_documents_stats(
        self,
        org_id: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Get popular documents by query count."""
        ...


class AnalyticsService:
    """
    Analytics service implementation.

    Provides high-level analytics operations including summaries,
    dashboards, exports, and reporting.
    """

    def __init__(
        self,
        event_repo: IUsageEventRepository,
        aggregate_repo: IUsageAggregateRepository,
        cost_repo: ICostBreakdownRepository,
        engagement_repo: IUserEngagementRepository,
        snapshot_repo: IDashboardSnapshotRepository,
    ):
        """
        Initialize the analytics service.

        Args:
            event_repo: Repository for usage events
            aggregate_repo: Repository for usage aggregates
            cost_repo: Repository for cost breakdowns
            engagement_repo: Repository for user engagement
            snapshot_repo: Repository for dashboard snapshots
        """
        self.event_repo = event_repo
        self.aggregate_repo = aggregate_repo
        self.cost_repo = cost_repo
        self.engagement_repo = engagement_repo
        self.snapshot_repo = snapshot_repo

        # Initialize exporters
        self.csv_exporter = CSVExporter()
        self.json_exporter = JSONExporter()
        self.pdf_exporter = PDFExporter()

    async def get_usage_summary(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
    ) -> Dict[str, Any]:
        """
        Get usage summary for a period.

        Args:
            org_id: Organization ID
            start: Start datetime
            end: End datetime

        Returns:
            Usage summary dictionary
        """
        aggregates = await self.aggregate_repo.get_aggregates(
            org_id=org_id,
            period_type=PeriodType.DAILY,
            start=start,
            end=end,
        )

        total_events = sum(getattr(a, "queries_executed", 0) for a in aggregates)
        total_tokens = sum(getattr(a, "total_tokens_used", 0) for a in aggregates)
        total_storage = sum(getattr(a, "storage_added_bytes", 0) for a in aggregates)
        total_cost = sum(getattr(a, "total_cost_usd", 0.0) for a in aggregates)

        # Collect unique users
        unique_users = set()
        for agg in aggregates:
            users = getattr(agg, "unique_users", None) or []
            if isinstance(users, int):
                unique_users.add(users)
            else:
                unique_users.update(users)

        return {
            "total_events": total_events,
            "total_tokens": total_tokens,
            "total_storage_bytes": total_storage,
            "total_cost": total_cost,
            "unique_users": len(unique_users),
            "period_start": start.isoformat(),
            "period_end": end.isoformat(),
        }

    async def get_cost_summary(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
    ) -> Dict[str, Any]:
        """
        Get cost summary for a period.

        Args:
            org_id: Organization ID
            start: Start datetime
            end: End datetime

        Returns:
            Cost summary dictionary
        """
        breakdowns = await self.cost_repo.get_breakdowns(
            org_id=org_id,
            period_type="daily",
            start=start,
            end=end,
        )

        total_cost = 0.0
        llm_cost = 0.0
        embedding_cost = 0.0
        storage_cost = 0.0

        for b in breakdowns:
            by_feature = getattr(b, "costs_by_feature", {}) or {}
            llm_cost += by_feature.get("rag", 0.0) + by_feature.get("chat", 0.0)
            embedding_cost += by_feature.get("embedding", 0.0)
            storage_cost += by_feature.get("storage", 0.0)
            
            # Sum up everything for total
            total_cost += sum(by_feature.values())

        # Aggregate cost by model
        cost_by_model: Dict[str, float] = {}
        for breakdown in breakdowns:
            by_model = getattr(breakdown, "cost_by_model", {}) or {}
            for model, cost in by_model.items():
                cost_by_model[model] = cost_by_model.get(model, 0.0) + cost

        return {
            "total_cost": total_cost,
            "llm_cost": llm_cost,
            "embedding_cost": embedding_cost,
            "storage_cost": storage_cost,
            "cost_by_model": cost_by_model,
            "period_start": start.isoformat(),
            "period_end": end.isoformat(),
        }

    async def get_dashboard_data(
        self,
        org_id: str,
        dashboard_type: str,
        period_days: int = 7,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """
        Get dashboard data.

        Args:
            org_id: Organization ID
            dashboard_type: Type of dashboard (overview, usage, cost)
            period_days: Number of days to include
            force_refresh: Whether to force a fresh computation

        Returns:
            Dashboard data dictionary
        """
        if force_refresh:
            await self.invalidate_cache(org_id)
            # Run aggregation for the period to ensure fresh data
            # We run it for each day in the period
            end = datetime.utcnow()
            for i in range(period_days + 1):
                target_date = end - timedelta(days=i)
                await self.run_aggregation(org_id, "daily", target_date)

        # Check for cached snapshot
        if not force_refresh:
            snapshot = await self.snapshot_repo.get_valid_snapshot(
                org_id=org_id,
                dashboard_type=dashboard_type,
            )
            if snapshot:
                return getattr(snapshot, "data", {}) or getattr(snapshot, "snapshot_data", {})

        # Generate fresh data
        end = datetime.utcnow()
        start = end - timedelta(days=period_days)

        if dashboard_type == "overview":
            usage = await self.get_usage_summary(org_id, start, end)
            cost = await self.get_cost_summary(org_id, start, end)
            return {
                "overview": {
                    "usage": usage,
                    "cost": cost,
                },
            }
        elif dashboard_type == "usage":
            return {"usage": await self.get_usage_summary(org_id, start, end)}
        elif dashboard_type == "cost":
            return {"cost": await self.get_cost_summary(org_id, start, end)}
        else:
            return {}

    async def export_data(
        self,
        org_id: str,
        export_type: str,
        format: str,
        start: datetime,
        end: datetime,
    ) -> Union[str, bytes]:
        """
        Export analytics data.

        Args:
            org_id: Organization ID
            export_type: Type of data to export (events, aggregates, costs)
            format: Export format (csv, json)
            start: Start datetime
            end: End datetime

        Returns:
            Exported data as string or bytes
        """
        if export_type == "events":
            events = await self.event_repo.get_events(
                org_id=org_id,
                start=start,
                end=end,
                limit=100000,
            )

            if format == "csv":
                return self.csv_exporter.export_events(events)
            elif format == "json":
                return self.json_exporter.export_events(events)

        elif export_type == "aggregates":
            aggregates = await self.aggregate_repo.get_aggregates(
                org_id=org_id,
                period_type=PeriodType.DAILY,
                start=start,
                end=end,
            )

            if format == "csv":
                return self.csv_exporter.export_aggregates(aggregates)
            elif format == "json":
                return self.json_exporter.export_aggregates(aggregates)

        elif export_type == "costs":
            breakdowns = await self.cost_repo.get_breakdowns(
                org_id=org_id,
                period_type="daily",
                start=start,
                end=end,
            )

            if format == "csv":
                return self.csv_exporter.export_cost_breakdowns(breakdowns)
            elif format == "json":
                return self.json_exporter.export_cost_breakdowns(breakdowns)

        return ""

    async def run_aggregation(
        self,
        org_id: str,
        period_type: str,
        target_date: datetime,
    ) -> UsageAggregate:
        """
        Run aggregation for a specific period.

        Args:
            org_id: Organization ID
            period_type: Type of period (hourly, daily, weekly, monthly)
            target_date: Target date for aggregation

        Returns:
            The created/updated aggregate
        """
        # Determine period boundaries
        if period_type == "hourly":
            start = target_date.replace(minute=0, second=0, microsecond=0)
            end = start + timedelta(hours=1)
        elif period_type == "daily":
            start = target_date.replace(hour=0, minute=0, second=0, microsecond=0)
            end = start + timedelta(days=1)
        elif period_type == "weekly":
            # Start of week (Monday)
            start = target_date.replace(hour=0, minute=0, second=0, microsecond=0)
            start = start - timedelta(days=start.weekday())
            end = start + timedelta(weeks=1)
        else:  # monthly
            start = target_date.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
            # Next month
            if start.month == 12:
                end = start.replace(year=start.year + 1, month=1)
            else:
                end = start.replace(month=start.month + 1)

        # Get events for the period
        events = await self.event_repo.get_events(
            org_id=org_id,
            start=start,
            end=end,
            limit=100000,
        )

        # Aggregate the events by type
        queries_executed = sum(
            1 for e in events if getattr(e, "event_type", "") == "query_executed"
        )
        documents_uploaded = sum(
            1 for e in events if getattr(e, "event_type", "") == "document_uploaded"
        )
        documents_processed = sum(
            1 for e in events if getattr(e, "event_type", "") == "document_processed"
        )
        chat_messages = sum(
            1 for e in events if getattr(e, "event_type", "") == "chat_message"
        )
        searches_executed = sum(
            1 for e in events if getattr(e, "event_type", "") == "search_executed"
        )
        total_tokens = sum(getattr(e, "tokens_used", 0) or 0 for e in events)
        storage_added = sum(getattr(e, "storage_bytes", 0) or 0 for e in events)
        total_cost = sum(getattr(e, "estimated_cost_usd", 0.0) or 0.0 for e in events)
        unique_users = list(set(
            getattr(e, "user_id", None)
            for e in events
            if getattr(e, "user_id", None)
        ))

        # Create aggregate
        aggregate = UsageAggregate(
            organization_id=org_id,
            period_type=period_type,
            period_start=start,
            period_end=end,
            document_uploads=documents_uploaded,
            documents_processed=documents_processed,
            queries_executed=queries_executed,
            chat_messages=chat_messages,
            searches_executed=searches_executed,
            total_tokens_used=total_tokens,
            storage_added_bytes=storage_added,
            total_cost_usd=total_cost,
            unique_users=unique_users,
            active_users=len(unique_users),
        )

        # Save the aggregate
        await self.aggregate_repo.upsert(aggregate)

        # Also create cost breakdown
        from app.observability.analytics.models import CostBreakdown
        import uuid
        
        costs_by_model = {}
        costs_by_feature = {"rag": 0.0, "chat": 0.0, "search": 0.0, "embedding": 0.0, "storage": 0.0}
        costs_by_user = {}
        tokens_by_model = {}
        
        for event in events:
            cost = getattr(event, "estimated_cost_usd", 0.0) or 0.0
            tokens = getattr(event, "tokens_used", 0) or 0
            user_id = getattr(event, "user_id", None)
            event_type = getattr(event, "event_type", "")
            metadata = getattr(event, "metadata_json", {}) or {}
            model = metadata.get("model", "unknown")
            
            costs_by_model[model] = costs_by_model.get(model, 0.0) + cost
            tokens_by_model[model] = tokens_by_model.get(model, 0) + tokens
            
            if user_id:
                costs_by_user[user_id] = costs_by_user.get(user_id, 0.0) + cost
                
            if event_type == "query_executed":
                costs_by_feature["rag"] += cost
            elif event_type == "chat_message":
                costs_by_feature["chat"] += cost
            elif event_type == "search_executed":
                costs_by_feature["search"] += cost
            elif event_type == "document_processed":
                costs_by_feature["embedding"] += cost
            elif event_type == "document_uploaded":
                costs_by_feature["storage"] += cost
                
        cost_breakdown = CostBreakdown(
            id=str(uuid.uuid4()),
            organization_id=org_id,
            period_type=period_type,
            period_start=start,
            costs_by_model=costs_by_model,
            costs_by_feature=costs_by_feature,
            costs_by_user=costs_by_user,
            tokens_by_model=tokens_by_model,
        )
        await self.cost_repo.upsert(cost_breakdown)

        return aggregate

    async def invalidate_cache(self, org_id: str) -> None:
        """
        Invalidate all dashboard caches for an organization.

        Args:
            org_id: Organization ID
        """
        await self.snapshot_repo.delete_all_snapshots(org_id=org_id)

    async def generate_report(
        self,
        org_id: str,
        title: str,
        start: datetime,
        end: datetime,
        include_costs: bool = True,
    ) -> bytes:
        """
        Generate a PDF report.

        Args:
            org_id: Organization ID
            title: Report title
            start: Start datetime
            end: End datetime
            include_costs: Whether to include cost breakdown

        Returns:
            PDF content as bytes
        """
        # Get data for the report
        aggregates = await self.aggregate_repo.get_aggregates(
            org_id=org_id,
            period_type=PeriodType.DAILY,
            start=start,
            end=end,
        )

        cost_breakdowns = None
        if include_costs:
            cost_breakdowns = await self.cost_repo.get_breakdowns(
                org_id=org_id,
                period_type="daily",
                start=start,
                end=end,
            )

        # Generate PDF
        return self.pdf_exporter.export_report(
            aggregates=aggregates,
            title=title,
            org_id=org_id,
            cost_breakdowns=cost_breakdowns,
            start_date=start,
            end_date=end,
        )

    async def get_trend_data(
        self,
        org_id: str,
        metric: str,
        period_type: str,
        period_days: int,
    ) -> List[Dict[str, Any]]:
        """
        Get trend data for charts.

        Args:
            org_id: Organization ID
            metric: Metric to track (events, tokens, cost, users)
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
            "events": "queries_executed",
            "tokens": "total_tokens_used",
            "cost": "total_cost_usd",
            "users": "active_users",
        }

        attr_name = metric_map.get(metric, "queries_executed")

        return [
            {
                "date": getattr(agg, "period_start", None),
                "value": getattr(agg, attr_name, 0),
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
        Get top users by token usage.

        Args:
            org_id: Organization ID
            period_days: Number of days to include
            limit: Maximum number of users to return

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
                        "queries": 0,
                    }
                user_stats[user_id]["tokens"] += getattr(event, "tokens_used", 0) or 0
                if getattr(event, "event_type", "") == "query_executed":
                    user_stats[user_id]["queries"] += 1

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
                "query_count": stats["queries"],
            }
            for user_id, stats in sorted_users
        ]

    async def check_budget(
        self,
        org_id: str,
        budget_usd: float,
        period_days: int = 30,
    ) -> Dict[str, Any]:
        """
        Check budget status for an organization.

        Args:
            org_id: Organization ID
            budget_usd: Budget amount in USD
            period_days: Period to check

        Returns:
            Budget status dictionary
        """
        end = datetime.utcnow()
        start = end - timedelta(days=period_days)

        breakdowns = await self.cost_repo.get_breakdowns(
            org_id=org_id,
            period_type="daily",
            start=start,
            end=end,
        )

        current_spend = sum(getattr(b, "total_cost_usd", 0.0) for b in breakdowns)
        percent_used = (current_spend / budget_usd * 100) if budget_usd > 0 else 0.0

        return {
            "current_spend": current_spend,
            "budget": budget_usd,
            "percent_used": percent_used,
            "exceeded": current_spend > budget_usd,
        }

    async def run_aggregation_range(
        self,
        org_id: str,
        period_type: str,
        start: datetime,
        end: datetime,
    ) -> List[UsageAggregate]:
        """
        Run aggregation for a date range.

        Args:
            org_id: Organization ID
            period_type: Type of period (hourly, daily, weekly, monthly)
            start: Start datetime
            end: End datetime

        Returns:
            List of created aggregates
        """
        results = []
        current = start

        if period_type == "hourly":
            delta = timedelta(hours=1)
        elif period_type == "daily":
            delta = timedelta(days=1)
        elif period_type == "weekly":
            delta = timedelta(weeks=1)
        else:  # monthly - approximate
            delta = timedelta(days=30)

        while current < end:
            aggregate = await self.run_aggregation(
                org_id=org_id,
                period_type=period_type,
                target_date=current,
            )
            results.append(aggregate)
            current += delta

        return results

    async def get_daily_usage_stats(
        self,
        org_id: str,
        period_days: int = 7,
    ) -> List[Dict[str, Any]]:
        """Get daily usage statistics."""
        end = datetime.utcnow()
        start = end - timedelta(days=period_days)

        aggregates = await self.aggregate_repo.get_aggregates(
            org_id=org_id,
            period_type=PeriodType.DAILY,
            start=start,
            end=end,
        )

        # Create a map for easy lookup
        agg_map = {a.period_start.date(): a for a in aggregates}

        data = []
        for i in range(period_days):
            current_date = (start + timedelta(days=i)).date()
            agg = agg_map.get(current_date)
            data.append({
                "date": current_date.strftime("%Y-%m-%d"),
                "queries": getattr(agg, "queries_executed", 0) if agg else 0,
                "tokens": getattr(agg, "total_tokens_used", 0) if agg else 0,
                "cost": getattr(agg, "total_cost_usd", 0.0) if agg else 0.0,
            })
        return data

    async def get_active_sessions_stats(
        self,
        org_id: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Get active sessions with stats."""
        # Query recent chat events
        end = datetime.utcnow()
        start = end - timedelta(days=30)

        events = await self.event_repo.get_events(
            org_id=org_id,
            start=start,
            end=end,
            event_types=["chat_message"],
            limit=1000,
        )

        # Group by session_id (resource_id)
        sessions = {}
        for event in events:
            sid = event.resource_id
            if not sid:
                continue
            if sid not in sessions:
                sessions[sid] = {
                    "id": sid,
                    "query_count": 0,
                    "token_count": 0,
                    "last_active": event.event_timestamp,
                }
            sessions[sid]["query_count"] += 1
            sessions[sid]["token_count"] += event.tokens_used
            if event.event_timestamp > sessions[sid]["last_active"]:
                sessions[sid]["last_active"] = event.event_timestamp

        # Sort by last active and limit
        sorted_sessions = sorted(
            sessions.values(),
            key=lambda x: x["last_active"],
            reverse=True
        )

        # Format for frontend
        return [
            {
                "id": s["id"],
                "queries": s["query_count"],
                "tokens": s["token_count"],
                "last_active": s["last_active"].isoformat(),
            }
            for s in sorted_sessions[:limit]
        ]

    async def get_popular_documents_stats(
        self,
        org_id: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Get popular documents by query count."""
        end = datetime.utcnow()
        start = end - timedelta(days=30)

        events = await self.event_repo.get_events(
            org_id=org_id,
            start=start,
            end=end,
            event_types=["query_executed"],
            limit=1000,
        )

        docs = {}
        for event in events:
            # Try to find document_id in metadata
            doc_id = event.metadata_json.get("document_id")
            if not doc_id:
                continue

            if doc_id not in docs:
                docs[doc_id] = {
                    "id": doc_id,
                    "name": event.metadata_json.get("document_name", "Unknown Document"),
                    "query_count": 0,
                }
            docs[doc_id]["query_count"] += 1

        sorted_docs = sorted(
            docs.values(),
            key=lambda x: x["query_count"],
            reverse=True
        )

        return [
            {
                "id": d["id"],
                "name": d["name"],
                "queries": d["query_count"],
            }
            for d in sorted_docs[:limit]
        ]
