"""
Monthly aggregator for analytics.

Aggregates usage data on a monthly basis.
"""

from datetime import datetime, date
from calendar import monthrange
from typing import Tuple, List
from uuid import uuid4
import statistics

from app.observability.analytics.models import (
    UsageAggregate,
    EventType,
    PeriodType,
)
from app.observability.analytics.repository import (
    IUsageEventRepository,
    IUsageAggregateRepository,
)


class MonthlyAggregator:
    """
    Aggregator for monthly usage data.

    Calculates monthly aggregates from usage events.
    """

    def __init__(
        self,
        event_repo: IUsageEventRepository,
        aggregate_repo: IUsageAggregateRepository,
    ):
        self.event_repo = event_repo
        self.aggregate_repo = aggregate_repo

    def get_period_bounds(self, target_date: date) -> Tuple[datetime, datetime]:
        """
        Get the start and end datetime bounds for a month.

        Args:
            target_date: Any date within the target month

        Returns:
            Tuple of (start_datetime, end_datetime) for the month
        """
        # First day of the month
        first_day = target_date.replace(day=1)

        # First day of the next month
        if target_date.month == 12:
            next_month = date(target_date.year + 1, 1, 1)
        else:
            next_month = date(target_date.year, target_date.month + 1, 1)

        start = datetime.combine(first_day, datetime.min.time())
        end = datetime.combine(next_month, datetime.min.time())
        return start, end

    async def aggregate(self, org_id: str, target_date: date) -> UsageAggregate:
        """
        Aggregate data for a specific month.

        Args:
            org_id: Organization ID
            target_date: Any date within the target month

        Returns:
            The created/updated UsageAggregate
        """
        start, end = self.get_period_bounds(target_date)

        events = await self.event_repo.get_events(
            org_id=org_id,
            start=start,
            end=end,
            limit=100000,
        )

        # Initialize counters
        document_uploads = 0
        documents_processed = 0
        queries_executed = 0
        chat_messages = 0
        searches_executed = 0
        total_tokens = 0
        embedding_tokens = 0
        completion_tokens = 0
        storage_added = 0
        query_latencies: List[int] = []
        search_latencies: List[int] = []
        total_cost = 0.0
        llm_cost = 0.0
        embedding_cost = 0.0
        unique_users: set = set()

        for event in events:
            if event.user_id:
                unique_users.add(event.user_id)

            if event.event_type == EventType.DOCUMENT_UPLOADED:
                document_uploads += 1
                storage_added += event.storage_bytes or 0

            elif event.event_type == EventType.DOCUMENT_PROCESSED:
                documents_processed += 1
                embedding_tokens += event.tokens_used or 0
                embedding_cost += event.estimated_cost_usd or 0.0

            elif event.event_type == EventType.QUERY_EXECUTED:
                queries_executed += 1
                completion_tokens += event.tokens_used or 0
                total_tokens += event.tokens_used or 0
                llm_cost += event.estimated_cost_usd or 0.0
                if event.duration_ms is not None:
                    query_latencies.append(event.duration_ms)

            elif event.event_type == EventType.CHAT_MESSAGE:
                chat_messages += 1
                completion_tokens += event.tokens_used or 0
                total_tokens += event.tokens_used or 0
                llm_cost += event.estimated_cost_usd or 0.0

            elif event.event_type == EventType.SEARCH_EXECUTED:
                searches_executed += 1
                if event.duration_ms is not None:
                    search_latencies.append(event.duration_ms)

            total_cost += event.estimated_cost_usd or 0.0

        avg_query_latency = statistics.mean(query_latencies) if query_latencies else 0.0
        avg_search_latency = statistics.mean(search_latencies) if search_latencies else 0.0

        p95_query_latency = 0.0
        if query_latencies:
            sorted_latencies = sorted(query_latencies)
            p95_index = int(len(sorted_latencies) * 0.95)
            p95_query_latency = float(sorted_latencies[min(p95_index, len(sorted_latencies) - 1)])

        aggregate = UsageAggregate(
            id=str(uuid4()),
            organization_id=org_id,
            period_type=PeriodType.MONTHLY,
            period_start=start,
            period_end=end,
            document_uploads=document_uploads,
            documents_processed=documents_processed,
            queries_executed=queries_executed,
            chat_messages=chat_messages,
            searches_executed=searches_executed,
            total_tokens_used=total_tokens,
            embedding_tokens=embedding_tokens,
            completion_tokens=completion_tokens,
            storage_added_bytes=storage_added,
            storage_removed_bytes=0,
            avg_query_latency_ms=avg_query_latency,
            avg_search_latency_ms=avg_search_latency,
            p95_query_latency_ms=p95_query_latency,
            total_cost_usd=total_cost,
            llm_cost_usd=llm_cost,
            embedding_cost_usd=embedding_cost,
            storage_cost_usd=0.0,
            active_users=len(unique_users),
            unique_users=list(unique_users),
        )

        return await self.aggregate_repo.upsert(aggregate)
