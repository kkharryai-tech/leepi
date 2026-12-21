"""
Performance collector for analytics.

Tracks and calculates performance metrics like latency and throughput.
"""

from datetime import datetime
from typing import Optional, Dict, Any, List
import statistics

from app.observability.analytics.models import EventType
from app.observability.analytics.repository import IUsageEventRepository


class PerformanceCollector:
    """
    Collector for performance data.

    Calculates latency statistics, percentiles, and throughput metrics.
    """

    def __init__(self, event_repo: IUsageEventRepository):
        self.event_repo = event_repo

    def calculate_percentile(self, values: List[int], percentile: int) -> float:
        """
        Calculate a percentile from a list of values.

        Args:
            values: List of numeric values
            percentile: Percentile to calculate (0-100)

        Returns:
            The percentile value
        """
        if not values:
            return 0.0

        sorted_values = sorted(values)
        index = (percentile / 100) * (len(sorted_values) - 1)

        if index.is_integer():
            return float(sorted_values[int(index)])
        else:
            lower = sorted_values[int(index)]
            upper = sorted_values[min(int(index) + 1, len(sorted_values) - 1)]
            fraction = index - int(index)
            return lower + (upper - lower) * fraction

    def _extract_latencies(self, events: List) -> List[int]:
        """Extract non-null latencies from events."""
        return [e.duration_ms for e in events if e.duration_ms is not None]

    async def get_query_latency_stats(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
    ) -> Dict[str, Any]:
        """Get query latency statistics."""
        events = await self.event_repo.get_events_by_type(
            org_id=org_id,
            event_type=EventType.QUERY_EXECUTED,
            start=start,
            end=end,
        )

        latencies = self._extract_latencies(events)

        if not latencies:
            return {
                "avg_latency_ms": 0,
                "min_latency_ms": 0,
                "max_latency_ms": 0,
                "p50_latency_ms": 0,
                "p95_latency_ms": 0,
                "p99_latency_ms": 0,
                "count": 0,
            }

        return {
            "avg_latency_ms": statistics.mean(latencies),
            "min_latency_ms": min(latencies),
            "max_latency_ms": max(latencies),
            "p50_latency_ms": self.calculate_percentile(latencies, 50),
            "p95_latency_ms": self.calculate_percentile(latencies, 95),
            "p99_latency_ms": self.calculate_percentile(latencies, 99),
            "count": len(latencies),
        }

    async def get_search_latency_stats(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
    ) -> Dict[str, Any]:
        """Get search latency statistics."""
        events = await self.event_repo.get_events_by_type(
            org_id=org_id,
            event_type=EventType.SEARCH_EXECUTED,
            start=start,
            end=end,
        )

        latencies = self._extract_latencies(events)

        if not latencies:
            return {
                "avg_latency_ms": 0,
                "min_latency_ms": 0,
                "max_latency_ms": 0,
                "p50_latency_ms": 0,
                "p95_latency_ms": 0,
                "p99_latency_ms": 0,
                "count": 0,
            }

        return {
            "avg_latency_ms": statistics.mean(latencies),
            "min_latency_ms": min(latencies),
            "max_latency_ms": max(latencies),
            "p50_latency_ms": self.calculate_percentile(latencies, 50),
            "p95_latency_ms": self.calculate_percentile(latencies, 95),
            "p99_latency_ms": self.calculate_percentile(latencies, 99),
            "count": len(latencies),
        }

    async def get_processing_stats(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
    ) -> Dict[str, Any]:
        """Get document processing statistics."""
        events = await self.event_repo.get_events_by_type(
            org_id=org_id,
            event_type=EventType.DOCUMENT_PROCESSED,
            start=start,
            end=end,
        )

        latencies = self._extract_latencies(events)
        chunk_counts = [
            e.metadata_json.get("chunk_count", 0)
            for e in events
            if e.metadata_json
        ]

        if not latencies:
            return {
                "avg_processing_time_ms": 0,
                "min_processing_time_ms": 0,
                "max_processing_time_ms": 0,
                "total_documents_processed": 0,
                "avg_chunks_per_document": 0,
            }

        return {
            "avg_processing_time_ms": statistics.mean(latencies),
            "min_processing_time_ms": min(latencies),
            "max_processing_time_ms": max(latencies),
            "total_documents_processed": len(events),
            "avg_chunks_per_document": statistics.mean(chunk_counts) if chunk_counts else 0,
        }

    async def get_performance_summary(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
    ) -> Dict[str, Any]:
        """Get overall performance summary."""
        query_stats = await self.get_query_latency_stats(org_id, start, end)
        search_stats = await self.get_search_latency_stats(org_id, start, end)
        processing_stats = await self.get_processing_stats(org_id, start, end)

        return {
            "query_latency": query_stats,
            "search_latency": search_stats,
            "processing": processing_stats,
        }
