"""
Tests for performance collector.

TDD: These tests are written FIRST, before implementation.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from datetime import datetime, timedelta
from uuid import uuid4
import statistics

from app.observability.analytics.collectors.performance import PerformanceCollector
from app.observability.analytics.models import EventType


class TestPerformanceCollector:
    """Test PerformanceCollector implementation."""

    @pytest.fixture
    def mock_event_repo(self):
        """Create a mock usage event repository."""
        return AsyncMock()

    @pytest.fixture
    def collector(self, mock_event_repo):
        """Create a PerformanceCollector with mocked dependencies."""
        return PerformanceCollector(event_repo=mock_event_repo)

    @pytest.mark.asyncio
    async def test_get_query_latency_stats(self, collector, mock_event_repo, org_id):
        """Test getting query latency statistics."""
        events = [
            MagicMock(duration_ms=100),
            MagicMock(duration_ms=150),
            MagicMock(duration_ms=200),
            MagicMock(duration_ms=250),
            MagicMock(duration_ms=300),
        ]
        mock_event_repo.get_events_by_type.return_value = events

        now = datetime.utcnow()
        result = await collector.get_query_latency_stats(
            org_id=org_id,
            start=now - timedelta(days=7),
            end=now,
        )

        assert "avg_latency_ms" in result
        assert "min_latency_ms" in result
        assert "max_latency_ms" in result
        assert "p50_latency_ms" in result
        assert "p95_latency_ms" in result
        assert "p99_latency_ms" in result

        # Verify average
        expected_avg = statistics.mean([100, 150, 200, 250, 300])
        assert result["avg_latency_ms"] == pytest.approx(expected_avg, rel=0.01)

    @pytest.mark.asyncio
    async def test_get_search_latency_stats(self, collector, mock_event_repo, org_id):
        """Test getting search latency statistics."""
        events = [
            MagicMock(duration_ms=50),
            MagicMock(duration_ms=80),
            MagicMock(duration_ms=100),
        ]
        mock_event_repo.get_events_by_type.return_value = events

        now = datetime.utcnow()
        result = await collector.get_search_latency_stats(
            org_id=org_id,
            start=now - timedelta(days=7),
            end=now,
        )

        assert "avg_latency_ms" in result
        assert result["avg_latency_ms"] == pytest.approx(76.67, rel=0.01)

    @pytest.mark.asyncio
    async def test_get_processing_stats(self, collector, mock_event_repo, org_id):
        """Test getting document processing statistics."""
        events = [
            MagicMock(duration_ms=5000, metadata_json={"chunk_count": 10}),
            MagicMock(duration_ms=8000, metadata_json={"chunk_count": 15}),
            MagicMock(duration_ms=3000, metadata_json={"chunk_count": 5}),
        ]
        mock_event_repo.get_events_by_type.return_value = events

        now = datetime.utcnow()
        result = await collector.get_processing_stats(
            org_id=org_id,
            start=now - timedelta(days=7),
            end=now,
        )

        assert "avg_processing_time_ms" in result
        assert "total_documents_processed" in result
        assert "avg_chunks_per_document" in result

    @pytest.mark.asyncio
    async def test_calculate_percentile(self, collector):
        """Test percentile calculation."""
        values = [100, 150, 200, 250, 300, 350, 400, 450, 500, 550]

        p50 = collector.calculate_percentile(values, 50)
        p95 = collector.calculate_percentile(values, 95)
        p99 = collector.calculate_percentile(values, 99)

        assert p50 == pytest.approx(300, rel=0.1)  # Median
        assert p95 > p50
        assert p99 >= p95

    @pytest.mark.asyncio
    async def test_get_performance_summary(self, collector, mock_event_repo, org_id):
        """Test getting overall performance summary."""
        query_events = [MagicMock(duration_ms=200) for _ in range(5)]
        search_events = [MagicMock(duration_ms=100) for _ in range(5)]
        process_events = [MagicMock(duration_ms=5000, metadata_json={"chunk_count": 10}) for _ in range(3)]

        mock_event_repo.get_events_by_type.side_effect = [
            query_events,
            search_events,
            process_events,
        ]

        now = datetime.utcnow()
        result = await collector.get_performance_summary(
            org_id=org_id,
            start=now - timedelta(days=7),
            end=now,
        )

        assert "query_latency" in result
        assert "search_latency" in result
        assert "processing" in result

    @pytest.mark.asyncio
    async def test_empty_events_returns_zero_stats(self, collector, mock_event_repo, org_id):
        """Test that empty events return zero stats."""
        mock_event_repo.get_events_by_type.return_value = []

        now = datetime.utcnow()
        result = await collector.get_query_latency_stats(
            org_id=org_id,
            start=now - timedelta(days=7),
            end=now,
        )

        assert result["avg_latency_ms"] == 0
        assert result["min_latency_ms"] == 0
        assert result["max_latency_ms"] == 0

    @pytest.mark.asyncio
    async def test_filter_null_durations(self, collector, mock_event_repo, org_id):
        """Test that events with null durations are filtered."""
        events = [
            MagicMock(duration_ms=100),
            MagicMock(duration_ms=None),  # Should be filtered
            MagicMock(duration_ms=200),
        ]
        mock_event_repo.get_events_by_type.return_value = events

        now = datetime.utcnow()
        result = await collector.get_query_latency_stats(
            org_id=org_id,
            start=now - timedelta(days=7),
            end=now,
        )

        # Average should only consider non-null values
        assert result["avg_latency_ms"] == pytest.approx(150, rel=0.01)
