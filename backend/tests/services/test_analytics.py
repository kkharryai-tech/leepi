"""
Unit tests for AnalyticsService - 100% coverage target.

Tests all methods: track_query, track_document_retrieval, get_daily_stats,
get_session_stats, get_document_stats, estimate_cost, etc.
"""

import pytest
import sqlite3
from datetime import datetime


class TestAnalyticsServiceInit:
    """Test suite for AnalyticsService initialization."""

    def test_init_creates_database(self, analytics_service, analytics_db_path):
        """Test that initialization creates the database file."""
        import os
        assert os.path.exists(analytics_db_path)

    def test_init_creates_tables(self, analytics_service, analytics_db_path):
        """Test that all required tables are created."""
        with sqlite3.connect(analytics_db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
            tables = {row[0] for row in cursor.fetchall()}

        assert "query_analytics" in tables
        assert "document_retrievals" in tables
        assert "daily_aggregates" in tables

    def test_init_creates_indexes(self, analytics_service, analytics_db_path):
        """Test that indexes are created for performance."""
        with sqlite3.connect(analytics_db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            )
            indexes = {row[0] for row in cursor.fetchall()}

        assert "idx_query_session" in indexes
        assert "idx_query_created" in indexes
        assert "idx_retrieval_query" in indexes


class TestTrackQuery:
    """Test suite for track_query method."""

    def test_track_query_success(self, analytics_service, sample_query_data):
        """Test successful query tracking."""
        result = analytics_service.track_query(**sample_query_data)

        assert "id" in result
        assert result["session_id"] == sample_query_data["session_id"]
        assert result["message_id"] == sample_query_data["message_id"]
        assert "created_at" in result

    def test_track_query_calculates_total_tokens(
        self, analytics_service, sample_query_data
    ):
        """Test that total_tokens is calculated correctly."""
        result = analytics_service.track_query(**sample_query_data)

        expected_total = (
            sample_query_data["input_tokens"] +
            sample_query_data["output_tokens"]
        )
        assert result["total_tokens"] == expected_total

    def test_track_query_calculates_cost(self, analytics_service, sample_query_data):
        """Test that cost estimation is applied."""
        result = analytics_service.track_query(**sample_query_data)

        assert "estimated_cost" in result
        assert result["estimated_cost"] > 0

    def test_track_query_with_user_id(self, analytics_service, sample_query_data):
        """Test tracking with optional user_id."""
        sample_query_data["user_id"] = "user-123"
        result = analytics_service.track_query(**sample_query_data)

        assert "id" in result

    def test_track_query_zero_tokens(self, analytics_service):
        """Test tracking with zero tokens."""
        result = analytics_service.track_query(
            session_id="test-session",
            message_id="test-msg",
            query="test query",
            input_tokens=0,
            output_tokens=0,
            latency_ms=100
        )

        assert result["total_tokens"] == 0
        assert result["estimated_cost"] == 0

    def test_track_query_stores_in_database(
        self, analytics_service, analytics_db_path, sample_query_data
    ):
        """Test that query is stored in database."""
        result = analytics_service.track_query(**sample_query_data)

        with sqlite3.connect(analytics_db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM query_analytics WHERE id = ?",
                (result["id"],)
            )
            row = cursor.fetchone()

        assert row is not None


class TestTrackDocumentRetrieval:
    """Test suite for track_document_retrieval method."""

    def test_track_retrieval_success(
        self, analytics_service, sample_query_data, sample_retrieval_data
    ):
        """Test successful document retrieval tracking."""
        query_result = analytics_service.track_query(**sample_query_data)

        result = analytics_service.track_document_retrieval(
            query_id=query_result["id"],
            **sample_retrieval_data
        )

        assert "id" in result
        assert result["query_id"] == query_result["id"]
        assert result["document_source"] == sample_retrieval_data["document_source"]

    def test_track_retrieval_stores_relevance_score(
        self, analytics_service, sample_query_data
    ):
        """Test that relevance score is stored."""
        query_result = analytics_service.track_query(**sample_query_data)

        result = analytics_service.track_document_retrieval(
            query_id=query_result["id"],
            document_source="test.pdf",
            relevance_score=0.95
        )

        assert result["relevance_score"] == 0.95

    def test_track_retrieval_without_chunk_id(
        self, analytics_service, sample_query_data
    ):
        """Test tracking without optional chunk_id."""
        query_result = analytics_service.track_query(**sample_query_data)

        result = analytics_service.track_document_retrieval(
            query_id=query_result["id"],
            document_source="test.pdf"
        )

        assert "id" in result


class TestEstimateCost:
    """Test suite for estimate_cost method."""

    def test_estimate_cost_default_rates(self, analytics_service):
        """Test cost estimation with default rates."""
        cost = analytics_service.estimate_cost(
            input_tokens=1_000_000,
            output_tokens=0
        )
        assert cost == 0.10  # DEFAULT_COST_PER_1M_INPUT

    def test_estimate_cost_output_tokens(self, analytics_service):
        """Test cost estimation for output tokens."""
        cost = analytics_service.estimate_cost(
            input_tokens=0,
            output_tokens=1_000_000
        )
        assert cost == 0.30  # DEFAULT_COST_PER_1M_OUTPUT

    def test_estimate_cost_combined(self, analytics_service):
        """Test combined input and output cost."""
        cost = analytics_service.estimate_cost(
            input_tokens=500_000,
            output_tokens=500_000
        )
        expected = 0.05 + 0.15  # Half of each rate
        assert cost == expected

    def test_estimate_cost_zero_tokens(self, analytics_service):
        """Test cost is 0 for 0 tokens."""
        cost = analytics_service.estimate_cost(
            input_tokens=0,
            output_tokens=0
        )
        assert cost == 0

    def test_estimate_cost_small_amounts(self, analytics_service):
        """Test cost for typical small queries."""
        cost = analytics_service.estimate_cost(
            input_tokens=100,
            output_tokens=200
        )
        assert cost > 0
        assert cost < 0.001  # Should be very small


class TestGetDailyStats:
    """Test suite for get_daily_stats method."""

    def test_get_daily_stats_empty_db(self, analytics_service):
        """Test stats with no data returns empty list."""
        stats = analytics_service.get_daily_stats(days=7)
        assert stats == []

    def test_get_daily_stats_with_data(
        self, analytics_service, multiple_queries_data
    ):
        """Test stats aggregation with data."""
        for query_data in multiple_queries_data:
            analytics_service.track_query(**query_data)

        stats = analytics_service.get_daily_stats(days=7)

        assert len(stats) > 0
        assert "date" in stats[0]
        assert "total_queries" in stats[0]
        assert stats[0]["total_queries"] == 10

    def test_get_daily_stats_date_range(
        self, analytics_service, sample_query_data
    ):
        """Test filtering by days parameter."""
        analytics_service.track_query(**sample_query_data)

        # Should include today's data
        stats = analytics_service.get_daily_stats(days=1)
        assert len(stats) > 0

    def test_get_daily_stats_aggregates_tokens(
        self, analytics_service, multiple_queries_data
    ):
        """Test that tokens are aggregated correctly."""
        for query_data in multiple_queries_data:
            analytics_service.track_query(**query_data)

        stats = analytics_service.get_daily_stats(days=7)

        assert stats[0]["total_tokens"] > 0


class TestGetSessionStats:
    """Test suite for get_session_stats method."""

    def test_get_session_stats_empty_db(self, analytics_service):
        """Test stats with no data returns empty list."""
        stats = analytics_service.get_session_stats(limit=10)
        assert stats == []

    def test_get_session_stats_ordering(self, analytics_service):
        """Test sessions ordered by query count descending."""
        # Create sessions with different query counts
        for i in range(5):
            analytics_service.track_query(
                session_id="session-many",
                message_id=f"msg-{i}",
                query="test",
                input_tokens=10,
                output_tokens=20,
                latency_ms=100
            )

        analytics_service.track_query(
            session_id="session-few",
            message_id="msg-single",
            query="test",
            input_tokens=10,
            output_tokens=20,
            latency_ms=100
        )

        stats = analytics_service.get_session_stats(limit=10)

        assert stats[0]["session_id"] == "session-many"
        assert stats[0]["query_count"] == 5

    def test_get_session_stats_limit(self, analytics_service):
        """Test limit parameter."""
        for i in range(10):
            analytics_service.track_query(
                session_id=f"session-{i}",
                message_id=f"msg-{i}",
                query="test",
                input_tokens=10,
                output_tokens=20,
                latency_ms=100
            )

        stats = analytics_service.get_session_stats(limit=5)
        assert len(stats) == 5


class TestGetDocumentStats:
    """Test suite for get_document_stats method."""

    def test_get_document_stats_empty_db(self, analytics_service):
        """Test stats with no data returns empty list."""
        stats = analytics_service.get_document_stats(limit=10)
        assert stats == []

    def test_get_document_stats_aggregation(
        self, analytics_service, sample_query_data
    ):
        """Test document retrieval aggregation."""
        query_result = analytics_service.track_query(**sample_query_data)

        for i in range(3):
            analytics_service.track_document_retrieval(
                query_id=query_result["id"],
                document_source="popular_doc.pdf",
                relevance_score=0.8
            )

        analytics_service.track_document_retrieval(
            query_id=query_result["id"],
            document_source="rare_doc.pdf",
            relevance_score=0.5
        )

        stats = analytics_service.get_document_stats(limit=10)

        assert stats[0]["source"] == "popular_doc.pdf"
        assert stats[0]["retrieval_count"] == 3

    def test_get_document_stats_avg_relevance(
        self, analytics_service, sample_query_data
    ):
        """Test average relevance calculation."""
        query_result = analytics_service.track_query(**sample_query_data)

        scores = [0.6, 0.8, 1.0]
        for score in scores:
            analytics_service.track_document_retrieval(
                query_id=query_result["id"],
                document_source="test.pdf",
                relevance_score=score
            )

        stats = analytics_service.get_document_stats(limit=10)

        expected_avg = sum(scores) / len(scores)
        assert abs(stats[0]["avg_relevance_score"] - expected_avg) < 0.01


class TestGetCostSummary:
    """Test suite for get_cost_summary method."""

    def test_get_cost_summary_empty_db(self, analytics_service):
        """Test cost summary with no data."""
        summary = analytics_service.get_cost_summary(period="month")

        assert summary["total_cost"] == 0
        assert summary["total_queries"] == 0

    def test_get_cost_summary_daily(
        self, analytics_service, multiple_queries_data
    ):
        """Test daily cost breakdown."""
        for query_data in multiple_queries_data:
            analytics_service.track_query(**query_data)

        summary = analytics_service.get_cost_summary(period="day")

        assert summary["period"] == "day"
        assert summary["total_cost"] > 0

    def test_get_cost_summary_weekly(
        self, analytics_service, multiple_queries_data
    ):
        """Test weekly aggregation."""
        for query_data in multiple_queries_data:
            analytics_service.track_query(**query_data)

        summary = analytics_service.get_cost_summary(period="week")

        assert summary["period"] == "week"
        assert summary["total_queries"] == 10

    def test_get_cost_summary_monthly(
        self, analytics_service, multiple_queries_data
    ):
        """Test monthly aggregation."""
        for query_data in multiple_queries_data:
            analytics_service.track_query(**query_data)

        summary = analytics_service.get_cost_summary(period="month")

        assert summary["period"] == "month"
        assert len(summary["breakdown"]) > 0

    def test_get_cost_summary_avg_cost_per_query(
        self, analytics_service, sample_query_data
    ):
        """Test average cost per query calculation."""
        analytics_service.track_query(**sample_query_data)

        summary = analytics_service.get_cost_summary(period="month")

        assert summary["avg_cost_per_query"] > 0


class TestGetUsageSummary:
    """Test suite for get_usage_summary method."""

    def test_get_usage_summary_empty_db(self, analytics_service):
        """Test usage summary with no data."""
        summary = analytics_service.get_usage_summary(period="month")

        assert summary["total_queries"] == 0
        assert summary["unique_sessions"] == 0

    def test_get_usage_summary_with_data(
        self, analytics_service, multiple_queries_data
    ):
        """Test usage summary with data."""
        for query_data in multiple_queries_data:
            analytics_service.track_query(**query_data)

        summary = analytics_service.get_usage_summary(period="month")

        assert summary["total_queries"] == 10
        assert summary["unique_sessions"] == 1  # All have same session


class TestGetLatencyStats:
    """Test suite for get_latency_stats method."""

    def test_get_latency_stats_empty_db(self, analytics_service):
        """Test latency stats with no data."""
        stats = analytics_service.get_latency_stats(days=7)

        assert stats["p50"] == 0
        assert stats["avg"] == 0

    def test_get_latency_stats_percentiles(self, analytics_service):
        """Test percentile calculations."""
        # Create queries with known latencies
        latencies = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
        for i, latency in enumerate(latencies):
            analytics_service.track_query(
                session_id="test-session",
                message_id=f"msg-{i}",
                query="test",
                input_tokens=10,
                output_tokens=20,
                latency_ms=latency
            )

        stats = analytics_service.get_latency_stats(days=7)

        assert stats["min"] == 100
        assert stats["max"] == 1000
        assert stats["sample_count"] == 10


class TestGetQueryLineage:
    """Test suite for get_query_lineage method."""

    def test_get_query_lineage_not_found(self, analytics_service):
        """Test lineage for non-existent message returns None."""
        lineage = analytics_service.get_query_lineage("non-existent-id")
        assert lineage is None

    def test_get_query_lineage_success(
        self, analytics_service, sample_query_data
    ):
        """Test successful lineage retrieval."""
        query_result = analytics_service.track_query(**sample_query_data)

        analytics_service.track_document_retrieval(
            query_id=query_result["id"],
            document_source="test.pdf",
            chunk_id="chunk-1",
            relevance_score=0.9,
            was_used=True
        )

        lineage = analytics_service.get_query_lineage(
            sample_query_data["message_id"]
        )

        assert lineage is not None
        assert lineage["message_id"] == sample_query_data["message_id"]
        assert lineage["query"] == sample_query_data["query"]
        assert len(lineage["chunks"]) == 1
        assert lineage["chunks"][0]["source"] == "test.pdf"

    def test_get_query_lineage_multiple_chunks(
        self, analytics_service, sample_query_data
    ):
        """Test lineage with multiple retrieved chunks."""
        query_result = analytics_service.track_query(**sample_query_data)

        for i in range(3):
            analytics_service.track_document_retrieval(
                query_id=query_result["id"],
                document_source=f"doc-{i}.pdf",
                relevance_score=0.9 - i * 0.1
            )

        lineage = analytics_service.get_query_lineage(
            sample_query_data["message_id"]
        )

        assert len(lineage["chunks"]) == 3
        # Should be ordered by relevance (highest first)
        assert lineage["chunks"][0]["relevance_score"] == 0.9


class TestSingletonPattern:
    """Test the singleton pattern for the service."""

    def test_get_analytics_service_returns_same_instance(self):
        """Test that get_analytics_service returns singleton."""
        from app.services.analytics import get_analytics_service

        service1 = get_analytics_service()
        service2 = get_analytics_service()

        assert service1 is service2
