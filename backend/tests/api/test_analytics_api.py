"""
API endpoint tests for analytics routes - 100% coverage target.

Tests all endpoints in /api/analytics/*.
"""

import pytest
from unittest.mock import patch, MagicMock


class TestUsageEndpoints:
    """Test suite for usage endpoints."""

    def test_get_daily_usage_success(self, test_client, mock_analytics_service):
        """Test successful daily usage retrieval."""
        # Add some test data
        mock_analytics_service.track_query(
            session_id="test-session",
            message_id="test-msg",
            query="test query",
            input_tokens=100,
            output_tokens=200,
            latency_ms=500
        )

        response = test_client.get("/api/analytics/usage/daily?days=7")

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)

    def test_get_daily_usage_custom_days(self, test_client, mock_analytics_service):
        """Test days parameter."""
        response = test_client.get("/api/analytics/usage/daily?days=30")

        assert response.status_code == 200

    def test_get_daily_usage_invalid_days(self, test_client):
        """Test validation for invalid days."""
        response = test_client.get("/api/analytics/usage/daily?days=0")

        assert response.status_code == 422  # Validation error

    def test_get_daily_usage_days_too_large(self, test_client):
        """Test validation for days > 365."""
        response = test_client.get("/api/analytics/usage/daily?days=500")

        assert response.status_code == 422

    def test_get_usage_summary_month(self, test_client, mock_analytics_service):
        """Test monthly summary."""
        response = test_client.get("/api/analytics/usage/summary?period=month")

        assert response.status_code == 200
        data = response.json()
        assert data["period"] == "month"

    def test_get_usage_summary_week(self, test_client, mock_analytics_service):
        """Test weekly summary."""
        response = test_client.get("/api/analytics/usage/summary?period=week")

        assert response.status_code == 200
        data = response.json()
        assert data["period"] == "week"

    def test_get_usage_summary_day(self, test_client, mock_analytics_service):
        """Test daily summary."""
        response = test_client.get("/api/analytics/usage/summary?period=day")

        assert response.status_code == 200
        data = response.json()
        assert data["period"] == "day"

    def test_get_usage_summary_invalid_period(self, test_client):
        """Test invalid period parameter."""
        response = test_client.get("/api/analytics/usage/summary?period=invalid")

        assert response.status_code == 422


class TestSessionEndpoints:
    """Test suite for session endpoints."""

    def test_get_active_sessions(self, test_client, mock_analytics_service):
        """Test active sessions list."""
        mock_analytics_service.track_query(
            session_id="session-1",
            message_id="msg-1",
            query="test",
            input_tokens=10,
            output_tokens=20,
            latency_ms=100
        )

        response = test_client.get("/api/analytics/sessions/active")

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)

    def test_get_active_sessions_limit(self, test_client, mock_analytics_service):
        """Test limit parameter."""
        response = test_client.get("/api/analytics/sessions/active?limit=5")

        assert response.status_code == 200

    def test_get_active_sessions_invalid_limit(self, test_client):
        """Test invalid limit parameter."""
        response = test_client.get("/api/analytics/sessions/active?limit=0")

        assert response.status_code == 422


class TestDocumentEndpoints:
    """Test suite for document endpoints."""

    def test_get_popular_documents(self, test_client, mock_analytics_service):
        """Test popular documents list."""
        response = test_client.get("/api/analytics/documents/popular")

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)

    def test_get_popular_documents_limit(self, test_client, mock_analytics_service):
        """Test limit parameter."""
        response = test_client.get("/api/analytics/documents/popular?limit=10")

        assert response.status_code == 200


class TestCostEndpoints:
    """Test suite for cost endpoints."""

    def test_get_cost_summary(self, test_client, mock_analytics_service):
        """Test cost summary."""
        response = test_client.get("/api/analytics/costs/summary")

        assert response.status_code == 200
        data = response.json()
        assert "total_cost" in data
        assert "breakdown" in data

    def test_get_cost_summary_with_period(self, test_client, mock_analytics_service):
        """Test cost summary with period."""
        response = test_client.get("/api/analytics/costs/summary?period=week")

        assert response.status_code == 200
        data = response.json()
        assert data["period"] == "week"

    def test_get_cost_breakdown_by_session(self, test_client, mock_analytics_service):
        """Test breakdown by session."""
        response = test_client.get("/api/analytics/costs/breakdown?group_by=session")

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)

    def test_get_cost_breakdown_by_document(self, test_client, mock_analytics_service):
        """Test breakdown by document."""
        response = test_client.get("/api/analytics/costs/breakdown?group_by=document")

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)

    def test_get_cost_breakdown_invalid_group(self, test_client):
        """Test invalid group_by parameter."""
        response = test_client.get("/api/analytics/costs/breakdown?group_by=invalid")

        assert response.status_code == 422


class TestPerformanceEndpoints:
    """Test suite for performance endpoints."""

    def test_get_latency_stats(self, test_client, mock_analytics_service):
        """Test latency percentiles."""
        response = test_client.get("/api/analytics/performance/latency")

        assert response.status_code == 200
        data = response.json()
        assert "p50" in data
        assert "p90" in data
        assert "p99" in data

    def test_get_latency_stats_custom_days(self, test_client, mock_analytics_service):
        """Test latency stats with custom days."""
        response = test_client.get("/api/analytics/performance/latency?days=14")

        assert response.status_code == 200

    def test_get_feedback_trends(self, test_client, mock_analytics_service):
        """Test feedback trends endpoint."""
        response = test_client.get("/api/analytics/performance/feedback-trends")

        assert response.status_code == 200
        data = response.json()
        assert "total_feedback" in data
        assert "daily_trend" in data


class TestLineageEndpoints:
    """Test suite for lineage endpoints."""

    def test_get_query_lineage_success(self, test_client, mock_analytics_service):
        """Test lineage retrieval."""
        # Create a query first
        result = mock_analytics_service.track_query(
            session_id="test-session",
            message_id="test-msg-lineage",
            query="test query",
            input_tokens=100,
            output_tokens=200,
            latency_ms=500
        )

        mock_analytics_service.track_document_retrieval(
            query_id=result["id"],
            document_source="test.pdf",
            relevance_score=0.9
        )

        response = test_client.get(
            "/api/analytics/lineage/query/test-msg-lineage"
        )

        assert response.status_code == 200
        data = response.json()
        assert data["message_id"] == "test-msg-lineage"
        assert "chunks" in data

    def test_get_query_lineage_not_found(self, test_client, mock_analytics_service):
        """Test 404 for missing message."""
        response = test_client.get(
            "/api/analytics/lineage/query/non-existent-id"
        )

        assert response.status_code == 404


class TestErrorHandling:
    """Test error handling scenarios."""

    def test_internal_server_error_handling(self, test_client, monkeypatch):
        """Test 500 error handling when service fails."""
        from app.services import analytics

        def raise_error():
            raise Exception("Database error")

        # Mock to raise an error
        mock_service = MagicMock()
        mock_service.get_daily_stats.side_effect = Exception("Database error")
        monkeypatch.setattr(
            analytics, "get_analytics_service", lambda: mock_service
        )

        response = test_client.get("/api/analytics/usage/daily")

        assert response.status_code == 500
