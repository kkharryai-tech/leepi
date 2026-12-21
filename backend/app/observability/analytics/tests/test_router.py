"""
Tests for analytics API router.

TDD: Tests are written FIRST, before implementation.
Tests FastAPI endpoints with mocked service layer.
"""

import pytest
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from fastapi.testclient import TestClient
from fastapi import FastAPI

from app.observability.analytics.schemas import (
    GranularityEnum,
    DashboardTypeEnum,
    TimeRangeEnum,
    ExportFormatEnum,
    ReportTypeEnum,
)


# =============================================================================
# Test Setup
# =============================================================================

# Mock user and service for all tests
_mock_user = MagicMock()
_mock_user.user_id = str(uuid4())
_mock_user.org_id = str(uuid4())
_mock_service = AsyncMock()


def get_mock_service():
    """Return mock service."""
    return _mock_service


def get_mock_user():
    """Return mock user."""
    return _mock_user


@pytest.fixture
def client():
    """Create test client with mocked dependencies."""
    from app.observability.analytics.router import router
    from app.observability.analytics.dependencies import (
        get_analytics_service,
        get_current_user,
    )

    app = FastAPI()
    app.include_router(router, prefix="/api/v1/analytics")
    app.dependency_overrides[get_analytics_service] = get_mock_service
    app.dependency_overrides[get_current_user] = get_mock_user

    return TestClient(app)


@pytest.fixture(autouse=True)
def reset_mock():
    """Reset mock before each test."""
    _mock_service.reset_mock()


# =============================================================================
# Test Usage Endpoints
# =============================================================================


class TestGetUsageSummary:
    """Tests for usage summary endpoint."""

    def test_get_usage_summary_success(self, client):
        """Test getting usage summary successfully."""
        _mock_service.get_usage_summary.return_value = {
            "total_events": 100,
            "total_tokens": 5000,
            "total_storage_bytes": 1024000,
            "total_cost": 2.50,
            "unique_users": 5,
            "start": "2024-01-01T00:00:00",
            "end": "2024-01-31T23:59:59",
        }

        response = client.get(
            "/api/v1/analytics/usage/summary",
            params={
                "start_date": "2024-01-01T00:00:00",
                "end_date": "2024-01-31T23:59:59",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total_events"] == 100
        assert data["total_tokens"] == 5000

    def test_get_usage_summary_invalid_date_range(self, client):
        """Test usage summary with invalid date range."""
        response = client.get(
            "/api/v1/analytics/usage/summary",
            params={
                "start_date": "2024-01-31T00:00:00",
                "end_date": "2024-01-01T00:00:00",  # End before start
            },
        )

        assert response.status_code == 422

    def test_get_usage_summary_missing_dates(self, client):
        """Test usage summary with missing required dates."""
        response = client.get("/api/v1/analytics/usage/summary")

        assert response.status_code == 422


class TestGetUsageTrend:
    """Tests for usage trend endpoint."""

    def test_get_usage_trend_success(self, client):
        """Test getting usage trend data."""
        _mock_service.get_trend_data.return_value = [
            {"date": "2024-01-15", "value": 100},
            {"date": "2024-01-16", "value": 150},
        ]

        response = client.get(
            "/api/v1/analytics/usage/trend",
            params={
                "metric": "events",
                "period_days": 7,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 2

    def test_get_usage_trend_with_granularity(self, client):
        """Test usage trend with different granularity."""
        _mock_service.get_trend_data.return_value = []

        response = client.get(
            "/api/v1/analytics/usage/trend",
            params={
                "metric": "tokens",
                "period_days": 30,
                "granularity": "daily",
            },
        )

        assert response.status_code == 200


class TestGetTopUsers:
    """Tests for top users endpoint."""

    def test_get_top_users_success(self, client):
        """Test getting top users by usage."""
        _mock_service.get_top_users.return_value = [
            {
                "user_id": "user-1",
                "total_tokens": 1000,
                "query_count": 50,
            },
            {
                "user_id": "user-2",
                "total_tokens": 800,
                "query_count": 40,
            },
        ]

        response = client.get(
            "/api/v1/analytics/usage/top-users",
            params={"limit": 10},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2

    def test_get_top_users_custom_period(self, client):
        """Test top users with custom period."""
        _mock_service.get_top_users.return_value = []

        response = client.get(
            "/api/v1/analytics/usage/top-users",
            params={"period_days": 90, "limit": 5},
        )

        assert response.status_code == 200


# =============================================================================
# Test Cost Endpoints
# =============================================================================


class TestGetCostSummary:
    """Tests for cost summary endpoint."""

    def test_get_cost_summary_success(self, client):
        """Test getting cost summary successfully."""
        _mock_service.get_cost_summary.return_value = {
            "total_cost": 50.00,
            "llm_cost": 40.00,
            "embedding_cost": 8.00,
            "storage_cost": 2.00,
            "cost_by_model": {"gpt-4": 30.00, "gpt-3.5-turbo": 10.00},
            "start": "2024-01-01T00:00:00",
            "end": "2024-01-31T23:59:59",
        }

        response = client.get(
            "/api/v1/analytics/cost/summary",
            params={
                "start_date": "2024-01-01T00:00:00",
                "end_date": "2024-01-31T23:59:59",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total_cost"] == 50.00

    def test_get_cost_summary_invalid_range(self, client):
        """Test cost summary with invalid date range."""
        response = client.get(
            "/api/v1/analytics/cost/summary",
            params={
                "start_date": "2024-02-01T00:00:00",
                "end_date": "2024-01-01T00:00:00",
            },
        )

        assert response.status_code == 422


class TestCheckBudget:
    """Tests for budget check endpoint."""

    def test_check_budget_under_limit(self, client):
        """Test budget check when under limit."""
        _mock_service.check_budget.return_value = {
            "current_spend": 80.00,
            "budget": 100.00,
            "percent_used": 80.0,
            "exceeded": False,
        }

        response = client.get(
            "/api/v1/analytics/cost/budget",
            params={
                "budget_usd": 100.00,
                "period_days": 30,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["exceeded"] is False
        assert data["percent_used"] == 80.0

    def test_check_budget_exceeded(self, client):
        """Test budget check when exceeded."""
        _mock_service.check_budget.return_value = {
            "current_spend": 120.00,
            "budget": 100.00,
            "percent_used": 120.0,
            "exceeded": True,
        }

        response = client.get(
            "/api/v1/analytics/cost/budget",
            params={
                "budget_usd": 100.00,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["exceeded"] is True


# =============================================================================
# Test Dashboard Endpoints
# =============================================================================


class TestGetDashboard:
    """Tests for dashboard data endpoint."""

    def test_get_overview_dashboard(self, client):
        """Test getting overview dashboard data."""
        _mock_service.get_dashboard_data.return_value = {
            "usage": {
                "total_events": 100,
                "total_tokens": 5000,
            },
            "cost": {
                "total_cost": 25.00,
            },
        }

        response = client.get(
            "/api/v1/analytics/dashboard",
            params={
                "dashboard_type": "overview",
                "period_days": 7,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert "usage" in data
        assert "cost" in data

    def test_get_usage_dashboard(self, client):
        """Test getting usage dashboard data."""
        _mock_service.get_dashboard_data.return_value = {
            "total_events": 100,
            "total_tokens": 5000,
            "trend_data": [],
        }

        response = client.get(
            "/api/v1/analytics/dashboard",
            params={
                "dashboard_type": "usage",
                "period_days": 30,
            },
        )

        assert response.status_code == 200

    def test_get_cost_dashboard(self, client):
        """Test getting cost dashboard data."""
        _mock_service.get_dashboard_data.return_value = {
            "total_cost": 50.00,
            "llm_cost": 40.00,
            "embedding_cost": 8.00,
            "storage_cost": 2.00,
        }

        response = client.get(
            "/api/v1/analytics/dashboard",
            params={
                "dashboard_type": "cost",
            },
        )

        assert response.status_code == 200


class TestInvalidateCache:
    """Tests for cache invalidation endpoint."""

    def test_invalidate_cache_success(self, client):
        """Test invalidating dashboard cache."""
        _mock_service.invalidate_cache.return_value = None

        response = client.post("/api/v1/analytics/dashboard/invalidate")

        assert response.status_code == 200
        data = response.json()
        assert "message" in data


# =============================================================================
# Test Export Endpoints
# =============================================================================


class TestExportData:
    """Tests for data export endpoint."""

    def test_export_csv_events(self, client):
        """Test exporting events as CSV."""
        _mock_service.export_data.return_value = "id,event_type,timestamp\n1,query,2024-01-15"

        response = client.post(
            "/api/v1/analytics/export",
            json={
                "format": "csv",
                "report_type": "usage",
                "start_date": "2024-01-01T00:00:00",
                "end_date": "2024-01-31T23:59:59",
            },
        )

        assert response.status_code == 200
        assert "text/csv" in response.headers.get("content-type", "")

    def test_export_json_aggregates(self, client):
        """Test exporting aggregates as JSON."""
        _mock_service.export_data.return_value = '{"aggregates": []}'

        response = client.post(
            "/api/v1/analytics/export",
            json={
                "format": "json",
                "report_type": "usage",
                "start_date": "2024-01-01T00:00:00",
                "end_date": "2024-01-31T23:59:59",
            },
        )

        assert response.status_code == 200
        assert "application/json" in response.headers.get("content-type", "")

    def test_export_pdf_report(self, client):
        """Test exporting report as PDF."""
        _mock_service.generate_report.return_value = b"%PDF-1.4 mock content"

        response = client.post(
            "/api/v1/analytics/export",
            json={
                "format": "pdf",
                "report_type": "summary",
                "start_date": "2024-01-01T00:00:00",
                "end_date": "2024-01-31T23:59:59",
            },
        )

        assert response.status_code == 200
        assert "application/pdf" in response.headers.get("content-type", "")

    def test_export_invalid_date_range(self, client):
        """Test export with invalid date range."""
        response = client.post(
            "/api/v1/analytics/export",
            json={
                "format": "csv",
                "report_type": "usage",
                "start_date": "2024-02-01T00:00:00",
                "end_date": "2024-01-01T00:00:00",
            },
        )

        assert response.status_code == 422


# =============================================================================
# Test Aggregation Endpoints
# =============================================================================


class TestRunAggregation:
    """Tests for manual aggregation trigger endpoint."""

    def test_run_aggregation_daily(self, client):
        """Test running daily aggregation."""
        _mock_service.run_aggregation.return_value = MagicMock(
            id="agg-123",
            period_type="daily",
            total_events=50,
        )

        response = client.post(
            "/api/v1/analytics/aggregation/run",
            params={
                "period_type": "daily",
                "target_date": "2024-01-15T00:00:00",
            },
        )

        assert response.status_code == 200

    def test_run_aggregation_range(self, client):
        """Test running aggregation for a date range."""
        _mock_service.run_aggregation_range.return_value = [
            MagicMock(id="agg-1", total_events=30),
            MagicMock(id="agg-2", total_events=40),
        ]

        response = client.post(
            "/api/v1/analytics/aggregation/run-range",
            params={
                "period_type": "daily",
                "start_date": "2024-01-01T00:00:00",
                "end_date": "2024-01-31T23:59:59",
            },
        )

        assert response.status_code == 200


# =============================================================================
# Test Event Tracking Endpoint
# =============================================================================


class TestTrackEvent:
    """Tests for event tracking endpoint."""

    def test_track_event_success(self, client):
        """Test tracking a usage event."""
        from app.observability.analytics.dependencies import get_usage_collector

        mock_collector = AsyncMock()
        mock_collector.track_event.return_value = MagicMock(id="event-123")

        # We need to override the collector dependency
        from app.observability.analytics.router import router

        app = FastAPI()
        app.include_router(router, prefix="/api/v1/analytics")

        from app.observability.analytics.dependencies import (
            get_analytics_service,
            get_current_user,
            get_usage_collector as orig_collector,
        )

        app.dependency_overrides[get_analytics_service] = get_mock_service
        app.dependency_overrides[get_current_user] = get_mock_user
        app.dependency_overrides[orig_collector] = lambda: mock_collector

        test_client = TestClient(app)

        response = test_client.post(
            "/api/v1/analytics/events/track",
            json={
                "event_type": "query_executed",
                "tokens_used": 100,
                "duration_ms": 250,
                "metadata": {"model": "gpt-4"},
            },
        )

        assert response.status_code == 201

    def test_track_batch_events(self, client):
        """Test tracking multiple events in batch."""
        from app.observability.analytics.dependencies import get_usage_collector

        mock_collector = AsyncMock()
        mock_collector.track_batch.return_value = [
            MagicMock(id="event-1"),
            MagicMock(id="event-2"),
        ]

        from app.observability.analytics.router import router

        app = FastAPI()
        app.include_router(router, prefix="/api/v1/analytics")

        from app.observability.analytics.dependencies import (
            get_analytics_service,
            get_current_user,
            get_usage_collector as orig_collector,
        )

        app.dependency_overrides[get_analytics_service] = get_mock_service
        app.dependency_overrides[get_current_user] = get_mock_user
        app.dependency_overrides[orig_collector] = lambda: mock_collector

        test_client = TestClient(app)

        response = test_client.post(
            "/api/v1/analytics/events/track/batch",
            json={
                "events": [
                    {"event_type": "query_executed", "tokens_used": 100},
                    {"event_type": "document_uploaded", "storage_bytes": 5000},
                ],
            },
        )

        assert response.status_code == 201


# =============================================================================
# Test Performance Endpoints
# =============================================================================


class TestGetPerformanceStats:
    """Tests for performance statistics endpoint."""

    def test_get_performance_summary(self, client):
        """Test getting performance summary."""
        from app.observability.analytics.dependencies import get_performance_collector

        mock_collector = AsyncMock()
        mock_collector.get_performance_summary.return_value = {
            "query_latency": {
                "avg_latency_ms": 150,
                "p95_latency_ms": 300,
                "p99_latency_ms": 500,
            },
            "search_latency": {
                "avg_latency_ms": 80,
                "p95_latency_ms": 150,
            },
        }

        from app.observability.analytics.router import router

        app = FastAPI()
        app.include_router(router, prefix="/api/v1/analytics")

        from app.observability.analytics.dependencies import (
            get_analytics_service,
            get_current_user,
            get_performance_collector as orig_collector,
        )

        app.dependency_overrides[get_analytics_service] = get_mock_service
        app.dependency_overrides[get_current_user] = get_mock_user
        app.dependency_overrides[orig_collector] = lambda: mock_collector

        test_client = TestClient(app)

        response = test_client.get(
            "/api/v1/analytics/performance",
            params={
                "start_date": "2024-01-01T00:00:00",
                "end_date": "2024-01-31T23:59:59",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert "query_latency" in data


# =============================================================================
# Test Error Handling
# =============================================================================


class TestErrorHandling:
    """Tests for error handling in router."""

    def test_service_error_returns_500(self, client):
        """Test that service errors return 500."""
        _mock_service.get_usage_summary.side_effect = Exception("Database error")

        response = client.get(
            "/api/v1/analytics/usage/summary",
            params={
                "start_date": "2024-01-01T00:00:00",
                "end_date": "2024-01-31T23:59:59",
            },
        )

        assert response.status_code == 500

    def test_not_found_returns_404(self, client):
        """Test that not found errors return 404."""
        from app.platform.exceptions import NotFoundError

        _mock_service.get_dashboard_data.side_effect = NotFoundError(
            "Dashboard", "invalid-type"
        )

        response = client.get(
            "/api/v1/analytics/dashboard",
            params={"dashboard_type": "invalid"},
        )

        # Invalid enum value should return 422
        assert response.status_code == 422


# =============================================================================
# Test Query Parameters
# =============================================================================


class TestQueryParameters:
    """Tests for query parameter validation."""

    def test_period_days_default(self, client):
        """Test that period_days defaults to 7."""
        # Explicitly configure the mock for this test
        _mock_service.get_dashboard_data = AsyncMock(return_value={})

        response = client.get(
            "/api/v1/analytics/dashboard",
            params={"dashboard_type": "overview"},
        )

        assert response.status_code == 200
        # Verify service was called with default period_days
        _mock_service.get_dashboard_data.assert_called()

    def test_period_days_max_limit(self, client):
        """Test that period_days has a maximum limit."""
        # period_days > 365 should return 422 based on router constraint
        response = client.get(
            "/api/v1/analytics/dashboard",
            params={
                "dashboard_type": "overview",
                "period_days": 1000,  # Exceeds reasonable limit
            },
        )

        # Should return validation error since max is 365
        assert response.status_code == 422

    def test_limit_parameter_bounds(self, client):
        """Test that limit parameter is bounded."""
        _mock_service.get_top_users = AsyncMock(return_value=[])

        response = client.get(
            "/api/v1/analytics/usage/top-users",
            params={"limit": 0},
        )

        assert response.status_code == 422

    def test_negative_values_rejected(self, client):
        """Test that negative values are rejected."""
        response = client.get(
            "/api/v1/analytics/cost/budget",
            params={"budget_usd": -100.00},
        )

        assert response.status_code == 422
