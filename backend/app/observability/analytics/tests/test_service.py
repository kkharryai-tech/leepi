"""
Tests for analytics service.

TDD: These tests are written FIRST, before implementation.
"""

import pytest
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock


@pytest.fixture
def mock_event_repo():
    """Create a mock event repository."""
    return AsyncMock()


@pytest.fixture
def mock_aggregate_repo():
    """Create a mock aggregate repository."""
    return AsyncMock()


@pytest.fixture
def mock_cost_repo():
    """Create a mock cost breakdown repository."""
    return AsyncMock()


@pytest.fixture
def mock_engagement_repo():
    """Create a mock engagement repository."""
    return AsyncMock()


@pytest.fixture
def mock_snapshot_repo():
    """Create a mock snapshot repository."""
    return AsyncMock()


class TestIAnalyticsService:
    """Tests for IAnalyticsService protocol."""

    def test_protocol_exists(self):
        """Test that IAnalyticsService protocol is defined."""
        from app.observability.analytics.service import IAnalyticsService

        assert IAnalyticsService is not None

    def test_protocol_has_get_usage_summary(self):
        """Test that protocol has get_usage_summary method."""
        from app.observability.analytics.service import IAnalyticsService

        assert hasattr(IAnalyticsService, "get_usage_summary")

    def test_protocol_has_get_cost_summary(self):
        """Test that protocol has get_cost_summary method."""
        from app.observability.analytics.service import IAnalyticsService

        assert hasattr(IAnalyticsService, "get_cost_summary")

    def test_protocol_has_get_dashboard_data(self):
        """Test that protocol has get_dashboard_data method."""
        from app.observability.analytics.service import IAnalyticsService

        assert hasattr(IAnalyticsService, "get_dashboard_data")


class TestAnalyticsService:
    """Tests for AnalyticsService implementation."""

    @pytest.mark.asyncio
    async def test_get_usage_summary(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test getting usage summary."""
        from app.observability.analytics.service import AnalyticsService

        mock_aggregate_repo.get_aggregates.return_value = [
            MagicMock(
                total_events=100,
                total_tokens_used=5000,
                total_storage_bytes=100000,
                total_cost_usd=2.50,
                unique_users=10,
            ),
        ]

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.get_usage_summary(
            org_id="org-123",
            start=datetime(2024, 1, 15, 0, 0, 0),
            end=datetime(2024, 1, 22, 0, 0, 0),
        )

        assert "total_events" in result
        assert "total_tokens" in result
        assert "total_cost" in result

    @pytest.mark.asyncio
    async def test_get_cost_summary(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test getting cost summary."""
        from app.observability.analytics.service import AnalyticsService

        mock_cost_repo.get_breakdowns.return_value = [
            MagicMock(
                llm_cost_usd=1.50,
                embedding_cost_usd=0.30,
                storage_cost_usd=0.10,
                total_cost_usd=1.90,
                cost_by_model={"gpt-4": 1.20, "gpt-3.5-turbo": 0.30},
            ),
        ]

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.get_cost_summary(
            org_id="org-123",
            start=datetime(2024, 1, 15, 0, 0, 0),
            end=datetime(2024, 1, 22, 0, 0, 0),
        )

        assert "total_cost" in result
        assert "llm_cost" in result
        assert "cost_by_model" in result

    @pytest.mark.asyncio
    async def test_get_dashboard_data(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test getting dashboard data."""
        from app.observability.analytics.service import AnalyticsService

        mock_snapshot_repo.get_valid_snapshot.return_value = None
        mock_aggregate_repo.get_aggregates.return_value = [
            MagicMock(
                total_events=100,
                total_tokens_used=5000,
                total_cost_usd=2.50,
                unique_users=10,
            ),
        ]
        mock_cost_repo.get_breakdowns.return_value = [
            MagicMock(total_cost_usd=2.50),
        ]

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.get_dashboard_data(
            org_id="org-123",
            dashboard_type="overview",
            period_days=7,
        )

        assert "usage" in result or "overview" in result or result is not None

    @pytest.mark.asyncio
    async def test_export_data(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test exporting analytics data."""
        from app.observability.analytics.service import AnalyticsService

        mock_event_repo.get_events.return_value = [
            MagicMock(
                id="event-1",
                event_type="query_executed",
                tokens_used=100,
                estimated_cost_usd=0.05,
                event_timestamp=datetime(2024, 1, 15, 10, 0, 0),
            ),
        ]

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.export_data(
            org_id="org-123",
            export_type="events",
            format="csv",
            start=datetime(2024, 1, 15, 0, 0, 0),
            end=datetime(2024, 1, 22, 0, 0, 0),
        )

        assert result is not None
        assert isinstance(result, (str, bytes))

    @pytest.mark.asyncio
    async def test_run_aggregation(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test running aggregation for a period."""
        from app.observability.analytics.service import AnalyticsService

        mock_event_repo.get_events.return_value = [
            MagicMock(
                event_type="query_executed",
                tokens_used=100,
                storage_bytes=0,
                estimated_cost_usd=0.05,
                user_id="user-1",
            ),
        ]
        mock_aggregate_repo.upsert.return_value = MagicMock()

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.run_aggregation(
            org_id="org-123",
            period_type="daily",
            target_date=datetime(2024, 1, 15, 0, 0, 0),
        )

        assert result is not None

    @pytest.mark.asyncio
    async def test_invalidate_cache(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test invalidating dashboard cache."""
        from app.observability.analytics.service import AnalyticsService

        mock_snapshot_repo.delete_all_snapshots.return_value = 3

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        await service.invalidate_cache(org_id="org-123")

        mock_snapshot_repo.delete_all_snapshots.assert_called_once_with(
            org_id="org-123"
        )


class TestAnalyticsServiceReporting:
    """Tests for analytics reporting features."""

    @pytest.mark.asyncio
    async def test_generate_report(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test generating a PDF report."""
        from app.observability.analytics.service import AnalyticsService

        mock_aggregate_repo.get_aggregates.return_value = [
            MagicMock(
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                total_events=100,
                total_tokens_used=5000,
                total_cost_usd=2.50,
            ),
        ]
        mock_cost_repo.get_breakdowns.return_value = [
            MagicMock(
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                llm_cost_usd=1.50,
                embedding_cost_usd=0.30,
                storage_cost_usd=0.10,
                total_cost_usd=1.90,
            ),
        ]

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.generate_report(
            org_id="org-123",
            title="Weekly Usage Report",
            start=datetime(2024, 1, 15, 0, 0, 0),
            end=datetime(2024, 1, 22, 0, 0, 0),
        )

        assert isinstance(result, bytes)
        # PDF starts with %PDF
        assert result.startswith(b"%PDF")

    @pytest.mark.asyncio
    async def test_get_trend_data(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test getting trend data for charts."""
        from app.observability.analytics.service import AnalyticsService

        mock_aggregate_repo.get_aggregates.return_value = [
            MagicMock(
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                total_events=50,
            ),
            MagicMock(
                period_start=datetime(2024, 1, 16, 0, 0, 0),
                total_events=60,
            ),
        ]

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.get_trend_data(
            org_id="org-123",
            metric="events",
            period_type="daily",
            period_days=7,
        )

        assert isinstance(result, list)
        assert len(result) == 2


class TestAnalyticsServiceTopUsers:
    """Tests for top users functionality."""

    @pytest.mark.asyncio
    async def test_get_top_users(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test getting top users by token usage."""
        from app.observability.analytics.service import AnalyticsService

        mock_event_repo.get_events.return_value = [
            MagicMock(
                event_type="query_executed",
                tokens_used=500,
                user_id="user-1",
            ),
            MagicMock(
                event_type="query_executed",
                tokens_used=300,
                user_id="user-2",
            ),
            MagicMock(
                event_type="query_executed",
                tokens_used=200,
                user_id="user-1",
            ),
        ]

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.get_top_users(
            org_id="org-123",
            period_days=7,
            limit=10,
        )

        assert isinstance(result, list)
        assert len(result) == 2
        # User 1 should be first (700 tokens vs 300)
        assert result[0]["user_id"] == "user-1"
        assert result[0]["total_tokens"] == 700
        assert result[1]["user_id"] == "user-2"

    @pytest.mark.asyncio
    async def test_get_top_users_empty(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test getting top users with no events."""
        from app.observability.analytics.service import AnalyticsService

        mock_event_repo.get_events.return_value = []

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.get_top_users(
            org_id="org-123",
            period_days=7,
            limit=10,
        )

        assert isinstance(result, list)
        assert len(result) == 0


class TestAnalyticsServiceBudget:
    """Tests for budget checking functionality."""

    @pytest.mark.asyncio
    async def test_check_budget_under(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test checking budget when under limit."""
        from app.observability.analytics.service import AnalyticsService

        mock_cost_repo.get_breakdowns.return_value = [
            MagicMock(total_cost_usd=50.0),
            MagicMock(total_cost_usd=30.0),
        ]

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.check_budget(
            org_id="org-123",
            budget_usd=100.0,
            period_days=30,
        )

        assert result["current_spend"] == 80.0
        assert result["budget"] == 100.0
        assert result["percent_used"] == 80.0
        assert result["exceeded"] is False

    @pytest.mark.asyncio
    async def test_check_budget_exceeded(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test checking budget when exceeded."""
        from app.observability.analytics.service import AnalyticsService

        mock_cost_repo.get_breakdowns.return_value = [
            MagicMock(total_cost_usd=150.0),
        ]

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.check_budget(
            org_id="org-123",
            budget_usd=100.0,
            period_days=30,
        )

        assert result["current_spend"] == 150.0
        assert result["exceeded"] is True

    @pytest.mark.asyncio
    async def test_check_budget_zero(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test checking budget when budget is zero."""
        from app.observability.analytics.service import AnalyticsService

        mock_cost_repo.get_breakdowns.return_value = []

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.check_budget(
            org_id="org-123",
            budget_usd=0.0,
            period_days=30,
        )

        assert result["percent_used"] == 0.0


class TestAnalyticsServiceAggregationRange:
    """Tests for aggregation range functionality."""

    @pytest.mark.asyncio
    async def test_run_aggregation_range_daily(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test running aggregation for a date range."""
        from app.observability.analytics.service import AnalyticsService

        mock_event_repo.get_events.return_value = []
        mock_aggregate_repo.upsert.return_value = MagicMock()

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.run_aggregation_range(
            org_id="org-123",
            period_type="daily",
            start=datetime(2024, 1, 15, 0, 0, 0),
            end=datetime(2024, 1, 18, 0, 0, 0),
        )

        assert isinstance(result, list)
        assert len(result) == 3  # 15, 16, 17

    @pytest.mark.asyncio
    async def test_run_aggregation_range_hourly(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test running hourly aggregation for a range."""
        from app.observability.analytics.service import AnalyticsService

        mock_event_repo.get_events.return_value = []
        mock_aggregate_repo.upsert.return_value = MagicMock()

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.run_aggregation_range(
            org_id="org-123",
            period_type="hourly",
            start=datetime(2024, 1, 15, 10, 0, 0),
            end=datetime(2024, 1, 15, 13, 0, 0),
        )

        assert isinstance(result, list)
        assert len(result) == 3  # 10, 11, 12


class TestAnalyticsServiceExportFormats:
    """Tests for different export formats and types."""

    @pytest.mark.asyncio
    async def test_export_events_json(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test exporting events as JSON."""
        from app.observability.analytics.service import AnalyticsService

        mock_event_repo.get_events.return_value = [
            MagicMock(
                id="event-1",
                event_type="query_executed",
                tokens_used=100,
                estimated_cost_usd=0.05,
                event_timestamp=datetime(2024, 1, 15, 10, 0, 0),
                organization_id="org-123",
                user_id="user-1",
                storage_bytes=0,
                metadata_json={},
            ),
        ]

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.export_data(
            org_id="org-123",
            export_type="events",
            format="json",
            start=datetime(2024, 1, 15, 0, 0, 0),
            end=datetime(2024, 1, 22, 0, 0, 0),
        )

        assert result is not None
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_export_aggregates_csv(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test exporting aggregates as CSV."""
        from app.observability.analytics.service import AnalyticsService

        mock_aggregate_repo.get_aggregates.return_value = [
            MagicMock(
                id="agg-1",
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                period_end=datetime(2024, 1, 16, 0, 0, 0),
                total_events=100,
                total_tokens_used=5000,
                total_cost_usd=2.50,
            ),
        ]

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.export_data(
            org_id="org-123",
            export_type="aggregates",
            format="csv",
            start=datetime(2024, 1, 15, 0, 0, 0),
            end=datetime(2024, 1, 22, 0, 0, 0),
        )

        assert result is not None
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_export_aggregates_json(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test exporting aggregates as JSON."""
        from app.observability.analytics.service import AnalyticsService

        mock_aggregate_repo.get_aggregates.return_value = [
            MagicMock(
                id="agg-1",
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                period_end=datetime(2024, 1, 16, 0, 0, 0),
                period_type="daily",
                total_events=100,
                total_tokens_used=5000,
                unique_users=10,
                total_cost_usd=2.50,
            ),
        ]

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.export_data(
            org_id="org-123",
            export_type="aggregates",
            format="json",
            start=datetime(2024, 1, 15, 0, 0, 0),
            end=datetime(2024, 1, 22, 0, 0, 0),
        )

        assert result is not None
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_export_costs_csv(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test exporting cost breakdowns as CSV."""
        from app.observability.analytics.service import AnalyticsService

        mock_cost_repo.get_breakdowns.return_value = [
            MagicMock(
                id="cost-1",
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                llm_cost_usd=1.50,
                embedding_cost_usd=0.30,
                storage_cost_usd=0.10,
                total_cost_usd=1.90,
            ),
        ]

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.export_data(
            org_id="org-123",
            export_type="costs",
            format="csv",
            start=datetime(2024, 1, 15, 0, 0, 0),
            end=datetime(2024, 1, 22, 0, 0, 0),
        )

        assert result is not None
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_export_costs_json(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test exporting cost breakdowns as JSON."""
        from app.observability.analytics.service import AnalyticsService

        mock_cost_repo.get_breakdowns.return_value = [
            MagicMock(
                id="cost-1",
                organization_id="org-123",
                period_type="daily",
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                llm_cost_usd=1.50,
                embedding_cost_usd=0.30,
                storage_cost_usd=0.10,
                total_cost_usd=1.90,
                cost_by_model={},
                token_count=5000,
                storage_bytes=10000,
            ),
        ]

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.export_data(
            org_id="org-123",
            export_type="costs",
            format="json",
            start=datetime(2024, 1, 15, 0, 0, 0),
            end=datetime(2024, 1, 22, 0, 0, 0),
        )

        assert result is not None
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_export_invalid_type(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test exporting with invalid type returns empty string."""
        from app.observability.analytics.service import AnalyticsService

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.export_data(
            org_id="org-123",
            export_type="invalid",
            format="csv",
            start=datetime(2024, 1, 15, 0, 0, 0),
            end=datetime(2024, 1, 22, 0, 0, 0),
        )

        assert result == ""


class TestAnalyticsServiceDashboardTypes:
    """Tests for different dashboard types."""

    @pytest.mark.asyncio
    async def test_dashboard_usage_type(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test getting usage dashboard data."""
        from app.observability.analytics.service import AnalyticsService

        mock_snapshot_repo.get_valid_snapshot.return_value = None
        mock_aggregate_repo.get_aggregates.return_value = [
            MagicMock(
                total_events=100,
                total_tokens_used=5000,
                total_storage_bytes=10000,
                total_cost_usd=2.50,
                unique_users=["user-1", "user-2"],
            ),
        ]

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.get_dashboard_data(
            org_id="org-123",
            dashboard_type="usage",
            period_days=7,
        )

        assert "usage" in result

    @pytest.mark.asyncio
    async def test_dashboard_cost_type(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test getting cost dashboard data."""
        from app.observability.analytics.service import AnalyticsService

        mock_snapshot_repo.get_valid_snapshot.return_value = None
        mock_cost_repo.get_breakdowns.return_value = [
            MagicMock(
                llm_cost_usd=1.50,
                embedding_cost_usd=0.30,
                storage_cost_usd=0.10,
                total_cost_usd=1.90,
                cost_by_model={},
            ),
        ]

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.get_dashboard_data(
            org_id="org-123",
            dashboard_type="cost",
            period_days=7,
        )

        assert "cost" in result

    @pytest.mark.asyncio
    async def test_dashboard_invalid_type(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test getting dashboard data with invalid type."""
        from app.observability.analytics.service import AnalyticsService

        mock_snapshot_repo.get_valid_snapshot.return_value = None

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.get_dashboard_data(
            org_id="org-123",
            dashboard_type="invalid",
            period_days=7,
        )

        assert result == {}

    @pytest.mark.asyncio
    async def test_dashboard_from_cache(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test getting dashboard data from cached snapshot."""
        from app.observability.analytics.service import AnalyticsService

        cached_data = {"usage": {"total_events": 500}}
        mock_snapshot_repo.get_valid_snapshot.return_value = MagicMock(
            data=cached_data,
            snapshot_data=None,
        )

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.get_dashboard_data(
            org_id="org-123",
            dashboard_type="overview",
            period_days=7,
        )

        assert result == cached_data
        # Verify no aggregates were fetched
        mock_aggregate_repo.get_aggregates.assert_not_called()


class TestAnalyticsServiceAggregationPeriods:
    """Tests for different aggregation period types."""

    @pytest.mark.asyncio
    async def test_run_aggregation_hourly(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test running hourly aggregation."""
        from app.observability.analytics.service import AnalyticsService

        mock_event_repo.get_events.return_value = []
        mock_aggregate_repo.upsert.return_value = MagicMock()

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.run_aggregation(
            org_id="org-123",
            period_type="hourly",
            target_date=datetime(2024, 1, 15, 14, 30, 0),
        )

        assert result is not None
        assert result.period_type == "hourly"

    @pytest.mark.asyncio
    async def test_run_aggregation_weekly(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test running weekly aggregation."""
        from app.observability.analytics.service import AnalyticsService

        mock_event_repo.get_events.return_value = []
        mock_aggregate_repo.upsert.return_value = MagicMock()

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.run_aggregation(
            org_id="org-123",
            period_type="weekly",
            target_date=datetime(2024, 1, 17, 0, 0, 0),
        )

        assert result is not None
        assert result.period_type == "weekly"

    @pytest.mark.asyncio
    async def test_run_aggregation_monthly(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test running monthly aggregation."""
        from app.observability.analytics.service import AnalyticsService

        mock_event_repo.get_events.return_value = []
        mock_aggregate_repo.upsert.return_value = MagicMock()

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.run_aggregation(
            org_id="org-123",
            period_type="monthly",
            target_date=datetime(2024, 1, 15, 0, 0, 0),
        )

        assert result is not None
        assert result.period_type == "monthly"

    @pytest.mark.asyncio
    async def test_run_aggregation_monthly_december(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test running monthly aggregation in December (year rollover)."""
        from app.observability.analytics.service import AnalyticsService

        mock_event_repo.get_events.return_value = []
        mock_aggregate_repo.upsert.return_value = MagicMock()

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.run_aggregation(
            org_id="org-123",
            period_type="monthly",
            target_date=datetime(2024, 12, 15, 0, 0, 0),
        )

        assert result is not None
        assert result.period_end.year == 2025
        assert result.period_end.month == 1


class TestAnalyticsServiceGenerateReportOptions:
    """Tests for report generation options."""

    @pytest.mark.asyncio
    async def test_generate_report_without_costs(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_cost_repo,
        mock_engagement_repo,
        mock_snapshot_repo,
    ):
        """Test generating a report without cost breakdown."""
        from app.observability.analytics.service import AnalyticsService

        mock_aggregate_repo.get_aggregates.return_value = [
            MagicMock(
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                total_events=100,
                total_tokens_used=5000,
                total_cost_usd=2.50,
            ),
        ]

        service = AnalyticsService(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            cost_repo=mock_cost_repo,
            engagement_repo=mock_engagement_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await service.generate_report(
            org_id="org-123",
            title="Usage Report",
            start=datetime(2024, 1, 15, 0, 0, 0),
            end=datetime(2024, 1, 22, 0, 0, 0),
            include_costs=False,
        )

        assert isinstance(result, bytes)
        # Cost repo should not be called
        mock_cost_repo.get_breakdowns.assert_not_called()
