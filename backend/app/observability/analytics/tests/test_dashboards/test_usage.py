"""
Tests for usage dashboard.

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
def mock_snapshot_repo():
    """Create a mock snapshot repository."""
    repo = AsyncMock()
    # Default to no cached snapshot
    repo.get_valid_snapshot.return_value = None
    return repo


class TestUsageDashboard:
    """Tests for UsageDashboard."""

    @pytest.mark.asyncio
    async def test_get_overview_returns_dashboard_data(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_snapshot_repo,
    ):
        """Test getting usage overview."""
        from app.observability.analytics.dashboards.usage import UsageDashboard

        # Setup mock aggregates
        mock_aggregate_repo.get_aggregates.return_value = [
            MagicMock(
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                total_events=100,
                total_tokens_used=5000,
                total_cost_usd=2.50,
                unique_users=10,
            ),
        ]

        dashboard = UsageDashboard(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await dashboard.get_overview(
            org_id="org-123",
            period_days=7,
        )

        assert "total_events" in result
        assert "total_tokens" in result
        assert "total_cost" in result
        assert "active_users" in result

    @pytest.mark.asyncio
    async def test_get_overview_uses_cache(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_snapshot_repo,
    ):
        """Test that overview uses cached snapshot when available."""
        from app.observability.analytics.dashboards.usage import UsageDashboard

        # Setup cached snapshot
        mock_snapshot_repo.get_valid_snapshot.return_value = MagicMock(
            snapshot_data={
                "total_events": 100,
                "total_tokens": 5000,
                "total_cost": 2.50,
                "active_users": 10,
            },
            valid_until=datetime.utcnow() + timedelta(minutes=10),
        )

        dashboard = UsageDashboard(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await dashboard.get_overview(org_id="org-123", period_days=7)

        # Should not query aggregates if cache hit
        mock_aggregate_repo.get_aggregates.assert_not_called()
        assert result["total_events"] == 100

    @pytest.mark.asyncio
    async def test_get_trend_data(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_snapshot_repo,
    ):
        """Test getting trend data for charts."""
        from app.observability.analytics.dashboards.usage import UsageDashboard

        mock_aggregate_repo.get_aggregates.return_value = [
            MagicMock(
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                total_events=50,
                total_tokens_used=2500,
            ),
            MagicMock(
                period_start=datetime(2024, 1, 16, 0, 0, 0),
                total_events=60,
                total_tokens_used=3000,
            ),
        ]

        dashboard = UsageDashboard(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await dashboard.get_trend_data(
            org_id="org-123",
            metric="events",
            period_type="daily",
            period_days=7,
        )

        assert isinstance(result, list)
        assert len(result) == 2
        assert "date" in result[0]
        assert "value" in result[0]

    @pytest.mark.asyncio
    async def test_get_breakdown_by_event_type(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_snapshot_repo,
    ):
        """Test getting breakdown by event type."""
        from app.observability.analytics.dashboards.usage import UsageDashboard

        mock_aggregate_repo.get_aggregates.return_value = [
            MagicMock(
                event_counts={
                    "query_executed": 50,
                    "search_executed": 30,
                    "document_uploaded": 20,
                },
            ),
        ]

        dashboard = UsageDashboard(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await dashboard.get_breakdown_by_event_type(
            org_id="org-123",
            period_days=7,
        )

        assert isinstance(result, dict)
        assert "query_executed" in result
        assert result["query_executed"] == 50

    @pytest.mark.asyncio
    async def test_invalidate_cache(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_snapshot_repo,
    ):
        """Test cache invalidation."""
        from app.observability.analytics.dashboards.usage import UsageDashboard

        mock_snapshot_repo.delete_snapshot.return_value = True

        dashboard = UsageDashboard(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        await dashboard.invalidate_cache(
            org_id="org-123",
            dashboard_type="usage_overview",
        )

        mock_snapshot_repo.delete_snapshot.assert_called_once()


class TestUsageDashboardMetrics:
    """Tests for specific usage metrics."""

    @pytest.mark.asyncio
    async def test_get_top_users(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_snapshot_repo,
    ):
        """Test getting top users by usage."""
        from app.observability.analytics.dashboards.usage import UsageDashboard

        mock_event_repo.get_events.return_value = [
            MagicMock(user_id="user-1", tokens_used=1000),
            MagicMock(user_id="user-1", tokens_used=500),
            MagicMock(user_id="user-2", tokens_used=800),
            MagicMock(user_id="user-3", tokens_used=200),
        ]

        dashboard = UsageDashboard(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await dashboard.get_top_users(
            org_id="org-123",
            period_days=7,
            limit=10,
        )

        assert isinstance(result, list)
        # user-1 should be first with 1500 tokens
        assert result[0]["user_id"] == "user-1"
        assert result[0]["total_tokens"] == 1500

    @pytest.mark.asyncio
    async def test_get_hourly_distribution(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_snapshot_repo,
    ):
        """Test getting hourly usage distribution."""
        from app.observability.analytics.dashboards.usage import UsageDashboard

        # Create events with different hours
        mock_event_repo.get_events.return_value = [
            MagicMock(event_timestamp=datetime(2024, 1, 15, 9, 30, 0)),
            MagicMock(event_timestamp=datetime(2024, 1, 15, 9, 45, 0)),
            MagicMock(event_timestamp=datetime(2024, 1, 15, 14, 0, 0)),
        ]

        dashboard = UsageDashboard(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await dashboard.get_hourly_distribution(
            org_id="org-123",
            period_days=7,
        )

        assert isinstance(result, dict)
        assert len(result) == 24  # 24 hours
        assert result[9] == 2  # 2 events at hour 9
        assert result[14] == 1  # 1 event at hour 14

    @pytest.mark.asyncio
    async def test_get_period_comparison(
        self,
        mock_event_repo,
        mock_aggregate_repo,
        mock_snapshot_repo,
    ):
        """Test period-over-period comparison."""
        from app.observability.analytics.dashboards.usage import UsageDashboard

        # Current period aggregates
        current_aggregates = [
            MagicMock(total_events=100, total_tokens_used=5000),
        ]
        # Previous period aggregates
        previous_aggregates = [
            MagicMock(total_events=80, total_tokens_used=4000),
        ]

        mock_aggregate_repo.get_aggregates.side_effect = [
            current_aggregates,
            previous_aggregates,
        ]

        dashboard = UsageDashboard(
            event_repo=mock_event_repo,
            aggregate_repo=mock_aggregate_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await dashboard.get_period_comparison(
            org_id="org-123",
            period_days=7,
        )

        assert "current" in result
        assert "previous" in result
        assert "change_percent" in result
        assert result["change_percent"]["events"] == 25.0  # (100-80)/80 * 100
