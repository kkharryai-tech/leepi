"""
Tests for overview dashboard.

TDD: These tests are written FIRST, before implementation.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from datetime import datetime, timedelta
from uuid import uuid4


class TestOverviewDashboard:
    """Tests for OverviewDashboard."""

    @pytest.fixture
    def mock_aggregate_repo(self):
        """Create a mock aggregate repository."""
        return AsyncMock()

    @pytest.fixture
    def mock_event_repo(self):
        """Create a mock event repository."""
        return AsyncMock()

    @pytest.fixture
    def dashboard(self, mock_aggregate_repo, mock_event_repo):
        """Create an OverviewDashboard with mocked dependencies."""
        from app.observability.analytics.dashboards.overview import OverviewDashboard
        return OverviewDashboard(
            aggregate_repo=mock_aggregate_repo,
            event_repo=mock_event_repo,
        )

    @pytest.mark.asyncio
    async def test_get_summary_returns_dict(self, dashboard, mock_aggregate_repo, org_id):
        """Test that get_summary returns a dictionary."""
        mock_aggregate_repo.get_latest.return_value = MagicMock(
            total_tokens_used=5000,
            total_cost_usd=2.50,
            queries_executed=100,
            document_uploads=10,
            active_users=5,
        )

        result = await dashboard.get_summary(org_id)

        assert isinstance(result, dict)
        assert "total_tokens" in result
        assert "total_cost" in result
        assert "query_count" in result
        assert "document_count" in result
        assert "active_users" in result

    @pytest.mark.asyncio
    async def test_get_summary_empty_data(self, dashboard, mock_aggregate_repo, org_id):
        """Test get_summary with no data."""
        mock_aggregate_repo.get_latest.return_value = None

        result = await dashboard.get_summary(org_id)

        assert result["total_tokens"] == 0
        assert result["total_cost"] == 0.0
        assert result["query_count"] == 0

    @pytest.mark.asyncio
    async def test_get_time_series_returns_list(self, dashboard, mock_aggregate_repo, org_id):
        """Test that get_time_series returns a list of data points."""
        mock_aggregate_repo.get_for_period.return_value = [
            MagicMock(
                period_start=datetime(2024, 1, 15),
                total_tokens_used=1000,
                queries_executed=50,
                total_cost_usd=0.50,
            ),
            MagicMock(
                period_start=datetime(2024, 1, 16),
                total_tokens_used=1500,
                queries_executed=75,
                total_cost_usd=0.75,
            ),
        ]

        result = await dashboard.get_time_series(
            org_id,
            start=datetime(2024, 1, 15),
            end=datetime(2024, 1, 17),
        )

        assert isinstance(result, list)
        assert len(result) == 2
        assert "timestamp" in result[0]
        assert "tokens" in result[0]
        assert "queries" in result[0]

    @pytest.mark.asyncio
    async def test_get_recent_activity_returns_list(self, dashboard, mock_event_repo, org_id):
        """Test that get_recent_activity returns recent events."""
        mock_event_repo.get_recent.return_value = [
            MagicMock(
                event_type="query_executed",
                event_timestamp=datetime.utcnow(),
                user_id=str(uuid4()),
            ),
            MagicMock(
                event_type="document_uploaded",
                event_timestamp=datetime.utcnow() - timedelta(minutes=5),
                user_id=str(uuid4()),
            ),
        ]

        result = await dashboard.get_recent_activity(org_id, limit=10)

        assert isinstance(result, list)
        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_generate_snapshot(self, dashboard, mock_aggregate_repo, mock_event_repo, org_id):
        """Test generating a complete dashboard snapshot."""
        mock_aggregate_repo.get_latest.return_value = MagicMock(
            total_tokens_used=5000,
            total_cost_usd=2.50,
            queries_executed=100,
            document_uploads=10,
            active_users=5,
        )
        mock_aggregate_repo.get_for_period.return_value = []
        mock_event_repo.get_recent.return_value = []

        result = await dashboard.generate_snapshot(org_id)

        assert "summary" in result
        assert "time_series" in result
        assert "recent_activity" in result
        assert "generated_at" in result
