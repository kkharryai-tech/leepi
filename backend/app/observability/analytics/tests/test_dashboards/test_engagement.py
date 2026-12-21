"""
Tests for engagement dashboard.

TDD: These tests are written FIRST, before implementation.
"""

import pytest
from datetime import datetime, timedelta, date
from unittest.mock import AsyncMock, MagicMock


@pytest.fixture
def mock_engagement_repo():
    """Create a mock engagement repository."""
    return AsyncMock()


@pytest.fixture
def mock_event_repo():
    """Create a mock event repository."""
    return AsyncMock()


class TestEngagementDashboard:
    """Tests for EngagementDashboard."""

    @pytest.mark.asyncio
    async def test_get_engagement_summary(
        self,
        mock_engagement_repo,
        mock_event_repo,
    ):
        """Test getting engagement summary."""
        from app.observability.analytics.dashboards.engagement import EngagementDashboard

        mock_engagement_repo.get_for_period.return_value = [
            MagicMock(
                user_id="user-1",
                sessions=5,
                queries=20,
                documents_uploaded=3,
                engagement_score=0.8,
            ),
            MagicMock(
                user_id="user-2",
                sessions=3,
                queries=15,
                documents_uploaded=2,
                engagement_score=0.6,
            ),
        ]

        dashboard = EngagementDashboard(
            engagement_repo=mock_engagement_repo,
            event_repo=mock_event_repo,
        )

        result = await dashboard.get_engagement_summary(
            org_id="org-123",
            start=datetime(2024, 1, 1),
            end=datetime(2024, 1, 31),
        )

        assert "total_sessions" in result
        assert "total_queries" in result
        assert "avg_engagement_score" in result
        assert result["total_sessions"] == 8  # 5 + 3
        assert result["total_queries"] == 35  # 20 + 15
        assert result["active_users"] == 2

    @pytest.mark.asyncio
    async def test_get_engagement_summary_empty(
        self,
        mock_engagement_repo,
        mock_event_repo,
    ):
        """Test engagement summary with no data."""
        from app.observability.analytics.dashboards.engagement import EngagementDashboard

        mock_engagement_repo.get_for_period.return_value = []

        dashboard = EngagementDashboard(
            engagement_repo=mock_engagement_repo,
            event_repo=mock_event_repo,
        )

        result = await dashboard.get_engagement_summary(
            org_id="org-123",
            start=datetime(2024, 1, 1),
            end=datetime(2024, 1, 31),
        )

        assert result["total_sessions"] == 0
        assert result["total_queries"] == 0
        assert result["avg_engagement_score"] == 0.0
        assert result["active_users"] == 0

    @pytest.mark.asyncio
    async def test_get_top_engaged_users(
        self,
        mock_engagement_repo,
        mock_event_repo,
    ):
        """Test getting top engaged users."""
        from app.observability.analytics.dashboards.engagement import EngagementDashboard

        mock_engagement_repo.get_for_period.return_value = [
            MagicMock(
                user_id="user-1",
                sessions=10,
                queries=50,
                engagement_score=0.9,
            ),
            MagicMock(
                user_id="user-2",
                sessions=5,
                queries=25,
                engagement_score=0.7,
            ),
            MagicMock(
                user_id="user-1",
                sessions=8,
                queries=40,
                engagement_score=0.85,
            ),
        ]

        dashboard = EngagementDashboard(
            engagement_repo=mock_engagement_repo,
            event_repo=mock_event_repo,
        )

        result = await dashboard.get_top_engaged_users(
            org_id="org-123",
            start=datetime(2024, 1, 1),
            end=datetime(2024, 1, 31),
            limit=10,
        )

        assert isinstance(result, list)
        assert len(result) == 2  # Two unique users
        # User 1 should be first (higher avg score)
        assert result[0]["user_id"] == "user-1"

    @pytest.mark.asyncio
    async def test_get_engagement_time_series(
        self,
        mock_engagement_repo,
        mock_event_repo,
    ):
        """Test getting engagement time series data."""
        from app.observability.analytics.dashboards.engagement import EngagementDashboard

        mock_engagement_repo.get_for_period.return_value = [
            MagicMock(
                user_id="user-1",
                date=date(2024, 1, 15),
                sessions=5,
                queries=20,
                engagement_score=0.8,
            ),
            MagicMock(
                user_id="user-2",
                date=date(2024, 1, 15),
                sessions=3,
                queries=15,
                engagement_score=0.6,
            ),
            MagicMock(
                user_id="user-1",
                date=date(2024, 1, 16),
                sessions=6,
                queries=25,
                engagement_score=0.85,
            ),
        ]

        dashboard = EngagementDashboard(
            engagement_repo=mock_engagement_repo,
            event_repo=mock_event_repo,
        )

        result = await dashboard.get_engagement_time_series(
            org_id="org-123",
            start=datetime(2024, 1, 1),
            end=datetime(2024, 1, 31),
        )

        assert isinstance(result, list)
        assert len(result) == 2  # Two dates
        assert "date" in result[0]
        assert "sessions" in result[0]
        assert "queries" in result[0]

    @pytest.mark.asyncio
    async def test_generate_snapshot(
        self,
        mock_engagement_repo,
        mock_event_repo,
    ):
        """Test generating complete dashboard snapshot."""
        from app.observability.analytics.dashboards.engagement import EngagementDashboard

        mock_engagement_repo.get_for_period.return_value = [
            MagicMock(
                user_id="user-1",
                date=date(2024, 1, 15),
                sessions=5,
                queries=20,
                documents_uploaded=2,
                engagement_score=0.8,
            ),
        ]

        dashboard = EngagementDashboard(
            engagement_repo=mock_engagement_repo,
            event_repo=mock_event_repo,
        )

        result = await dashboard.generate_snapshot(org_id="org-123")

        assert "summary" in result
        assert "top_users" in result
        assert "time_series" in result
        assert "generated_at" in result


class TestEngagementDashboardEdgeCases:
    """Edge case tests for engagement dashboard."""

    @pytest.mark.asyncio
    async def test_same_user_multiple_days(
        self,
        mock_engagement_repo,
        mock_event_repo,
    ):
        """Test aggregation when same user has records on multiple days."""
        from app.observability.analytics.dashboards.engagement import EngagementDashboard

        mock_engagement_repo.get_for_period.return_value = [
            MagicMock(
                user_id="user-1",
                date=date(2024, 1, 15),
                sessions=5,
                queries=20,
                documents_uploaded=2,
                engagement_score=0.8,
            ),
            MagicMock(
                user_id="user-1",
                date=date(2024, 1, 16),
                sessions=6,
                queries=25,
                documents_uploaded=3,
                engagement_score=0.9,
            ),
        ]

        dashboard = EngagementDashboard(
            engagement_repo=mock_engagement_repo,
            event_repo=mock_event_repo,
        )

        result = await dashboard.get_engagement_summary(
            org_id="org-123",
            start=datetime(2024, 1, 1),
            end=datetime(2024, 1, 31),
        )

        # Same user, so active_users should be 1
        assert result["active_users"] == 1
        # But totals should sum
        assert result["total_sessions"] == 11
        assert result["total_queries"] == 45
