"""
Tests for cost dashboard.

TDD: These tests are written FIRST, before implementation.
"""

import pytest
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock


@pytest.fixture
def mock_cost_repo():
    """Create a mock cost breakdown repository."""
    return AsyncMock()


@pytest.fixture
def mock_snapshot_repo():
    """Create a mock snapshot repository."""
    repo = AsyncMock()
    # Default to no cached snapshot
    repo.get_valid_snapshot.return_value = None
    return repo


class TestCostDashboard:
    """Tests for CostDashboard."""

    @pytest.mark.asyncio
    async def test_get_cost_overview(
        self,
        mock_cost_repo,
        mock_snapshot_repo,
    ):
        """Test getting cost overview."""
        from app.observability.analytics.dashboards.cost import CostDashboard

        mock_cost_repo.get_breakdowns.return_value = [
            MagicMock(
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                llm_cost_usd=1.50,
                embedding_cost_usd=0.30,
                storage_cost_usd=0.10,
                total_cost_usd=1.90,
            ),
            MagicMock(
                period_start=datetime(2024, 1, 16, 0, 0, 0),
                llm_cost_usd=2.00,
                embedding_cost_usd=0.40,
                storage_cost_usd=0.10,
                total_cost_usd=2.50,
            ),
        ]

        dashboard = CostDashboard(
            cost_repo=mock_cost_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await dashboard.get_cost_overview(
            org_id="org-123",
            period_days=7,
        )

        assert "total_cost" in result
        assert "llm_cost" in result
        assert "embedding_cost" in result
        assert "storage_cost" in result
        assert result["total_cost"] == 4.40

    @pytest.mark.asyncio
    async def test_get_cost_by_model(
        self,
        mock_cost_repo,
        mock_snapshot_repo,
    ):
        """Test getting cost breakdown by model."""
        from app.observability.analytics.dashboards.cost import CostDashboard

        mock_cost_repo.get_breakdowns.return_value = [
            MagicMock(
                cost_by_model={
                    "gpt-4": 1.20,
                    "gpt-3.5-turbo": 0.30,
                },
            ),
            MagicMock(
                cost_by_model={
                    "gpt-4": 1.50,
                    "gpt-3.5-turbo": 0.50,
                },
            ),
        ]

        dashboard = CostDashboard(
            cost_repo=mock_cost_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await dashboard.get_cost_by_model(
            org_id="org-123",
            period_days=7,
        )

        assert isinstance(result, dict)
        assert "gpt-4" in result
        assert "gpt-3.5-turbo" in result
        assert result["gpt-4"] == 2.70  # 1.20 + 1.50

    @pytest.mark.asyncio
    async def test_get_cost_trend(
        self,
        mock_cost_repo,
        mock_snapshot_repo,
    ):
        """Test getting cost trend data."""
        from app.observability.analytics.dashboards.cost import CostDashboard

        mock_cost_repo.get_breakdowns.return_value = [
            MagicMock(
                period_start=datetime(2024, 1, 15, 0, 0, 0),
                total_cost_usd=1.90,
            ),
            MagicMock(
                period_start=datetime(2024, 1, 16, 0, 0, 0),
                total_cost_usd=2.50,
            ),
        ]

        dashboard = CostDashboard(
            cost_repo=mock_cost_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await dashboard.get_cost_trend(
            org_id="org-123",
            period_type="daily",
            period_days=7,
        )

        assert isinstance(result, list)
        assert len(result) == 2
        assert "date" in result[0]
        assert "cost" in result[0]

    @pytest.mark.asyncio
    async def test_get_projected_cost(
        self,
        mock_cost_repo,
        mock_snapshot_repo,
    ):
        """Test getting projected monthly cost."""
        from app.observability.analytics.dashboards.cost import CostDashboard

        # Simulate 7 days of data
        mock_cost_repo.get_breakdowns.return_value = [
            MagicMock(total_cost_usd=2.00) for _ in range(7)
        ]

        dashboard = CostDashboard(
            cost_repo=mock_cost_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await dashboard.get_projected_cost(
            org_id="org-123",
            period_days=7,
        )

        assert "daily_average" in result
        assert "projected_monthly" in result
        # 7 days * $2 = $14 / 7 = $2 avg daily
        # $2 * 30 = $60 projected monthly
        assert result["daily_average"] == 2.00
        assert result["projected_monthly"] == 60.00

    @pytest.mark.asyncio
    async def test_uses_cached_snapshot(
        self,
        mock_cost_repo,
        mock_snapshot_repo,
    ):
        """Test that dashboard uses cached snapshot when available."""
        from app.observability.analytics.dashboards.cost import CostDashboard

        mock_snapshot_repo.get_valid_snapshot.return_value = MagicMock(
            snapshot_data={
                "total_cost": 4.40,
                "llm_cost": 3.50,
                "embedding_cost": 0.70,
                "storage_cost": 0.20,
            },
            valid_until=datetime.utcnow() + timedelta(minutes=10),
        )

        dashboard = CostDashboard(
            cost_repo=mock_cost_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await dashboard.get_cost_overview(
            org_id="org-123",
            period_days=7,
        )

        mock_cost_repo.get_breakdowns.assert_not_called()
        assert result["total_cost"] == 4.40


class TestCostDashboardAlerts:
    """Tests for cost alerting features."""

    @pytest.mark.asyncio
    async def test_check_budget_threshold(
        self,
        mock_cost_repo,
        mock_snapshot_repo,
    ):
        """Test checking if budget threshold is exceeded."""
        from app.observability.analytics.dashboards.cost import CostDashboard

        mock_cost_repo.get_breakdowns.return_value = [
            MagicMock(total_cost_usd=80.00),
        ]

        dashboard = CostDashboard(
            cost_repo=mock_cost_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await dashboard.check_budget_threshold(
            org_id="org-123",
            budget_usd=100.00,
            period_days=30,
        )

        assert "current_spend" in result
        assert "budget" in result
        assert "percent_used" in result
        assert "exceeded" in result
        assert result["current_spend"] == 80.00
        assert result["percent_used"] == 80.0
        assert result["exceeded"] is False

    @pytest.mark.asyncio
    async def test_budget_exceeded_alert(
        self,
        mock_cost_repo,
        mock_snapshot_repo,
    ):
        """Test that alert is triggered when budget is exceeded."""
        from app.observability.analytics.dashboards.cost import CostDashboard

        mock_cost_repo.get_breakdowns.return_value = [
            MagicMock(total_cost_usd=120.00),
        ]

        dashboard = CostDashboard(
            cost_repo=mock_cost_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await dashboard.check_budget_threshold(
            org_id="org-123",
            budget_usd=100.00,
            period_days=30,
        )

        assert result["exceeded"] is True
        assert result["percent_used"] == 120.0

    @pytest.mark.asyncio
    async def test_get_cost_anomalies(
        self,
        mock_cost_repo,
        mock_snapshot_repo,
    ):
        """Test detecting cost anomalies."""
        from app.observability.analytics.dashboards.cost import CostDashboard

        # Normal days + one spike
        breakdowns = [
            MagicMock(
                period_start=datetime(2024, 1, i, 0, 0, 0),
                total_cost_usd=2.00,
            )
            for i in range(1, 7)
        ]
        # Add a spike day
        breakdowns.append(
            MagicMock(
                period_start=datetime(2024, 1, 7, 0, 0, 0),
                total_cost_usd=20.00,  # 10x the normal
            )
        )

        mock_cost_repo.get_breakdowns.return_value = breakdowns

        dashboard = CostDashboard(
            cost_repo=mock_cost_repo,
            snapshot_repo=mock_snapshot_repo,
        )

        result = await dashboard.get_cost_anomalies(
            org_id="org-123",
            period_days=7,
            threshold_multiplier=3.0,  # 3x average is anomaly
        )

        assert isinstance(result, list)
        assert len(result) >= 1
        # The spike day should be flagged
        assert any(a["date"] == datetime(2024, 1, 7, 0, 0, 0) for a in result)
