"""Tests for retention enforcement logic.

TDD: These tests are written FIRST, before the implementation.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.fixture
def mock_conn():
    """Create a mock asyncpg connection."""
    conn = AsyncMock()
    conn.fetchval = AsyncMock()
    conn.fetch = AsyncMock()
    conn.execute = AsyncMock()
    conn.close = AsyncMock()
    return conn


@pytest.fixture
def mock_orgs_mixed_tiers():
    """Orgs with different tiers: free (90d), starter (unlimited), pro (unlimited)."""
    return [
        {"id": "org-free-1", "subscription_tier": "free"},
        {"id": "org-starter-1", "subscription_tier": "starter"},
        {"id": "org-pro-1", "subscription_tier": "pro"},
    ]


class TestEnforceRetention:
    """Tests for enforce_retention() function."""

    @pytest.mark.asyncio
    async def test_dry_run_no_updates(self, mock_conn, mock_orgs_mixed_tiers):
        """Dry run should count expired docs but NOT execute any UPDATE."""
        from app.platform.maintenance.retention import enforce_retention

        mock_conn.fetch.return_value = mock_orgs_mixed_tiers
        mock_conn.fetchval.return_value = 5  # 5 expired docs

        result = await enforce_retention(mock_conn, dry_run=True)

        # Should NOT call execute (UPDATE)
        update_calls = [
            c for c in mock_conn.execute.call_args_list
            if "UPDATE" in str(c)
        ]
        assert len(update_calls) == 0
        assert "total_would_delete" in result

    @pytest.mark.asyncio
    async def test_live_soft_deletes_expired(self, mock_conn):
        """Live mode should execute UPDATE to soft-delete expired docs."""
        from app.platform.maintenance.retention import enforce_retention

        mock_conn.fetch.return_value = [
            {"id": "org-free-1", "subscription_tier": "free"},
        ]
        # fetchval returns count of expired docs
        mock_conn.fetchval.return_value = 3
        mock_conn.execute.return_value = "UPDATE 3"

        result = await enforce_retention(mock_conn, dry_run=False)

        assert result["total_soft_deleted"] == 3
        assert result["orgs_processed"] >= 1

    @pytest.mark.asyncio
    async def test_skips_unlimited_tiers(self, mock_conn, mock_orgs_mixed_tiers):
        """Tiers with retention_days=-1 (unlimited) should be skipped."""
        from app.platform.maintenance.retention import enforce_retention

        mock_conn.fetch.return_value = mock_orgs_mixed_tiers
        mock_conn.fetchval.return_value = 0

        result = await enforce_retention(mock_conn, dry_run=True)

        # starter and pro have unlimited retention (-1), should be skipped
        assert result["orgs_skipped"] >= 2

    @pytest.mark.asyncio
    async def test_no_expired_docs_returns_zero(self, mock_conn):
        """When no docs are expired, total should be 0."""
        from app.platform.maintenance.retention import enforce_retention

        mock_conn.fetch.return_value = [
            {"id": "org-free-1", "subscription_tier": "free"},
        ]
        mock_conn.fetchval.return_value = 0

        result = await enforce_retention(mock_conn, dry_run=False)

        assert result["total_soft_deleted"] == 0

    @pytest.mark.asyncio
    async def test_multiple_orgs_independent(self, mock_conn):
        """Each org should be processed independently."""
        from app.platform.maintenance.retention import enforce_retention

        mock_conn.fetch.return_value = [
            {"id": "org-free-1", "subscription_tier": "free"},
            {"id": "org-free-2", "subscription_tier": "free"},
        ]
        # First org: 3 expired, second org: 2 expired
        mock_conn.fetchval.side_effect = [3, 2]
        mock_conn.execute.side_effect = ["UPDATE 3", "UPDATE 2"]

        result = await enforce_retention(mock_conn, dry_run=False)

        assert result["total_soft_deleted"] == 5
        assert result["orgs_processed"] == 2

    @pytest.mark.asyncio
    async def test_returns_correct_stats_keys(self, mock_conn):
        """Result dict should have expected keys."""
        from app.platform.maintenance.retention import enforce_retention

        mock_conn.fetch.return_value = []

        result = await enforce_retention(mock_conn, dry_run=False)

        assert "total_soft_deleted" in result
        assert "orgs_processed" in result
        assert "orgs_skipped" in result

    @pytest.mark.asyncio
    async def test_dry_run_returns_would_delete_key(self, mock_conn):
        """Dry run result should use 'total_would_delete' key."""
        from app.platform.maintenance.retention import enforce_retention

        mock_conn.fetch.return_value = []

        result = await enforce_retention(mock_conn, dry_run=True)

        assert "total_would_delete" in result

    @pytest.mark.asyncio
    async def test_handles_db_error(self, mock_conn):
        """asyncpg.PostgresError should propagate (not swallowed)."""
        import asyncpg

        from app.platform.maintenance.retention import enforce_retention

        mock_conn.fetch.side_effect = asyncpg.PostgresError("connection lost")

        with pytest.raises(asyncpg.PostgresError):
            await enforce_retention(mock_conn, dry_run=False)
