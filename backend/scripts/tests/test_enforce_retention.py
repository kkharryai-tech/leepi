"""Tests for data retention enforcement script."""

import pytest
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch, call

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


class MockConnection:
    """Mock asyncpg connection for testing."""

    def __init__(self):
        self.fetch = AsyncMock(return_value=[])
        self.fetchval = AsyncMock(return_value=0)
        self.execute = AsyncMock(return_value="UPDATE 0")
        self.close = AsyncMock()


class TestEnforceRetention:
    """Data retention enforcement logic tests."""

    @pytest.fixture
    def mock_conn(self):
        return MockConnection()

    @pytest.mark.asyncio
    async def test_skips_unlimited_retention_tiers(self, mock_conn):
        """Orgs with retention_days=-1 should be skipped entirely."""
        from scripts.enforce_retention import enforce_retention

        # Org on PRO tier (retention_days=-1)
        mock_conn.fetch.return_value = [
            {"id": "org-1", "subscription_tier": "pro"},
        ]

        result = await enforce_retention(mock_conn, dry_run=False)

        assert result["total_soft_deleted"] == 0
        assert result["orgs_skipped"] == 1
        # Should NOT execute any UPDATE
        mock_conn.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_soft_deletes_expired_free_tier_docs(self, mock_conn):
        """Free tier docs older than 90 days should be soft-deleted."""
        from scripts.enforce_retention import enforce_retention

        mock_conn.fetch.return_value = [
            {"id": "org-1", "subscription_tier": "free"},
        ]
        # First fetchval = count of expired docs
        mock_conn.fetchval.return_value = 5
        mock_conn.execute.return_value = "UPDATE 5"

        result = await enforce_retention(mock_conn, dry_run=False)

        assert result["total_soft_deleted"] == 5
        assert result["orgs_processed"] == 1
        # Verify UPDATE was called with correct params
        mock_conn.execute.assert_called_once()
        sql = mock_conn.execute.call_args[0][0]
        assert "is_deleted = true" in sql.lower()
        assert "deleted_at" in sql.lower()

    @pytest.mark.asyncio
    async def test_dry_run_does_not_modify(self, mock_conn):
        """Dry run should count but not execute any UPDATE."""
        from scripts.enforce_retention import enforce_retention

        mock_conn.fetch.return_value = [
            {"id": "org-1", "subscription_tier": "free"},
        ]
        mock_conn.fetchval.return_value = 3

        result = await enforce_retention(mock_conn, dry_run=True)

        assert result["total_would_delete"] == 3
        # execute should NOT be called for UPDATEs
        mock_conn.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_expired_docs_skips_org(self, mock_conn):
        """Orgs with no expired docs should be skipped."""
        from scripts.enforce_retention import enforce_retention

        mock_conn.fetch.return_value = [
            {"id": "org-1", "subscription_tier": "free"},
        ]
        mock_conn.fetchval.return_value = 0

        result = await enforce_retention(mock_conn, dry_run=False)

        assert result["total_soft_deleted"] == 0
        assert result["orgs_processed"] == 0
        mock_conn.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_multiple_orgs_mixed_tiers(self, mock_conn):
        """Handle multiple orgs with different tiers correctly."""
        from scripts.enforce_retention import enforce_retention

        mock_conn.fetch.return_value = [
            {"id": "org-free", "subscription_tier": "free"},
            {"id": "org-pro", "subscription_tier": "pro"},
            {"id": "org-starter", "subscription_tier": "starter"},
        ]
        # fetchval called once per non-unlimited org (only free has retention)
        mock_conn.fetchval.return_value = 7
        mock_conn.execute.return_value = "UPDATE 7"

        result = await enforce_retention(mock_conn, dry_run=False)

        assert result["total_soft_deleted"] == 7
        assert result["orgs_skipped"] == 2  # pro + starter
        assert result["orgs_processed"] == 1  # free

    @pytest.mark.asyncio
    async def test_empty_org_list(self, mock_conn):
        """No orgs at all should produce empty result."""
        from scripts.enforce_retention import enforce_retention

        mock_conn.fetch.return_value = []

        result = await enforce_retention(mock_conn, dry_run=False)

        assert result["total_soft_deleted"] == 0
        assert result["orgs_processed"] == 0
        assert result["orgs_skipped"] == 0

    @pytest.mark.asyncio
    async def test_uses_correct_retention_days(self, mock_conn):
        """Should use 90 days for free tier (from TIER_QUOTAS)."""
        from scripts.enforce_retention import enforce_retention

        mock_conn.fetch.return_value = [
            {"id": "org-1", "subscription_tier": "free"},
        ]
        mock_conn.fetchval.return_value = 2
        mock_conn.execute.return_value = "UPDATE 2"

        await enforce_retention(mock_conn, dry_run=False)

        # Check the SQL uses the correct retention interval
        sql = mock_conn.execute.call_args[0][0]
        args = mock_conn.execute.call_args[0][1:]
        # org_id should be first param, retention_days should be second
        assert args[0] == "org-1"
        assert args[1] == 90  # Free tier retention_days

    @pytest.mark.asyncio
    async def test_only_targets_non_deleted_docs(self, mock_conn):
        """SQL should filter to is_deleted = false (don't re-delete)."""
        from scripts.enforce_retention import enforce_retention

        mock_conn.fetch.return_value = [
            {"id": "org-1", "subscription_tier": "free"},
        ]
        mock_conn.fetchval.return_value = 1
        mock_conn.execute.return_value = "UPDATE 1"

        await enforce_retention(mock_conn, dry_run=False)

        sql = mock_conn.execute.call_args[0][0]
        assert "is_deleted = false" in sql.lower()
