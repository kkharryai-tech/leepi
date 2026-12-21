"""Tests for ConnectorQuotaManager."""

import pytest
from unittest.mock import AsyncMock

from app.integrations.connectors.quota import (
    ConnectorQuotaManager,
    CONNECTOR_MONTHLY_LIMITS,
    CONNECTOR_ACCOUNT_LIMITS,
)


class TestCheckAndConsume:
    """Test check_and_consume() — monthly import quota."""

    @pytest.mark.asyncio
    async def test_free_tier_always_blocked(self, mock_cache):
        mgr = ConnectorQuotaManager(cache=mock_cache)
        result = await mgr.check_and_consume("org-1", "free")
        assert result is False
        # Should not even touch cache for free tier
        mock_cache.increment.assert_not_called()

    @pytest.mark.asyncio
    async def test_business_tier_always_allowed(self, mock_cache):
        mgr = ConnectorQuotaManager(cache=mock_cache)
        result = await mgr.check_and_consume("org-1", "business")
        assert result is True
        mock_cache.increment.assert_not_called()

    @pytest.mark.asyncio
    async def test_starter_under_limit_allowed(self, mock_cache):
        mock_cache.increment = AsyncMock(return_value=10)
        mgr = ConnectorQuotaManager(cache=mock_cache)
        result = await mgr.check_and_consume("org-1", "starter")
        assert result is True

    @pytest.mark.asyncio
    async def test_starter_at_limit_blocked(self, mock_cache):
        mock_cache.increment = AsyncMock(return_value=51)  # Over 50
        mgr = ConnectorQuotaManager(cache=mock_cache)
        result = await mgr.check_and_consume("org-1", "starter")
        assert result is False
        # Should rollback
        assert mock_cache.increment.call_count == 2

    @pytest.mark.asyncio
    async def test_pro_under_limit_allowed(self, mock_cache):
        mock_cache.increment = AsyncMock(return_value=499)
        mgr = ConnectorQuotaManager(cache=mock_cache)
        result = await mgr.check_and_consume("org-1", "pro")
        assert result is True

    @pytest.mark.asyncio
    async def test_pro_over_limit_blocked(self, mock_cache):
        mock_cache.increment = AsyncMock(return_value=501)
        mgr = ConnectorQuotaManager(cache=mock_cache)
        result = await mgr.check_and_consume("org-1", "pro")
        assert result is False

    @pytest.mark.asyncio
    async def test_first_use_sets_ttl(self, mock_cache):
        mock_cache.increment = AsyncMock(return_value=1)
        mgr = ConnectorQuotaManager(cache=mock_cache)
        await mgr.check_and_consume("org-1", "starter")

        # Should call set() with TTL for first use
        mock_cache.set.assert_called_once()
        call_kwargs = mock_cache.set.call_args
        assert call_kwargs.kwargs.get("ttl") == 31 * 24 * 60 * 60

    @pytest.mark.asyncio
    async def test_subsequent_use_does_not_set_ttl(self, mock_cache):
        mock_cache.increment = AsyncMock(return_value=5)
        mgr = ConnectorQuotaManager(cache=mock_cache)
        await mgr.check_and_consume("org-1", "starter")
        mock_cache.set.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_cache_fails_open(self):
        mgr = ConnectorQuotaManager(cache=None)
        result = await mgr.check_and_consume("org-1", "starter")
        assert result is True

    @pytest.mark.asyncio
    async def test_cache_error_fails_open(self, mock_cache):
        mock_cache.increment = AsyncMock(side_effect=Exception("Redis down"))
        mgr = ConnectorQuotaManager(cache=mock_cache)
        result = await mgr.check_and_consume("org-1", "starter")
        assert result is True

    @pytest.mark.asyncio
    async def test_unknown_tier_uses_free_limit(self, mock_cache):
        mgr = ConnectorQuotaManager(cache=mock_cache)
        result = await mgr.check_and_consume("org-1", "unknown_tier")
        assert result is False


class TestGetUsage:
    """Test get_usage() — current monthly usage."""

    @pytest.mark.asyncio
    async def test_get_usage_with_cache(self, mock_cache):
        mock_cache.get = AsyncMock(return_value="25")
        mgr = ConnectorQuotaManager(cache=mock_cache)
        usage = await mgr.get_usage("org-1", "starter")

        assert usage["used"] == 25
        assert usage["limit"] == 50
        assert usage["remaining"] == 25

    @pytest.mark.asyncio
    async def test_get_usage_no_cache(self):
        mgr = ConnectorQuotaManager(cache=None)
        usage = await mgr.get_usage("org-1", "starter")

        assert usage["used"] == 0
        assert usage["limit"] == 50
        assert usage["remaining"] == 50

    @pytest.mark.asyncio
    async def test_get_usage_unlimited(self, mock_cache):
        mock_cache.get = AsyncMock(return_value="100")
        mgr = ConnectorQuotaManager(cache=mock_cache)
        usage = await mgr.get_usage("org-1", "business")

        assert usage["used"] == 100
        assert usage["limit"] == -1
        assert usage["remaining"] == -1

    @pytest.mark.asyncio
    async def test_get_usage_cache_error(self, mock_cache):
        mock_cache.get = AsyncMock(side_effect=Exception("Redis down"))
        mgr = ConnectorQuotaManager(cache=mock_cache)
        usage = await mgr.get_usage("org-1", "starter")

        assert usage["used"] == 0


class TestCheckAccountLimit:
    """Test check_account_limit() — max connected accounts per org."""

    def test_free_always_blocked(self):
        assert ConnectorQuotaManager.check_account_limit(0, "free") is False

    def test_starter_under_limit(self):
        assert ConnectorQuotaManager.check_account_limit(0, "starter") is True

    def test_starter_at_limit(self):
        assert ConnectorQuotaManager.check_account_limit(1, "starter") is False

    def test_pro_under_limit(self):
        assert ConnectorQuotaManager.check_account_limit(2, "pro") is True

    def test_pro_at_limit(self):
        assert ConnectorQuotaManager.check_account_limit(3, "pro") is False

    def test_business_unlimited(self):
        assert ConnectorQuotaManager.check_account_limit(100, "business") is True

    def test_unknown_tier_uses_free(self):
        assert ConnectorQuotaManager.check_account_limit(0, "unknown") is False


class TestLimitsConsistency:
    """Test that limit constants are consistent."""

    def test_monthly_limits_have_all_tiers(self):
        for tier in ["free", "starter", "pro", "business"]:
            assert tier in CONNECTOR_MONTHLY_LIMITS

    def test_account_limits_have_all_tiers(self):
        for tier in ["free", "starter", "pro", "business"]:
            assert tier in CONNECTOR_ACCOUNT_LIMITS

    def test_limits_are_monotonically_increasing(self):
        tiers = ["free", "starter", "pro"]
        for i in range(len(tiers) - 1):
            assert CONNECTOR_MONTHLY_LIMITS[tiers[i]] < CONNECTOR_MONTHLY_LIMITS[tiers[i + 1]]
            assert CONNECTOR_ACCOUNT_LIMITS[tiers[i]] < CONNECTOR_ACCOUNT_LIMITS[tiers[i + 1]]
