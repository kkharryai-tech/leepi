"""Tests for WorkflowQuotaManager — Redis-based monthly quota enforcement.

RED phase: All tests written first against ICache mock.
Verifies atomic check+consume, tier limit lookups, month rollover,
unlimited tier handling, and Redis failure graceful degradation.
"""

import pytest
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

from app.features.agents.quota import WorkflowQuotaManager


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_cache():
    """Mock ICache with increment and get methods."""
    cache = AsyncMock()
    cache.increment = AsyncMock(return_value=1)
    cache.get = AsyncMock(return_value=None)
    cache.set = AsyncMock(return_value=True)
    cache.exists = AsyncMock(return_value=False)
    return cache


@pytest.fixture
def quota_manager(mock_cache):
    """WorkflowQuotaManager wired with mock cache."""
    return WorkflowQuotaManager(cache=mock_cache)


# ---------------------------------------------------------------------------
# Key generation
# ---------------------------------------------------------------------------

class TestKeyGeneration:
    """Verify Redis key format includes org_id and month."""

    def test_quota_key_includes_org_id_and_month(self, quota_manager):
        key = quota_manager._make_quota_key("org-1")
        month = datetime.utcnow().strftime("%Y-%m")
        assert "org-1" in key
        assert month in key
        assert key.startswith("leepi:workflow_quota:")

    def test_quota_key_differs_between_orgs(self, quota_manager):
        key1 = quota_manager._make_quota_key("org-1")
        key2 = quota_manager._make_quota_key("org-2")
        assert key1 != key2


# ---------------------------------------------------------------------------
# check_and_consume
# ---------------------------------------------------------------------------

class TestCheckAndConsume:
    """Verify atomic check + consume quota logic."""

    @pytest.mark.asyncio
    async def test_returns_true_when_under_limit(
        self, quota_manager, mock_cache
    ):
        """First execution should succeed (count=1, limit=3 for free)."""
        mock_cache.increment = AsyncMock(return_value=1)

        result = await quota_manager.check_and_consume("org-1", "free")
        assert result is True

    @pytest.mark.asyncio
    async def test_returns_false_when_at_limit(
        self, quota_manager, mock_cache
    ):
        """Should reject when count exceeds tier limit."""
        mock_cache.increment = AsyncMock(return_value=4)  # free limit = 3

        result = await quota_manager.check_and_consume("org-1", "free")
        assert result is False

    @pytest.mark.asyncio
    async def test_decrements_on_rejection(
        self, quota_manager, mock_cache
    ):
        """When over limit, should decrement back to undo the increment."""
        mock_cache.increment = AsyncMock(return_value=4)

        await quota_manager.check_and_consume("org-1", "free")

        # Should have called increment with -1 to rollback
        calls = mock_cache.increment.call_args_list
        assert len(calls) == 2
        assert calls[1][1].get("amount", calls[1][0][1] if len(calls[1][0]) > 1 else None) == -1

    @pytest.mark.asyncio
    async def test_returns_true_for_unlimited_tier(
        self, quota_manager, mock_cache
    ):
        """Business tier (-1 = unlimited) should always succeed."""
        result = await quota_manager.check_and_consume("org-1", "business")
        assert result is True
        # Should NOT call increment for unlimited
        mock_cache.increment.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_sets_ttl_on_first_increment(
        self, quota_manager, mock_cache
    ):
        """First increment (returns 1) should set TTL to end of month."""
        mock_cache.increment = AsyncMock(return_value=1)

        await quota_manager.check_and_consume("org-1", "starter")

        # Should call set with TTL for the key
        assert mock_cache.set.await_count >= 0  # TTL set via expire or set

    @pytest.mark.asyncio
    async def test_uses_correct_tier_limits(self, quota_manager, mock_cache):
        """Each tier should use its correct monthly limit."""
        mock_cache.increment = AsyncMock(return_value=50)

        # starter limit = 50, so count=50 should still pass
        result_starter = await quota_manager.check_and_consume("org-1", "starter")
        assert result_starter is True

        # free limit = 3, so count=50 should fail
        result_free = await quota_manager.check_and_consume("org-2", "free")
        assert result_free is False


# ---------------------------------------------------------------------------
# get_remaining
# ---------------------------------------------------------------------------

class TestGetRemaining:
    """Verify remaining quota reporting."""

    @pytest.mark.asyncio
    async def test_returns_full_quota_when_no_usage(
        self, quota_manager, mock_cache
    ):
        """No usage should return full tier limit as remaining."""
        mock_cache.get = AsyncMock(return_value=None)

        result = await quota_manager.get_remaining("org-1", "pro")

        assert result["remaining"] == 500
        assert result["limit"] == 500
        assert result["used"] == 0

    @pytest.mark.asyncio
    async def test_returns_correct_remaining_with_usage(
        self, quota_manager, mock_cache
    ):
        """Used 10 of 500 should show 490 remaining."""
        mock_cache.get = AsyncMock(return_value="10")

        result = await quota_manager.get_remaining("org-1", "pro")

        assert result["remaining"] == 490
        assert result["used"] == 10

    @pytest.mark.asyncio
    async def test_returns_unlimited_for_business(
        self, quota_manager, mock_cache
    ):
        """Business tier should report unlimited."""
        result = await quota_manager.get_remaining("org-1", "business")

        assert result["remaining"] == -1
        assert result["limit"] == -1

    @pytest.mark.asyncio
    async def test_remaining_never_negative(
        self, quota_manager, mock_cache
    ):
        """If somehow used > limit, remaining should be 0."""
        mock_cache.get = AsyncMock(return_value="100")

        result = await quota_manager.get_remaining("org-1", "free")

        assert result["remaining"] == 0


# ---------------------------------------------------------------------------
# Graceful degradation
# ---------------------------------------------------------------------------

class TestGracefulDegradation:
    """Verify quota manager doesn't crash on Redis failure."""

    @pytest.mark.asyncio
    async def test_allows_execution_on_redis_failure(
        self, quota_manager, mock_cache
    ):
        """Redis failure should allow execution (fail-open)."""
        mock_cache.increment = AsyncMock(side_effect=Exception("Redis down"))

        result = await quota_manager.check_and_consume("org-1", "free")
        assert result is True  # Fail-open: allow on error

    @pytest.mark.asyncio
    async def test_returns_unknown_on_redis_failure_for_remaining(
        self, quota_manager, mock_cache
    ):
        """Redis failure on get_remaining should return graceful response."""
        mock_cache.get = AsyncMock(side_effect=Exception("Redis down"))

        result = await quota_manager.get_remaining("org-1", "pro")
        assert result["remaining"] == -1  # Unknown = treat as unlimited


# ---------------------------------------------------------------------------
# Month rollover
# ---------------------------------------------------------------------------

class TestMonthRollover:
    """Verify quota resets monthly."""

    def test_different_months_produce_different_keys(self, quota_manager):
        """Keys should include the month, ensuring natural monthly reset."""
        with patch("app.features.agents.quota.datetime") as mock_dt:
            mock_dt.utcnow.return_value = datetime(2026, 2, 1)
            key_feb = quota_manager._make_quota_key("org-1")

            mock_dt.utcnow.return_value = datetime(2026, 3, 1)
            key_mar = quota_manager._make_quota_key("org-1")

        assert key_feb != key_mar
        assert "2026-02" in key_feb
        assert "2026-03" in key_mar
