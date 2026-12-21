"""
Unit tests for TierContext tier resolution.

Tests the centralized tier management functions in billing/dependencies.py.
"""

import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from dataclasses import is_dataclass

from app.identity.tenants.models import SubscriptionTier
from app.identity.billing.dependencies import (
    TierContext,
    _build_tier_context,
    _get_cached_context,
    _set_cached_context,
    _tier_cache,
    _CACHE_TTL_SECONDS,
)


# =============================================================================
# TierContext Dataclass Tests
# =============================================================================


class TestTierContext:
    """Tests for TierContext dataclass."""

    def test_tier_context_is_dataclass(self):
        """TierContext should be a dataclass."""
        assert is_dataclass(TierContext)

    def test_tier_context_is_frozen(self):
        """TierContext should be immutable (frozen)."""
        ctx = TierContext(
            org_id="test-org",
            tier=SubscriptionTier.FREE,
            tier_value="free",
            quotas={"max_documents": 50},
            features={"api_access": False},
        )
        with pytest.raises(AttributeError):
            ctx.tier_value = "pro"  # Should raise because frozen

    def test_tier_context_has_all_fields(self):
        """TierContext should have all required fields."""
        ctx = TierContext(
            org_id="org-123",
            tier=SubscriptionTier.PRO,
            tier_value="pro",
            quotas={"max_documents": 5000},
            features={"api_access": True},
        )
        assert ctx.org_id == "org-123"
        assert ctx.tier == SubscriptionTier.PRO
        assert ctx.tier_value == "pro"
        assert ctx.quotas["max_documents"] == 5000
        assert ctx.features["api_access"] is True


# =============================================================================
# _build_tier_context Tests
# =============================================================================


class TestBuildTierContext:
    """Tests for _build_tier_context helper."""

    def test_build_free_tier(self):
        """Should build context for FREE tier."""
        ctx = _build_tier_context("org-1", "free")
        assert ctx.tier == SubscriptionTier.FREE
        assert ctx.tier_value == "free"
        assert "max_documents" in ctx.quotas
        assert "api_access" in ctx.features

    def test_build_starter_tier(self):
        """Should build context for STARTER tier."""
        ctx = _build_tier_context("org-2", "starter")
        assert ctx.tier == SubscriptionTier.STARTER
        assert ctx.tier_value == "starter"

    def test_build_pro_tier(self):
        """Should build context for PRO tier."""
        ctx = _build_tier_context("org-3", "pro")
        assert ctx.tier == SubscriptionTier.PRO
        assert ctx.tier_value == "pro"

    def test_build_business_tier(self):
        """Should build context for BUSINESS tier."""
        ctx = _build_tier_context("org-4", "business")
        assert ctx.tier == SubscriptionTier.BUSINESS
        assert ctx.tier_value == "business"

    def test_invalid_tier_falls_back_to_free(self):
        """Invalid tier value should fall back to FREE."""
        ctx = _build_tier_context("org-5", "invalid_tier")
        assert ctx.tier == SubscriptionTier.FREE
        assert ctx.tier_value == "free"

    def test_empty_tier_falls_back_to_free(self):
        """Empty tier value should fall back to FREE."""
        ctx = _build_tier_context("org-6", "")
        assert ctx.tier == SubscriptionTier.FREE
        assert ctx.tier_value == "free"


# =============================================================================
# Cache Tests
# =============================================================================


class TestTierCache:
    """Tests for tier caching functions."""

    def setup_method(self):
        """Clear cache before each test."""
        _tier_cache.clear()

    def test_cache_miss_returns_none(self):
        """Cache miss should return None."""
        result = _get_cached_context("nonexistent-org")
        assert result is None

    def test_cache_set_and_get(self):
        """Should cache and retrieve context."""
        ctx = _build_tier_context("org-cache-test", "pro")
        _set_cached_context("org-cache-test", ctx)
        
        cached = _get_cached_context("org-cache-test")
        assert cached is not None
        assert cached.org_id == "org-cache-test"
        assert cached.tier_value == "pro"

    def test_cache_expiry(self):
        """Expired cache entries should return None."""
        ctx = _build_tier_context("org-expired", "starter")
        _set_cached_context("org-expired", ctx)
        
        # Manually expire the cache entry
        import time
        _tier_cache["org-expired"] = (ctx, time.time() - _CACHE_TTL_SECONDS - 1)
        
        cached = _get_cached_context("org-expired")
        assert cached is None
        assert "org-expired" not in _tier_cache  # Should be cleaned up

    def test_cache_isolation(self):
        """Different orgs should have separate cache entries."""
        ctx1 = _build_tier_context("org-a", "free")
        ctx2 = _build_tier_context("org-b", "business")
        
        _set_cached_context("org-a", ctx1)
        _set_cached_context("org-b", ctx2)
        
        assert _get_cached_context("org-a").tier_value == "free"
        assert _get_cached_context("org-b").tier_value == "business"


# =============================================================================
# Integration Tests (with mocked DB)
# =============================================================================


class TestGetTierContextSync:
    """Tests for get_tier_context_sync with mocked DB."""

    def setup_method(self):
        """Clear cache before each test."""
        _tier_cache.clear()

    def test_fetches_tier_from_db(self):
        """Should fetch tier from database."""
        from app.identity.billing.dependencies import get_tier_context_sync
        
        mock_db = MagicMock()
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = "pro"
        mock_db.execute.return_value = mock_result
        
        ctx = get_tier_context_sync("org-db-test", mock_db)
        
        assert ctx.tier_value == "pro"
        assert ctx.tier == SubscriptionTier.PRO
        mock_db.execute.assert_called_once()

    def test_uses_cache_on_second_call(self):
        """Should use cache on second call, no DB hit."""
        from app.identity.billing.dependencies import get_tier_context_sync
        
        mock_db = MagicMock()
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = "starter"
        mock_db.execute.return_value = mock_result
        
        # First call - hits DB
        ctx1 = get_tier_context_sync("org-cache-test-sync", mock_db)
        assert mock_db.execute.call_count == 1
        
        # Second call - should use cache
        ctx2 = get_tier_context_sync("org-cache-test-sync", mock_db)
        assert mock_db.execute.call_count == 1  # No additional DB call
        assert ctx1.tier_value == ctx2.tier_value

    def test_falls_back_to_free_on_db_error(self):
        """Should return FREE tier on database error."""
        from app.identity.billing.dependencies import get_tier_context_sync
        
        mock_db = MagicMock()
        mock_db.execute.side_effect = Exception("DB connection failed")
        
        ctx = get_tier_context_sync("org-error-test", mock_db)
        
        assert ctx.tier == SubscriptionTier.FREE
        assert ctx.tier_value == "free"


class TestGetTierContextAsync:
    """Tests for get_tier_context_async with mocked DB."""

    def setup_method(self):
        """Clear cache before each test."""
        _tier_cache.clear()

    @pytest.mark.asyncio
    async def test_fetches_tier_from_db_async(self):
        """Should fetch tier from database (async)."""
        from app.identity.billing.dependencies import get_tier_context_async
        
        mock_db = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = "business"
        mock_db.execute.return_value = mock_result
        
        ctx = await get_tier_context_async("org-async-test", mock_db)
        
        assert ctx.tier_value == "business"
        assert ctx.tier == SubscriptionTier.BUSINESS

    @pytest.mark.asyncio
    async def test_uses_cache_on_second_async_call(self):
        """Should use cache on second async call."""
        from app.identity.billing.dependencies import get_tier_context_async
        
        mock_db = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = "pro"
        mock_db.execute.return_value = mock_result
        
        # First call
        await get_tier_context_async("org-async-cache", mock_db)
        assert mock_db.execute.call_count == 1
        
        # Second call - cache hit
        await get_tier_context_async("org-async-cache", mock_db)
        assert mock_db.execute.call_count == 1

    @pytest.mark.asyncio
    async def test_falls_back_to_free_on_async_error(self):
        """Should return FREE tier on async database error."""
        from app.identity.billing.dependencies import get_tier_context_async
        
        mock_db = AsyncMock()
        mock_db.execute.side_effect = Exception("Async DB failed")
        
        ctx = await get_tier_context_async("org-async-error", mock_db)
        
        assert ctx.tier == SubscriptionTier.FREE
        assert ctx.tier_value == "free"


# =============================================================================
# Quota/Feature Access Tests
# =============================================================================


class TestTierContextAccess:
    """Tests for accessing quotas and features via TierContext."""

    def test_free_tier_quotas(self):
        """FREE tier should have correct quotas."""
        ctx = _build_tier_context("org", "free")
        assert ctx.quotas["max_documents"] == 10
        assert ctx.quotas["max_files_per_upload"] == 3

    def test_pro_tier_quotas(self):
        """PRO tier should have higher quotas."""
        ctx = _build_tier_context("org", "pro")
        assert ctx.quotas["max_documents"] == -1
        assert ctx.quotas["max_files_per_upload"] == 10

    def test_free_tier_features(self):
        """FREE tier should have limited features."""
        ctx = _build_tier_context("org", "free")
        assert ctx.features["api_access"] is False
        assert ctx.features["sharing"] is False

    def test_pro_tier_features(self):
        """PRO tier should have more features."""
        ctx = _build_tier_context("org", "pro")
        assert ctx.features["api_access"] is True
        assert ctx.features["connectors"] is True
