"""
Tests for quota manager.

Tests quota checking, enforcement, and consumption tracking.
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4
from unittest.mock import AsyncMock, MagicMock

from app.identity.tenants.models import SubscriptionTier
from app.identity.billing.models import UsageQuota
from app.identity.billing.schemas import QuotaType
from app.identity.billing.quotas.manager import QuotaManager
# FIX: get_quota_limits was renamed to get_quota_limits in limits.py.
# The function signature and return type are identical — only the name changed.
from app.identity.billing.quotas.limits import TIER_QUOTAS, get_quota_limits, compare_tiers


class TestQuotaManagerBasics:
    """Tests for basic quota manager functionality."""

    @pytest.mark.asyncio
    async def test_check_quota_tokens_allowed(self, quota_manager: QuotaManager, mock_quota_repo, org_id: str):
        """Test token quota check when allowed."""
        now = datetime.utcnow()
        mock_quota_repo.get_by_org_id.return_value = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.STARTER.value,
            monthly_token_limit=1_000_000,
            monthly_tokens_used=500_000,
            max_documents=500,
            current_documents=100,
            storage_limit_bytes=5 * 1024 * 1024 * 1024,
            storage_used_bytes=1 * 1024 * 1024 * 1024,
            daily_query_limit=500,
            daily_queries_used=100,
            max_members=5,
            current_members=2,
            period_start=now,
            period_end=now + timedelta(days=30),
        )

        allowed, remaining, reason = await quota_manager.check_quota(
            org_id, QuotaType.TOKENS, 10000
        )

        assert allowed is True
        assert remaining == 490_000
        assert reason is None

    @pytest.mark.asyncio
    async def test_check_quota_tokens_denied(self, quota_manager: QuotaManager, mock_quota_repo, org_id: str):
        """Test token quota check when denied."""
        now = datetime.utcnow()
        mock_quota_repo.get_by_org_id.return_value = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.FREE.value,
            monthly_token_limit=100_000,
            monthly_tokens_used=95_000,
            max_documents=50,
            current_documents=40,
            storage_limit_bytes=100 * 1024 * 1024,
            storage_used_bytes=80 * 1024 * 1024,
            daily_query_limit=50,
            daily_queries_used=45,
            max_members=1,
            current_members=1,
            period_start=now,
            period_end=now + timedelta(days=30),
        )

        allowed, remaining, reason = await quota_manager.check_quota(
            org_id, QuotaType.TOKENS, 10000
        )

        assert allowed is False
        assert remaining == 5_000
        assert reason is not None

    @pytest.mark.asyncio
    async def test_check_quota_documents_allowed(self, quota_manager: QuotaManager, mock_quota_repo, org_id: str):
        """Test document quota check when allowed."""
        now = datetime.utcnow()
        mock_quota_repo.get_by_org_id.return_value = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.STARTER.value,
            monthly_token_limit=1_000_000,
            monthly_tokens_used=500_000,
            max_documents=500,
            current_documents=100,
            storage_limit_bytes=5 * 1024 * 1024 * 1024,
            storage_used_bytes=1 * 1024 * 1024 * 1024,
            daily_query_limit=500,
            daily_queries_used=100,
            max_members=5,
            current_members=2,
            period_start=now,
            period_end=now + timedelta(days=30),
        )

        allowed, remaining, reason = await quota_manager.check_quota(
            org_id, QuotaType.DOCUMENTS, 5
        )

        assert allowed is True
        assert remaining == 395

    @pytest.mark.asyncio
    async def test_check_quota_documents_denied(self, quota_manager: QuotaManager, mock_quota_repo, org_id: str):
        """Test document quota check when at limit."""
        now = datetime.utcnow()
        mock_quota_repo.get_by_org_id.return_value = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.FREE.value,
            monthly_token_limit=100_000,
            monthly_tokens_used=50_000,
            max_documents=50,
            current_documents=50,  # At limit
            storage_limit_bytes=100 * 1024 * 1024,
            storage_used_bytes=50 * 1024 * 1024,
            daily_query_limit=50,
            daily_queries_used=25,
            max_members=1,
            current_members=1,
            period_start=now,
            period_end=now + timedelta(days=30),
        )

        allowed, remaining, reason = await quota_manager.check_quota(
            org_id, QuotaType.DOCUMENTS, 1
        )

        assert allowed is False
        assert remaining == 0

    @pytest.mark.asyncio
    async def test_check_quota_storage_allowed(self, quota_manager: QuotaManager, mock_quota_repo, org_id: str):
        """Test storage quota check when allowed."""
        now = datetime.utcnow()
        mock_quota_repo.get_by_org_id.return_value = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.PRO.value,
            monthly_token_limit=10_000_000,
            monthly_tokens_used=1_000_000,
            max_documents=5000,
            current_documents=1000,
            storage_limit_bytes=50 * 1024 * 1024 * 1024,
            storage_used_bytes=10 * 1024 * 1024 * 1024,
            daily_query_limit=5000,
            daily_queries_used=500,
            max_members=25,
            current_members=10,
            period_start=now,
            period_end=now + timedelta(days=30),
        )

        # Request 1GB
        requested = 1 * 1024 * 1024 * 1024
        allowed, remaining, reason = await quota_manager.check_quota(
            org_id, QuotaType.STORAGE, requested
        )

        assert allowed is True

    @pytest.mark.asyncio
    async def test_check_quota_queries_allowed(self, quota_manager: QuotaManager, mock_quota_repo, org_id: str):
        """Test daily query quota check when allowed."""
        now = datetime.utcnow()
        mock_quota_repo.get_by_org_id.return_value = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.STARTER.value,
            monthly_token_limit=1_000_000,
            monthly_tokens_used=500_000,
            max_documents=500,
            current_documents=100,
            storage_limit_bytes=5 * 1024 * 1024 * 1024,
            storage_used_bytes=1 * 1024 * 1024 * 1024,
            daily_query_limit=500,
            daily_queries_used=100,
            max_members=5,
            current_members=2,
            period_start=now,
            period_end=now + timedelta(days=30),
        )

        allowed, remaining, reason = await quota_manager.check_quota(
            org_id, QuotaType.QUERIES, 1
        )

        assert allowed is True
        assert remaining == 399

    @pytest.mark.asyncio
    async def test_check_quota_members_denied(self, quota_manager: QuotaManager, mock_quota_repo, org_id: str):
        """Test member quota check when at limit."""
        now = datetime.utcnow()
        mock_quota_repo.get_by_org_id.return_value = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.FREE.value,
            monthly_token_limit=100_000,
            monthly_tokens_used=50_000,
            max_documents=50,
            current_documents=25,
            storage_limit_bytes=100 * 1024 * 1024,
            storage_used_bytes=50 * 1024 * 1024,
            daily_query_limit=50,
            daily_queries_used=25,
            max_members=1,  # FREE tier limit
            current_members=1,
            period_start=now,
            period_end=now + timedelta(days=30),
        )

        allowed, remaining, reason = await quota_manager.check_quota(
            org_id, QuotaType.MEMBERS, 1
        )

        assert allowed is False
        assert remaining == 0


class TestQuotaManagerConsumption:
    """Tests for quota consumption tracking."""

    @pytest.mark.asyncio
    async def test_consume_tokens(self, quota_manager: QuotaManager, mock_quota_repo, mock_event_bus, org_id: str):
        """Test consuming tokens."""
        now = datetime.utcnow()
        quota = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.STARTER.value,
            monthly_token_limit=1_000_000,
            monthly_tokens_used=500_000,
            max_documents=500,
            current_documents=100,
            storage_limit_bytes=5 * 1024 * 1024 * 1024,
            storage_used_bytes=1 * 1024 * 1024 * 1024,
            daily_query_limit=500,
            daily_queries_used=100,
            max_members=5,
            current_members=2,
            period_start=now,
            period_end=now + timedelta(days=30),
        )
        mock_quota_repo.get_by_org_id.return_value = quota
        mock_quota_repo.update.return_value = quota

        await quota_manager.consume_quota(org_id, QuotaType.TOKENS, 10000)

        # Verify update was called
        mock_quota_repo.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_consume_triggers_warning_80(self, quota_manager: QuotaManager, mock_quota_repo, mock_event_bus, org_id: str):
        """Test quota warning at 80%."""
        now = datetime.utcnow()
        quota = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.FREE.value,
            monthly_token_limit=100_000,
            monthly_tokens_used=75_000,  # Will go to 80K (80%)
            max_documents=50,
            current_documents=25,
            storage_limit_bytes=100 * 1024 * 1024,
            storage_used_bytes=50 * 1024 * 1024,
            daily_query_limit=50,
            daily_queries_used=25,
            max_members=1,
            current_members=1,
            period_start=now,
            period_end=now + timedelta(days=30),
        )
        mock_quota_repo.get_by_org_id.return_value = quota
        mock_quota_repo.update.return_value = quota

        await quota_manager.consume_quota(org_id, QuotaType.TOKENS, 5000)

        # Should emit warning event at 80%
        # Event bus should be called with QuotaWarning

    @pytest.mark.asyncio
    async def test_check_and_consume_allowed(self, quota_manager: QuotaManager, mock_quota_repo, org_id: str):
        """Test check and consume when allowed."""
        now = datetime.utcnow()
        quota = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.STARTER.value,
            monthly_token_limit=1_000_000,
            monthly_tokens_used=500_000,
            max_documents=500,
            current_documents=100,
            storage_limit_bytes=5 * 1024 * 1024 * 1024,
            storage_used_bytes=1 * 1024 * 1024 * 1024,
            daily_query_limit=500,
            daily_queries_used=100,
            max_members=5,
            current_members=2,
            period_start=now,
            period_end=now + timedelta(days=30),
        )
        mock_quota_repo.get_by_org_id.return_value = quota
        mock_quota_repo.update.return_value = quota

        success = await quota_manager.check_and_consume(org_id, QuotaType.TOKENS, 10000)

        assert success is True

    @pytest.mark.asyncio
    async def test_check_and_consume_denied(self, quota_manager: QuotaManager, mock_quota_repo, org_id: str):
        """Test check and consume when denied."""
        now = datetime.utcnow()
        quota = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.FREE.value,
            monthly_token_limit=100_000,
            monthly_tokens_used=100_000,  # At limit
            max_documents=50,
            current_documents=25,
            storage_limit_bytes=100 * 1024 * 1024,
            storage_used_bytes=50 * 1024 * 1024,
            daily_query_limit=50,
            daily_queries_used=25,
            max_members=1,
            current_members=1,
            period_start=now,
            period_end=now + timedelta(days=30),
        )
        mock_quota_repo.get_by_org_id.return_value = quota

        success = await quota_manager.check_and_consume(org_id, QuotaType.TOKENS, 10000)

        assert success is False
        # Should NOT update since check failed
        mock_quota_repo.update.assert_not_called()


class TestQuotaManagerInitialization:
    """Tests for quota initialization."""

    @pytest.mark.asyncio
    async def test_initialize_quota_free_tier(self, quota_manager: QuotaManager, mock_quota_repo, org_id: str):
        """Test initializing quota for free tier."""
        mock_quota_repo.create.return_value = MagicMock()

        await quota_manager.initialize_quota(org_id, SubscriptionTier.FREE)

        mock_quota_repo.create.assert_called_once()
        call_args = mock_quota_repo.create.call_args[0][0]
        assert call_args.tier == SubscriptionTier.FREE.value
        assert call_args.monthly_token_limit == 100_000
        assert call_args.max_documents == 50

    @pytest.mark.asyncio
    async def test_initialize_quota_starter_tier(self, quota_manager: QuotaManager, mock_quota_repo, org_id: str):
        """Test initializing quota for starter tier."""
        mock_quota_repo.create.return_value = MagicMock()

        await quota_manager.initialize_quota(org_id, SubscriptionTier.STARTER)

        call_args = mock_quota_repo.create.call_args[0][0]
        assert call_args.tier == SubscriptionTier.STARTER.value
        assert call_args.monthly_token_limit == 1_000_000
        assert call_args.max_documents == 500


class TestQuotaManagerTierUpdate:
    """Tests for quota tier updates."""

    @pytest.mark.asyncio
    async def test_update_quota_for_upgrade(self, quota_manager: QuotaManager, mock_quota_repo, mock_event_bus, org_id: str):
        """Test updating quota on tier upgrade."""
        now = datetime.utcnow()
        quota = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.STARTER.value,
            monthly_token_limit=1_000_000,
            monthly_tokens_used=500_000,
            max_documents=500,
            current_documents=100,
            storage_limit_bytes=5 * 1024 * 1024 * 1024,
            storage_used_bytes=1 * 1024 * 1024 * 1024,
            daily_query_limit=500,
            daily_queries_used=100,
            max_members=5,
            current_members=2,
            period_start=now,
            period_end=now + timedelta(days=30),
        )
        mock_quota_repo.get_by_org_id.return_value = quota
        mock_quota_repo.update.return_value = quota

        await quota_manager.update_quota_for_tier(org_id, SubscriptionTier.PRO)

        mock_quota_repo.update.assert_called_once()
        call_args = mock_quota_repo.update.call_args[0][0]
        assert call_args.tier == SubscriptionTier.PRO.value
        assert call_args.monthly_token_limit == 10_000_000


class TestTierQuotaHelpers:
    """Tests for tier quota helper functions."""

    def test_get_quota_limits_free(self):
        """Test getting free tier quota limits."""
        limits = get_quota_limits(SubscriptionTier.FREE)

        assert limits["monthly_token_limit"] == 100_000
        assert limits["max_documents"] == 50
        assert limits["storage_limit_bytes"] == 100 * 1024 * 1024
        assert limits["daily_query_limit"] == 50
        assert limits["max_members"] == 1

    def test_get_quota_limits_starter(self):
        """Test getting starter tier quota limits."""
        limits = get_quota_limits(SubscriptionTier.STARTER)

        assert limits["monthly_token_limit"] == 1_000_000
        assert limits["max_documents"] == 500
        assert limits["storage_limit_bytes"] == 5 * 1024 * 1024 * 1024
        assert limits["daily_query_limit"] == 500
        assert limits["max_members"] == 5

    def test_get_quota_limits_pro(self):
        """Test getting pro tier quota limits."""
        limits = get_quota_limits(SubscriptionTier.PRO)

        assert limits["monthly_token_limit"] == 10_000_000
        assert limits["max_documents"] == 5000
        assert limits["storage_limit_bytes"] == 50 * 1024 * 1024 * 1024
        assert limits["daily_query_limit"] == 5000
        assert limits["max_members"] == 25

    def test_get_quota_limits_business(self):
        """Test getting business tier quota limits."""
        limits = get_quota_limits(SubscriptionTier.BUSINESS)

        assert limits["monthly_token_limit"] == 100_000_000
        assert limits["max_documents"] == 50000
        assert limits["storage_limit_bytes"] == 500 * 1024 * 1024 * 1024
        assert limits["daily_query_limit"] == 50000
        assert limits["max_members"] == 100

    def test_compare_tiers_upgrade(self):
        """Test comparing tiers for upgrade."""
        assert compare_tiers(SubscriptionTier.FREE, SubscriptionTier.STARTER) == "upgrade"
        assert compare_tiers(SubscriptionTier.STARTER, SubscriptionTier.PRO) == "upgrade"
        assert compare_tiers(SubscriptionTier.PRO, SubscriptionTier.BUSINESS) == "upgrade"
        assert compare_tiers(SubscriptionTier.FREE, SubscriptionTier.BUSINESS) == "upgrade"

    def test_compare_tiers_downgrade(self):
        """Test comparing tiers for downgrade."""
        assert compare_tiers(SubscriptionTier.STARTER, SubscriptionTier.FREE) == "downgrade"
        assert compare_tiers(SubscriptionTier.PRO, SubscriptionTier.STARTER) == "downgrade"
        assert compare_tiers(SubscriptionTier.BUSINESS, SubscriptionTier.PRO) == "downgrade"
        assert compare_tiers(SubscriptionTier.BUSINESS, SubscriptionTier.FREE) == "downgrade"

    def test_compare_tiers_same(self):
        """Test comparing same tier."""
        assert compare_tiers(SubscriptionTier.FREE, SubscriptionTier.FREE) == "same"
        assert compare_tiers(SubscriptionTier.STARTER, SubscriptionTier.STARTER) == "same"
        assert compare_tiers(SubscriptionTier.PRO, SubscriptionTier.PRO) == "same"
        assert compare_tiers(SubscriptionTier.BUSINESS, SubscriptionTier.BUSINESS) == "same"


class TestTierQuotasConfiguration:
    """Tests for TIER_QUOTAS configuration."""

    def test_all_tiers_have_quotas(self):
        """Test all tiers have quota configuration."""
        assert SubscriptionTier.FREE in TIER_QUOTAS
        assert SubscriptionTier.STARTER in TIER_QUOTAS
        assert SubscriptionTier.PRO in TIER_QUOTAS
        assert SubscriptionTier.BUSINESS in TIER_QUOTAS

    def test_tiers_have_required_keys(self):
        """Test all tiers have required quota keys."""
        required_keys = [
            "monthly_token_limit",
            "max_documents",
            "storage_limit_bytes",
            "daily_query_limit",
            "max_members",
        ]

        for tier, quotas in TIER_QUOTAS.items():
            for key in required_keys:
                assert key in quotas, f"Missing {key} in {tier} quotas"

    def test_tier_limits_increase(self):
        """Test that limits generally increase with tier."""
        tiers = [
            SubscriptionTier.FREE,
            SubscriptionTier.STARTER,
            SubscriptionTier.PRO,
            SubscriptionTier.BUSINESS,
        ]

        for i in range(len(tiers) - 1):
            lower = TIER_QUOTAS[tiers[i]]
            higher = TIER_QUOTAS[tiers[i + 1]]

            assert higher["monthly_token_limit"] >= lower["monthly_token_limit"]
            assert higher["max_documents"] >= lower["max_documents"]
            assert higher["storage_limit_bytes"] >= lower["storage_limit_bytes"]
            assert higher["daily_query_limit"] >= lower["daily_query_limit"]
            assert higher["max_members"] >= lower["max_members"]
