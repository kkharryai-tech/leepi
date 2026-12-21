"""
Tests for billing service layer.

Tests business logic, subscription management, and quota enforcement.
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4
from unittest.mock import AsyncMock, MagicMock

from app.identity.tenants.models import SubscriptionTier
from app.identity.billing.models import (
    Subscription,
    SubscriptionStatus,
    Payment,
    PaymentStatus,
    Invoice,
    InvoiceStatus,
    UsageQuota,
    StripeCustomer,
    PaymentMethod,
)
from app.identity.billing.schemas import (
    SubscriptionCreate,
    TierChangeRequest,
    SubscriptionCancelRequest,
    QuotaCheckRequest,
    CreateCheckoutSessionRequest,
    CreatePortalSessionRequest,
    PaymentMethodCreate,
    PaginationParams,
    BillingInterval,
    QuotaType,
)
from app.identity.billing.service import BillingService


class TestBillingServiceSubscriptions:
    """Tests for subscription management."""

    @pytest.mark.asyncio
    async def test_create_subscription_free_tier(
        self,
        billing_service: BillingService,
        mock_subscription_repo,
        mock_quota_repo,
        org_id: str,
        user_id: str,
    ):
        """Test creating a free tier subscription."""
        request = SubscriptionCreate(
            tier=SubscriptionTier.FREE,
            billing_interval=BillingInterval.MONTHLY,
        )

        mock_subscription_repo.get_by_org_id.return_value = None
        mock_subscription_repo.create.return_value = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.FREE.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=datetime.utcnow(),
            current_period_end=datetime.utcnow() + timedelta(days=30),
            created_by_id=user_id,
        )
        mock_quota_repo.create.return_value = MagicMock()

        result = await billing_service.create_subscription(org_id, request, user_id)

        assert result.tier == SubscriptionTier.FREE.value
        mock_subscription_repo.create.assert_called_once()

    @pytest.mark.asyncio
    async def test_create_subscription_paid_tier(
        self,
        billing_service: BillingService,
        mock_subscription_repo,
        mock_customer_repo,
        mock_quota_repo,
        mock_stripe_client,
        org_id: str,
        user_id: str,
    ):
        """Test creating a paid tier subscription."""
        request = SubscriptionCreate(
            tier=SubscriptionTier.STARTER,
            billing_interval=BillingInterval.MONTHLY,
            payment_method_id="pm_test123",
        )

        mock_subscription_repo.get_by_org_id.return_value = None
        mock_customer_repo.get_by_org_id.return_value = StripeCustomer(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id="cus_test123",
            email="test@example.com",
        )

        now = datetime.utcnow()
        mock_subscription_repo.create.return_value = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            stripe_subscription_id="sub_test123",
            tier=SubscriptionTier.STARTER.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            created_by_id=user_id,
        )
        mock_quota_repo.create.return_value = MagicMock()

        result = await billing_service.create_subscription(org_id, request, user_id)

        assert result.tier == SubscriptionTier.STARTER.value

    @pytest.mark.asyncio
    async def test_create_subscription_already_exists(
        self,
        billing_service: BillingService,
        mock_subscription_repo,
        org_id: str,
        user_id: str,
        sample_subscription: Subscription,
    ):
        """Test creating subscription when one already exists."""
        request = SubscriptionCreate(
            tier=SubscriptionTier.STARTER,
            billing_interval=BillingInterval.MONTHLY,
        )

        mock_subscription_repo.get_by_org_id.return_value = sample_subscription

        with pytest.raises(ValueError, match="already has a subscription"):
            await billing_service.create_subscription(org_id, request, user_id)

    @pytest.mark.asyncio
    async def test_get_subscription(
        self,
        billing_service: BillingService,
        mock_subscription_repo,
        org_id: str,
        sample_subscription: Subscription,
    ):
        """Test getting subscription."""
        mock_subscription_repo.get_by_org_id.return_value = sample_subscription

        result = await billing_service.get_subscription(org_id)

        assert result is not None
        assert result.org_id == org_id

    @pytest.mark.asyncio
    async def test_get_subscription_not_found(
        self,
        billing_service: BillingService,
        mock_subscription_repo,
        org_id: str,
    ):
        """Test getting non-existent subscription."""
        mock_subscription_repo.get_by_org_id.return_value = None

        result = await billing_service.get_subscription(org_id)

        assert result is None


class TestBillingServiceTierChanges:
    """Tests for tier upgrade/downgrade."""

    @pytest.mark.asyncio
    async def test_change_tier_upgrade(
        self,
        billing_service: BillingService,
        mock_subscription_repo,
        mock_quota_repo,
        mock_stripe_client,
        org_id: str,
        user_id: str,
        sample_subscription: Subscription,
    ):
        """Test upgrading subscription tier."""
        sample_subscription.tier = SubscriptionTier.STARTER.value
        request = TierChangeRequest(
            new_tier=SubscriptionTier.PRO,
            prorate=True,
        )

        mock_subscription_repo.get_by_org_id.return_value = sample_subscription
        mock_subscription_repo.update.return_value = Subscription(
            id=sample_subscription.id,
            org_id=org_id,
            tier=SubscriptionTier.PRO.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=datetime.utcnow(),
            current_period_end=datetime.utcnow() + timedelta(days=30),
            created_by_id=user_id,
        )
        mock_quota_repo.get_by_org_id.return_value = MagicMock()
        mock_quota_repo.update.return_value = MagicMock()

        result = await billing_service.change_tier(org_id, request, user_id)

        assert result.tier == SubscriptionTier.PRO.value

    @pytest.mark.asyncio
    async def test_change_tier_downgrade(
        self,
        billing_service: BillingService,
        mock_subscription_repo,
        mock_quota_repo,
        mock_stripe_client,
        org_id: str,
        user_id: str,
    ):
        """Test downgrading subscription tier."""
        now = datetime.utcnow()
        subscription = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.PRO.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            created_by_id=user_id,
        )
        request = TierChangeRequest(
            new_tier=SubscriptionTier.STARTER,
            prorate=False,
        )

        mock_subscription_repo.get_by_org_id.return_value = subscription
        mock_subscription_repo.update.return_value = Subscription(
            id=subscription.id,
            org_id=org_id,
            tier=SubscriptionTier.STARTER.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            created_by_id=user_id,
        )

        # Create quota that fits within new limits
        quota = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.PRO.value,
            monthly_token_limit=10_000_000,
            monthly_tokens_used=500_000,  # Below STARTER limit
            max_documents=5000,
            current_documents=100,  # Below STARTER limit
            storage_limit_bytes=50 * 1024 * 1024 * 1024,
            storage_used_bytes=1 * 1024 * 1024 * 1024,
            daily_query_limit=5000,
            daily_queries_used=100,
            max_members=25,
            current_members=2,  # Below STARTER limit
            period_start=now,
            period_end=now + timedelta(days=30),
        )
        mock_quota_repo.get_by_org_id.return_value = quota
        mock_quota_repo.update.return_value = MagicMock()

        result = await billing_service.change_tier(org_id, request, user_id)

        assert result.tier == SubscriptionTier.STARTER.value

    @pytest.mark.asyncio
    async def test_change_tier_downgrade_exceeds_limits(
        self,
        billing_service: BillingService,
        mock_subscription_repo,
        mock_quota_repo,
        org_id: str,
        user_id: str,
    ):
        """Test downgrade blocked when usage exceeds new tier limits."""
        now = datetime.utcnow()
        subscription = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.PRO.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            created_by_id=user_id,
        )
        request = TierChangeRequest(
            new_tier=SubscriptionTier.FREE,  # Very restrictive limits
            prorate=False,
        )

        mock_subscription_repo.get_by_org_id.return_value = subscription

        # Create quota that exceeds FREE tier limits
        quota = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.PRO.value,
            monthly_token_limit=10_000_000,
            monthly_tokens_used=5_000_000,  # Way above FREE limit of 100K
            max_documents=5000,
            current_documents=200,  # Above FREE limit of 50
            storage_limit_bytes=50 * 1024 * 1024 * 1024,
            storage_used_bytes=5 * 1024 * 1024 * 1024,  # Above FREE limit
            daily_query_limit=5000,
            daily_queries_used=100,
            max_members=25,
            current_members=5,  # Above FREE limit of 1
            period_start=now,
            period_end=now + timedelta(days=30),
        )
        mock_quota_repo.get_by_org_id.return_value = quota

        with pytest.raises(ValueError, match="exceeds"):
            await billing_service.change_tier(org_id, request, user_id)


class TestBillingServiceCancellation:
    """Tests for subscription cancellation."""

    @pytest.mark.asyncio
    async def test_cancel_subscription_end_of_period(
        self,
        billing_service: BillingService,
        mock_subscription_repo,
        mock_stripe_client,
        org_id: str,
        user_id: str,
        sample_subscription: Subscription,
    ):
        """Test canceling at end of billing period."""
        request = SubscriptionCancelRequest(
            reason="Too expensive",
            immediate=False,
        )

        mock_subscription_repo.get_by_org_id.return_value = sample_subscription
        mock_subscription_repo.update.return_value = Subscription(
            id=sample_subscription.id,
            org_id=org_id,
            tier=sample_subscription.tier,
            status=SubscriptionStatus.CANCELED.value,
            billing_interval="monthly",
            current_period_start=sample_subscription.current_period_start,
            current_period_end=sample_subscription.current_period_end,
            cancel_at_period_end=True,
            canceled_at=datetime.utcnow(),
            created_by_id=user_id,
        )

        result = await billing_service.cancel_subscription(org_id, request, user_id)

        assert result.status == SubscriptionStatus.CANCELED.value
        assert result.cancel_at_period_end is True

    @pytest.mark.asyncio
    async def test_cancel_subscription_immediate(
        self,
        billing_service: BillingService,
        mock_subscription_repo,
        mock_stripe_client,
        org_id: str,
        user_id: str,
        sample_subscription: Subscription,
    ):
        """Test immediate cancellation."""
        request = SubscriptionCancelRequest(
            immediate=True,
        )

        mock_subscription_repo.get_by_org_id.return_value = sample_subscription
        mock_subscription_repo.update.return_value = Subscription(
            id=sample_subscription.id,
            org_id=org_id,
            tier=sample_subscription.tier,
            status=SubscriptionStatus.CANCELED.value,
            billing_interval="monthly",
            current_period_start=sample_subscription.current_period_start,
            current_period_end=sample_subscription.current_period_end,
            canceled_at=datetime.utcnow(),
            ended_at=datetime.utcnow(),
            created_by_id=user_id,
        )

        result = await billing_service.cancel_subscription(org_id, request, user_id)

        assert result.status == SubscriptionStatus.CANCELED.value
        assert result.ended_at is not None

    @pytest.mark.asyncio
    async def test_cancel_already_canceled(
        self,
        billing_service: BillingService,
        mock_subscription_repo,
        org_id: str,
        user_id: str,
        sample_canceled_subscription: Subscription,
    ):
        """Test canceling already canceled subscription."""
        request = SubscriptionCancelRequest()

        mock_subscription_repo.get_by_org_id.return_value = sample_canceled_subscription

        with pytest.raises(ValueError, match="already canceled"):
            await billing_service.cancel_subscription(org_id, request, user_id)

    @pytest.mark.asyncio
    async def test_reactivate_subscription(
        self,
        billing_service: BillingService,
        mock_subscription_repo,
        mock_stripe_client,
        org_id: str,
        user_id: str,
        sample_canceled_subscription: Subscription,
    ):
        """Test reactivating a canceled subscription."""
        # Make sure it's cancel_at_period_end, not fully ended
        sample_canceled_subscription.cancel_at_period_end = True
        sample_canceled_subscription.ended_at = None

        mock_subscription_repo.get_by_org_id.return_value = sample_canceled_subscription
        mock_subscription_repo.update.return_value = Subscription(
            id=sample_canceled_subscription.id,
            org_id=org_id,
            tier=sample_canceled_subscription.tier,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=sample_canceled_subscription.current_period_start,
            current_period_end=sample_canceled_subscription.current_period_end,
            cancel_at_period_end=False,
            canceled_at=None,
            created_by_id=user_id,
        )

        result = await billing_service.reactivate_subscription(org_id, user_id)

        assert result.status == SubscriptionStatus.ACTIVE.value
        assert result.cancel_at_period_end is False


class TestBillingServiceQuotas:
    """Tests for quota management."""

    @pytest.mark.asyncio
    async def test_get_usage_quota(
        self,
        billing_service: BillingService,
        mock_quota_repo,
        org_id: str,
        sample_usage_quota: UsageQuota,
    ):
        """Test getting usage quota."""
        mock_quota_repo.get_by_org_id.return_value = sample_usage_quota

        result = await billing_service.get_usage_quota(org_id)

        assert result is not None
        assert result.monthly_token_limit == 1_000_000

    @pytest.mark.asyncio
    async def test_check_quota_allowed(
        self,
        billing_service: BillingService,
        mock_quota_repo,
        org_id: str,
        sample_usage_quota: UsageQuota,
    ):
        """Test quota check when within limits."""
        request = QuotaCheckRequest(
            quota_type=QuotaType.TOKENS,
            requested_amount=10000,
        )

        mock_quota_repo.get_by_org_id.return_value = sample_usage_quota

        result = await billing_service.check_quota(org_id, request)

        assert result.allowed is True

    @pytest.mark.asyncio
    async def test_check_quota_denied(
        self,
        billing_service: BillingService,
        mock_quota_repo,
        org_id: str,
        sample_exhausted_quota: UsageQuota,
    ):
        """Test quota check when exceeds limits."""
        request = QuotaCheckRequest(
            quota_type=QuotaType.TOKENS,
            requested_amount=10000,  # Would push over limit
        )

        mock_quota_repo.get_by_org_id.return_value = sample_exhausted_quota

        result = await billing_service.check_quota(org_id, request)

        assert result.allowed is False
        assert result.reason is not None

    @pytest.mark.asyncio
    async def test_check_quota_documents(
        self,
        billing_service: BillingService,
        mock_quota_repo,
        org_id: str,
        sample_exhausted_quota: UsageQuota,
    ):
        """Test document quota check."""
        request = QuotaCheckRequest(
            quota_type=QuotaType.DOCUMENTS,
            requested_amount=2,
        )

        # At limit (49 of 50)
        mock_quota_repo.get_by_org_id.return_value = sample_exhausted_quota

        result = await billing_service.check_quota(org_id, request)

        assert result.allowed is False


class TestBillingServicePaymentMethods:
    """Tests for payment method management."""

    @pytest.mark.asyncio
    async def test_list_payment_methods(
        self,
        billing_service: BillingService,
        mock_payment_method_repo,
        org_id: str,
        sample_payment_method: PaymentMethod,
    ):
        """Test listing payment methods."""
        mock_payment_method_repo.list_by_org.return_value = [sample_payment_method]

        result = await billing_service.list_payment_methods(org_id)

        assert len(result) == 1
        assert result[0].card_brand == "visa"

    @pytest.mark.asyncio
    async def test_add_payment_method(
        self,
        billing_service: BillingService,
        mock_payment_method_repo,
        mock_customer_repo,
        mock_stripe_client,
        org_id: str,
        user_id: str,
        sample_stripe_customer: StripeCustomer,
    ):
        """Test adding a payment method."""
        request = PaymentMethodCreate(
            stripe_payment_method_id="pm_new123",
            set_as_default=True,
        )

        mock_customer_repo.get_by_org_id.return_value = sample_stripe_customer
        mock_payment_method_repo.create.return_value = PaymentMethod(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id=sample_stripe_customer.id,
            stripe_payment_method_id="pm_new123",
            type="card",
            card_brand="mastercard",
            card_last4="5555",
            card_exp_month=6,
            card_exp_year=2026,
            is_default=True,
        )

        result = await billing_service.add_payment_method(org_id, request, user_id)

        assert result.stripe_payment_method_id == "pm_new123"

    @pytest.mark.asyncio
    async def test_remove_payment_method(
        self,
        billing_service: BillingService,
        mock_payment_method_repo,
        mock_stripe_client,
        org_id: str,
        user_id: str,
        sample_payment_method: PaymentMethod,
    ):
        """Test removing a payment method."""
        # Not default
        sample_payment_method.is_default = False
        mock_payment_method_repo.get_by_id.return_value = sample_payment_method

        await billing_service.remove_payment_method(org_id, sample_payment_method.id, user_id)

        mock_payment_method_repo.delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_remove_default_payment_method_blocked(
        self,
        billing_service: BillingService,
        mock_payment_method_repo,
        mock_subscription_repo,
        org_id: str,
        user_id: str,
        sample_payment_method: PaymentMethod,
        sample_subscription: Subscription,
    ):
        """Test removing default payment method with active subscription."""
        sample_payment_method.is_default = True
        mock_payment_method_repo.get_by_id.return_value = sample_payment_method
        mock_payment_method_repo.list_by_org.return_value = [sample_payment_method]
        mock_subscription_repo.get_by_org_id.return_value = sample_subscription

        with pytest.raises(ValueError, match="default payment method"):
            await billing_service.remove_payment_method(org_id, sample_payment_method.id, user_id)


class TestBillingServiceInvoices:
    """Tests for invoice management."""

    @pytest.mark.asyncio
    async def test_list_invoices(
        self,
        billing_service: BillingService,
        mock_invoice_repo,
        org_id: str,
        sample_invoice: Invoice,
    ):
        """Test listing invoices."""
        mock_invoice_repo.list_by_org.return_value = ([sample_invoice], 1)
        pagination = PaginationParams(page=1, page_size=20)

        result, total = await billing_service.list_invoices(org_id, pagination)

        assert len(result) == 1
        assert total == 1

    @pytest.mark.asyncio
    async def test_get_invoice(
        self,
        billing_service: BillingService,
        mock_invoice_repo,
        org_id: str,
        sample_invoice: Invoice,
    ):
        """Test getting a single invoice."""
        mock_invoice_repo.get_by_id.return_value = sample_invoice

        result = await billing_service.get_invoice(org_id, sample_invoice.id)

        assert result is not None
        assert result.number == "INV-0001"


class TestBillingServicePayments:
    """Tests for payment management."""

    @pytest.mark.asyncio
    async def test_list_payments(
        self,
        billing_service: BillingService,
        mock_payment_repo,
        org_id: str,
        sample_payment: Payment,
    ):
        """Test listing payments."""
        mock_payment_repo.list_by_org.return_value = ([sample_payment], 1)
        pagination = PaginationParams(page=1, page_size=20)

        result, total = await billing_service.list_payments(org_id, pagination)

        assert len(result) == 1
        assert total == 1


class TestBillingServiceCheckout:
    """Tests for checkout and portal sessions."""

    @pytest.mark.asyncio
    async def test_create_checkout_session(
        self,
        billing_service: BillingService,
        mock_customer_repo,
        mock_stripe_client,
        org_id: str,
        user_id: str,
        sample_stripe_customer: StripeCustomer,
    ):
        """Test creating checkout session."""
        request = CreateCheckoutSessionRequest(
            tier=SubscriptionTier.STARTER,
            billing_interval=BillingInterval.MONTHLY,
            success_url="https://app.example.com/success",
            cancel_url="https://app.example.com/cancel",
        )

        mock_customer_repo.get_by_org_id.return_value = sample_stripe_customer

        result = await billing_service.create_checkout_session(org_id, request, user_id)

        assert result.session_id is not None
        assert result.url is not None

    @pytest.mark.asyncio
    async def test_create_portal_session(
        self,
        billing_service: BillingService,
        mock_customer_repo,
        mock_stripe_client,
        org_id: str,
        sample_stripe_customer: StripeCustomer,
    ):
        """Test creating portal session."""
        request = CreatePortalSessionRequest(
            return_url="https://app.example.com/settings",
        )

        mock_customer_repo.get_by_org_id.return_value = sample_stripe_customer

        result = await billing_service.create_portal_session(org_id, request)

        assert result.url is not None


class TestBillingServicePricing:
    """Tests for pricing information."""

    @pytest.mark.asyncio
    async def test_get_pricing(self, billing_service: BillingService):
        """Test getting pricing information."""
        result = await billing_service.get_pricing()

        assert result is not None
        assert len(result.tiers) >= 4  # FREE, STARTER, PRO, BUSINESS
        assert result.currency == "usd"

        # Verify tier ordering and pricing
        tier_names = [t.tier for t in result.tiers]
        assert SubscriptionTier.FREE in tier_names
        assert SubscriptionTier.STARTER in tier_names
        assert SubscriptionTier.PRO in tier_names
        assert SubscriptionTier.BUSINESS in tier_names
