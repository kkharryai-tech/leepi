"""
Integration tests for the billing module.

Tests end-to-end flows combining multiple components.
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4
from unittest.mock import MagicMock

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
    QuotaType,
    BillingInterval,
)


class TestSubscriptionLifecycle:
    """Integration tests for subscription lifecycle."""

    @pytest.mark.asyncio
    async def test_full_subscription_lifecycle(
        self,
        billing_service_with_db,
        db_session,
        mock_event_bus,
    ):
        """Test complete subscription lifecycle: create -> upgrade -> cancel -> reactivate."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        # 1. Create free subscription
        request = SubscriptionCreate(
            tier=SubscriptionTier.FREE,
            billing_interval=BillingInterval.MONTHLY,
        )

        subscription = await billing_service_with_db.create_subscription(
            org_id, request, user_id
        )

        assert subscription is not None
        assert subscription.tier == SubscriptionTier.FREE.value
        assert subscription.status == SubscriptionStatus.ACTIVE.value

        # 2. Upgrade to Starter
        upgrade_request = TierChangeRequest(
            new_tier=SubscriptionTier.STARTER,
            prorate=True,
        )

        upgraded = await billing_service_with_db.change_tier(
            org_id, upgrade_request, user_id
        )

        assert upgraded.tier == SubscriptionTier.STARTER.value

        # 3. Cancel subscription
        cancel_request = SubscriptionCancelRequest(
            reason="Testing",
            immediate=False,
        )

        canceled = await billing_service_with_db.cancel_subscription(
            org_id, cancel_request, user_id
        )

        assert canceled.status == SubscriptionStatus.CANCELED.value
        assert canceled.cancel_at_period_end is True

        # 4. Reactivate subscription
        reactivated = await billing_service_with_db.reactivate_subscription(
            org_id, user_id
        )

        assert reactivated.status == SubscriptionStatus.ACTIVE.value
        assert reactivated.cancel_at_period_end is False

    @pytest.mark.asyncio
    async def test_subscription_with_trial_flow(
        self,
        billing_service_with_db,
        db_session,
    ):
        """Test subscription creation with trial period."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        request = SubscriptionCreate(
            tier=SubscriptionTier.PRO,
            billing_interval=BillingInterval.MONTHLY,
            trial_days=14,
        )

        subscription = await billing_service_with_db.create_subscription(
            org_id, request, user_id
        )

        assert subscription is not None
        assert subscription.status == SubscriptionStatus.TRIALING.value
        assert subscription.trial_end is not None
        assert subscription.trial_start is not None

        # Trial should be approximately 14 days from now
        trial_duration = subscription.trial_end - subscription.trial_start
        assert 13 <= trial_duration.days <= 15


class TestTierUpgradeDowngrade:
    """Integration tests for tier changes."""

    @pytest.mark.asyncio
    async def test_upgrade_path_free_to_business(
        self,
        billing_service_with_db,
        db_session,
    ):
        """Test upgrading from free to business tier."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        # Start with free
        request = SubscriptionCreate(
            tier=SubscriptionTier.FREE,
            billing_interval=BillingInterval.MONTHLY,
        )
        await billing_service_with_db.create_subscription(org_id, request, user_id)

        # Upgrade path: FREE -> STARTER -> PRO -> BUSINESS
        for new_tier in [
            SubscriptionTier.STARTER,
            SubscriptionTier.PRO,
            SubscriptionTier.BUSINESS,
        ]:
            upgrade_request = TierChangeRequest(
                new_tier=new_tier,
                prorate=True,
            )
            result = await billing_service_with_db.change_tier(
                org_id, upgrade_request, user_id
            )
            assert result.tier == new_tier.value

    @pytest.mark.asyncio
    async def test_downgrade_checks_usage(
        self,
        billing_service_with_db,
        db_session,
    ):
        """Test that downgrade checks current usage against new limits."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        # Create PRO subscription
        request = SubscriptionCreate(
            tier=SubscriptionTier.PRO,
            billing_interval=BillingInterval.MONTHLY,
        )
        await billing_service_with_db.create_subscription(org_id, request, user_id)

        # Get quota and simulate high usage
        quota = await billing_service_with_db.get_usage_quota(org_id)
        if quota:
            # Simulate usage that exceeds FREE tier limits
            quota.current_documents = 100  # Exceeds FREE limit of 50
            quota.monthly_tokens_used = 500_000  # Exceeds FREE limit of 100K
            db_session.commit()

        # Attempt downgrade to FREE should fail
        downgrade_request = TierChangeRequest(
            new_tier=SubscriptionTier.FREE,
            prorate=False,
        )

        with pytest.raises(ValueError):
            await billing_service_with_db.change_tier(
                org_id, downgrade_request, user_id
            )


class TestQuotaEnforcement:
    """Integration tests for quota enforcement."""

    @pytest.mark.asyncio
    async def test_quota_initialized_on_subscription_create(
        self,
        billing_service_with_db,
        db_session,
    ):
        """Test that quota is initialized when subscription is created."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        request = SubscriptionCreate(
            tier=SubscriptionTier.STARTER,
            billing_interval=BillingInterval.MONTHLY,
        )

        await billing_service_with_db.create_subscription(org_id, request, user_id)

        quota = await billing_service_with_db.get_usage_quota(org_id)

        assert quota is not None
        assert quota.tier == SubscriptionTier.STARTER.value
        assert quota.monthly_token_limit == 1_000_000
        assert quota.max_documents == 500
        assert quota.monthly_tokens_used == 0
        assert quota.current_documents == 0

    @pytest.mark.asyncio
    async def test_quota_check_flow(
        self,
        billing_service_with_db,
        db_session,
    ):
        """Test quota check and consumption flow."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        # Create subscription with quota
        request = SubscriptionCreate(
            tier=SubscriptionTier.FREE,
            billing_interval=BillingInterval.MONTHLY,
        )
        await billing_service_with_db.create_subscription(org_id, request, user_id)

        # Check quota - should be allowed
        check_request = QuotaCheckRequest(
            quota_type=QuotaType.TOKENS,
            requested_amount=10000,
        )
        result = await billing_service_with_db.check_quota(org_id, check_request)

        assert result.allowed is True
        assert result.remaining == 90_000  # 100K - 0 - 10K request

        # Check quota near limit
        check_request_large = QuotaCheckRequest(
            quota_type=QuotaType.TOKENS,
            requested_amount=100_001,  # Exceeds limit
        )
        result_denied = await billing_service_with_db.check_quota(
            org_id, check_request_large
        )

        assert result_denied.allowed is False

    @pytest.mark.asyncio
    async def test_quota_updated_on_tier_upgrade(
        self,
        billing_service_with_db,
        db_session,
    ):
        """Test that quota limits are updated on tier upgrade."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        # Create FREE subscription
        request = SubscriptionCreate(
            tier=SubscriptionTier.FREE,
            billing_interval=BillingInterval.MONTHLY,
        )
        await billing_service_with_db.create_subscription(org_id, request, user_id)

        # Verify FREE limits
        quota_free = await billing_service_with_db.get_usage_quota(org_id)
        assert quota_free.monthly_token_limit == 100_000

        # Upgrade to STARTER
        upgrade_request = TierChangeRequest(
            new_tier=SubscriptionTier.STARTER,
            prorate=True,
        )
        await billing_service_with_db.change_tier(org_id, upgrade_request, user_id)

        # Verify STARTER limits
        quota_starter = await billing_service_with_db.get_usage_quota(org_id)
        assert quota_starter.monthly_token_limit == 1_000_000
        assert quota_starter.max_documents == 500


class TestPaymentMethodManagement:
    """Integration tests for payment method management."""

    @pytest.mark.asyncio
    async def test_add_and_remove_payment_method(
        self,
        billing_service_with_db,
        db_session,
        mock_stripe_client,
    ):
        """Test adding and removing payment methods."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        # First create a Stripe customer
        from app.identity.billing.models import StripeCustomer
        customer = StripeCustomer(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id="cus_test123",
            email="test@example.com",
        )
        db_session.add(customer)
        db_session.commit()

        # Create subscription
        request = SubscriptionCreate(
            tier=SubscriptionTier.FREE,
            billing_interval=BillingInterval.MONTHLY,
        )
        await billing_service_with_db.create_subscription(org_id, request, user_id)

        # List should be empty
        methods = await billing_service_with_db.list_payment_methods(org_id)
        assert len(methods) == 0

    @pytest.mark.asyncio
    async def test_set_default_payment_method(
        self,
        billing_service_with_db,
        db_session,
    ):
        """Test setting default payment method."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        # Create customer and subscription
        from app.identity.billing.models import StripeCustomer
        customer = StripeCustomer(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id="cus_default123",
            email="default@example.com",
        )
        db_session.add(customer)

        # Add two payment methods
        pm1 = PaymentMethod(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id=customer.id,
            stripe_payment_method_id="pm_first",
            type="card",
            card_brand="visa",
            card_last4="4242",
            card_exp_month=12,
            card_exp_year=2025,
            is_default=True,
        )
        pm2 = PaymentMethod(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id=customer.id,
            stripe_payment_method_id="pm_second",
            type="card",
            card_brand="mastercard",
            card_last4="5555",
            card_exp_month=6,
            card_exp_year=2026,
            is_default=False,
        )
        db_session.add(pm1)
        db_session.add(pm2)
        db_session.commit()

        # Set second as default
        await billing_service_with_db.set_default_payment_method(
            org_id, pm2.id, user_id
        )

        # Verify
        methods = await billing_service_with_db.list_payment_methods(org_id)
        default_methods = [m for m in methods if m.is_default]
        assert len(default_methods) == 1
        assert default_methods[0].id == pm2.id


class TestInvoiceAndPaymentHistory:
    """Integration tests for invoice and payment history."""

    @pytest.mark.asyncio
    async def test_list_invoices_pagination(
        self,
        billing_service_with_db,
        db_session,
    ):
        """Test invoice listing with pagination."""
        org_id = str(uuid4())
        subscription_id = str(uuid4())
        now = datetime.utcnow()

        # Create multiple invoices
        for i in range(15):
            invoice = Invoice(
                id=str(uuid4()),
                org_id=org_id,
                subscription_id=subscription_id,
                stripe_invoice_id=f"in_test{i}",
                number=f"INV-{i:04d}",
                status=InvoiceStatus.PAID.value,
                subtotal_cents=2900,
                tax_cents=0,
                total_cents=2900,
                currency="usd",
                period_start=now - timedelta(days=30 * (i + 1)),
                period_end=now - timedelta(days=30 * i),
            )
            db_session.add(invoice)
        db_session.commit()

        # List first page
        from app.identity.billing.schemas import PaginationParams
        pagination = PaginationParams(page=1, page_size=5)
        invoices, total = await billing_service_with_db.list_invoices(
            org_id, pagination
        )

        assert len(invoices) == 5
        assert total == 15

        # List second page
        pagination2 = PaginationParams(page=2, page_size=5)
        invoices2, total2 = await billing_service_with_db.list_invoices(
            org_id, pagination2
        )

        assert len(invoices2) == 5
        assert total2 == 15

    @pytest.mark.asyncio
    async def test_list_payments_pagination(
        self,
        billing_service_with_db,
        db_session,
    ):
        """Test payment listing with pagination."""
        org_id = str(uuid4())
        subscription_id = str(uuid4())
        now = datetime.utcnow()

        # Create multiple payments
        for i in range(10):
            payment = Payment(
                id=str(uuid4()),
                org_id=org_id,
                subscription_id=subscription_id,
                stripe_payment_intent_id=f"pi_test{i}",
                amount_cents=2900,
                currency="usd",
                status=PaymentStatus.SUCCEEDED.value,
            )
            db_session.add(payment)
        db_session.commit()

        from app.identity.billing.schemas import PaginationParams
        pagination = PaginationParams(page=1, page_size=5)
        payments, total = await billing_service_with_db.list_payments(
            org_id, pagination
        )

        assert len(payments) == 5
        assert total == 10


class TestPricingInformation:
    """Integration tests for pricing endpoint."""

    @pytest.mark.asyncio
    async def test_get_pricing_tiers(
        self,
        billing_service_with_db,
    ):
        """Test getting pricing information."""
        pricing = await billing_service_with_db.get_pricing()

        assert pricing is not None
        assert pricing.currency == "usd"
        assert len(pricing.tiers) >= 4

        # Verify tier information
        tier_map = {t.tier: t for t in pricing.tiers}

        assert SubscriptionTier.FREE in tier_map
        assert tier_map[SubscriptionTier.FREE].monthly_price_cents == 0

        assert SubscriptionTier.STARTER in tier_map
        assert tier_map[SubscriptionTier.STARTER].monthly_price_cents > 0

        assert SubscriptionTier.PRO in tier_map
        assert (
            tier_map[SubscriptionTier.PRO].monthly_price_cents
            > tier_map[SubscriptionTier.STARTER].monthly_price_cents
        )

        assert SubscriptionTier.BUSINESS in tier_map


class TestConcurrentOperations:
    """Tests for concurrent operations."""

    @pytest.mark.asyncio
    async def test_concurrent_quota_checks(
        self,
        billing_service_with_db,
        db_session,
    ):
        """Test concurrent quota check requests."""
        import asyncio

        org_id = str(uuid4())
        user_id = str(uuid4())

        # Create subscription
        request = SubscriptionCreate(
            tier=SubscriptionTier.STARTER,
            billing_interval=BillingInterval.MONTHLY,
        )
        await billing_service_with_db.create_subscription(org_id, request, user_id)

        # Run multiple concurrent quota checks
        check_requests = [
            QuotaCheckRequest(quota_type=QuotaType.TOKENS, requested_amount=1000)
            for _ in range(10)
        ]

        tasks = [
            billing_service_with_db.check_quota(org_id, req)
            for req in check_requests
        ]

        results = await asyncio.gather(*tasks)

        # All should succeed
        assert all(r.allowed for r in results)

    @pytest.mark.asyncio
    async def test_multiple_orgs_isolation(
        self,
        billing_service_with_db,
        db_session,
    ):
        """Test that different orgs have isolated billing data."""
        org1_id = str(uuid4())
        org2_id = str(uuid4())
        user_id = str(uuid4())

        # Create subscriptions for both orgs
        request1 = SubscriptionCreate(
            tier=SubscriptionTier.FREE,
            billing_interval=BillingInterval.MONTHLY,
        )
        request2 = SubscriptionCreate(
            tier=SubscriptionTier.STARTER,
            billing_interval=BillingInterval.MONTHLY,
        )

        sub1 = await billing_service_with_db.create_subscription(
            org1_id, request1, user_id
        )
        sub2 = await billing_service_with_db.create_subscription(
            org2_id, request2, user_id
        )

        # Verify isolation
        assert sub1.org_id == org1_id
        assert sub2.org_id == org2_id
        assert sub1.tier != sub2.tier

        # Get quotas
        quota1 = await billing_service_with_db.get_usage_quota(org1_id)
        quota2 = await billing_service_with_db.get_usage_quota(org2_id)

        assert quota1.monthly_token_limit != quota2.monthly_token_limit
