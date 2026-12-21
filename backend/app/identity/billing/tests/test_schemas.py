"""
Tests for billing schemas.

Tests Pydantic schema validation, serialization, and business rules.
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4
from pydantic import ValidationError

from app.identity.tenants.models import SubscriptionTier
from app.identity.billing.schemas import (
    SubscriptionCreate,
    SubscriptionUpdate,
    SubscriptionResponse,
    TierChangeRequest,
    SubscriptionCancelRequest,
    PaymentResponse,
    PaymentListResponse,
    InvoiceResponse,
    InvoiceListResponse,
    UsageQuotaResponse,
    QuotaCheckRequest,
    QuotaCheckResponse,
    CreateCheckoutSessionRequest,
    CreateCheckoutSessionResponse,
    CreatePortalSessionRequest,
    CreatePortalSessionResponse,
    PaymentMethodCreate,
    PaymentMethodResponse,
    PaymentMethodListResponse,
    PricingTier,
    PricingResponse,
    PaginationParams,
    BillingInterval,
    QuotaType,
    Granularity,
)


class TestSubscriptionSchemas:
    """Tests for subscription schemas."""

    def test_subscription_create_minimal(self):
        """Test creating subscription with minimal fields."""
        request = SubscriptionCreate(
            tier=SubscriptionTier.STARTER,
            billing_interval=BillingInterval.MONTHLY,
        )

        assert request.tier == SubscriptionTier.STARTER
        assert request.billing_interval == BillingInterval.MONTHLY
        assert request.payment_method_id is None
        assert request.trial_days is None

    def test_subscription_create_full(self):
        """Test creating subscription with all fields."""
        request = SubscriptionCreate(
            tier=SubscriptionTier.PRO,
            billing_interval=BillingInterval.YEARLY,
            payment_method_id="pm_test123",
            trial_days=14,
        )

        assert request.tier == SubscriptionTier.PRO
        assert request.billing_interval == BillingInterval.YEARLY
        assert request.payment_method_id == "pm_test123"
        assert request.trial_days == 14

    def test_subscription_create_invalid_tier(self):
        """Test subscription create with invalid tier."""
        with pytest.raises(ValidationError):
            SubscriptionCreate(
                tier="invalid_tier",
                billing_interval=BillingInterval.MONTHLY,
            )

    def test_subscription_create_invalid_interval(self):
        """Test subscription create with invalid interval."""
        with pytest.raises(ValidationError):
            SubscriptionCreate(
                tier=SubscriptionTier.STARTER,
                billing_interval="weekly",
            )

    def test_subscription_create_negative_trial(self):
        """Test subscription create with negative trial days."""
        with pytest.raises(ValidationError):
            SubscriptionCreate(
                tier=SubscriptionTier.STARTER,
                billing_interval=BillingInterval.MONTHLY,
                trial_days=-1,
            )

    def test_subscription_update(self):
        """Test subscription update schema."""
        update = SubscriptionUpdate(
            tier=SubscriptionTier.PRO,
            billing_interval=BillingInterval.YEARLY,
        )

        assert update.tier == SubscriptionTier.PRO
        assert update.billing_interval == BillingInterval.YEARLY

    def test_subscription_update_partial(self):
        """Test partial subscription update."""
        update = SubscriptionUpdate(
            tier=SubscriptionTier.BUSINESS,
        )

        assert update.tier == SubscriptionTier.BUSINESS
        assert update.billing_interval is None

    def test_subscription_response(self):
        """Test subscription response schema."""
        now = datetime.utcnow()
        response = SubscriptionResponse(
            id=str(uuid4()),
            org_id=str(uuid4()),
            stripe_subscription_id="sub_test123",
            tier=SubscriptionTier.STARTER.value,
            status="active",
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            cancel_at_period_end=False,
            created_at=now,
            updated_at=now,
        )

        assert response.tier == SubscriptionTier.STARTER.value
        assert response.status == "active"
        assert response.cancel_at_period_end is False


class TestTierChangeSchemas:
    """Tests for tier change schemas."""

    def test_tier_upgrade_request(self):
        """Test tier upgrade request."""
        request = TierChangeRequest(
            new_tier=SubscriptionTier.PRO,
            prorate=True,
        )

        assert request.new_tier == SubscriptionTier.PRO
        assert request.prorate is True

    def test_tier_downgrade_request(self):
        """Test tier downgrade request."""
        request = TierChangeRequest(
            new_tier=SubscriptionTier.STARTER,
            prorate=False,
        )

        assert request.new_tier == SubscriptionTier.STARTER
        assert request.prorate is False

    def test_tier_change_default_prorate(self):
        """Test tier change with default prorate value."""
        request = TierChangeRequest(
            new_tier=SubscriptionTier.BUSINESS,
        )

        assert request.new_tier == SubscriptionTier.BUSINESS
        assert request.prorate is True  # Default

    def test_tier_change_invalid_tier(self):
        """Test tier change with invalid tier."""
        with pytest.raises(ValidationError):
            TierChangeRequest(
                new_tier="enterprise",  # Invalid
            )


class TestCancellationSchemas:
    """Tests for cancellation schemas."""

    def test_cancel_request_minimal(self):
        """Test minimal cancellation request."""
        request = SubscriptionCancelRequest()

        assert request.reason is None
        assert request.feedback is None
        assert request.immediate is False

    def test_cancel_request_with_reason(self):
        """Test cancellation with reason."""
        request = SubscriptionCancelRequest(
            reason="Too expensive",
            feedback="Great product but budget constraints",
        )

        assert request.reason == "Too expensive"
        assert request.feedback == "Great product but budget constraints"

    def test_cancel_request_immediate(self):
        """Test immediate cancellation."""
        request = SubscriptionCancelRequest(
            immediate=True,
        )

        assert request.immediate is True


class TestPaymentSchemas:
    """Tests for payment schemas."""

    def test_payment_response(self):
        """Test payment response schema."""
        now = datetime.utcnow()
        response = PaymentResponse(
            id=str(uuid4()),
            org_id=str(uuid4()),
            subscription_id=str(uuid4()),
            stripe_payment_intent_id="pi_test123",
            stripe_charge_id="ch_test123",
            amount_cents=2900,
            currency="usd",
            status="succeeded",
            description="Monthly subscription",
            created_at=now,
        )

        assert response.amount_cents == 2900
        assert response.status == "succeeded"

    def test_payment_response_failed(self):
        """Test failed payment response."""
        now = datetime.utcnow()
        response = PaymentResponse(
            id=str(uuid4()),
            org_id=str(uuid4()),
            subscription_id=str(uuid4()),
            stripe_payment_intent_id="pi_failed",
            amount_cents=2900,
            currency="usd",
            status="failed",
            failure_code="card_declined",
            failure_message="Your card was declined",
            created_at=now,
        )

        assert response.status == "failed"
        assert response.failure_code == "card_declined"

    def test_payment_list_response(self):
        """Test payment list response."""
        now = datetime.utcnow()
        payments = [
            PaymentResponse(
                id=str(uuid4()),
                org_id=str(uuid4()),
                subscription_id=str(uuid4()),
                stripe_payment_intent_id=f"pi_{i}",
                amount_cents=2900,
                currency="usd",
                status="succeeded",
                created_at=now,
            )
            for i in range(5)
        ]

        response = PaymentListResponse(
            payments=payments,
            total=20,
            page=1,
            page_size=5,
        )

        assert len(response.payments) == 5
        assert response.total == 20
        assert response.page == 1


class TestInvoiceSchemas:
    """Tests for invoice schemas."""

    def test_invoice_response(self):
        """Test invoice response schema."""
        now = datetime.utcnow()
        response = InvoiceResponse(
            id=str(uuid4()),
            org_id=str(uuid4()),
            subscription_id=str(uuid4()),
            stripe_invoice_id="in_test123",
            number="INV-0001",
            status="paid",
            subtotal_cents=2900,
            tax_cents=0,
            total_cents=2900,
            currency="usd",
            period_start=now - timedelta(days=30),
            period_end=now,
            paid_at=now - timedelta(days=25),
            hosted_invoice_url="https://invoice.stripe.com/i/test",
            invoice_pdf="https://invoice.stripe.com/pdf/test",
            created_at=now - timedelta(days=30),
        )

        assert response.number == "INV-0001"
        assert response.status == "paid"
        assert response.total_cents == 2900

    def test_invoice_list_response(self):
        """Test invoice list response."""
        now = datetime.utcnow()
        invoices = [
            InvoiceResponse(
                id=str(uuid4()),
                org_id=str(uuid4()),
                subscription_id=str(uuid4()),
                stripe_invoice_id=f"in_{i}",
                number=f"INV-{i:04d}",
                status="paid",
                subtotal_cents=2900,
                total_cents=2900,
                currency="usd",
                period_start=now - timedelta(days=30),
                period_end=now,
                created_at=now,
            )
            for i in range(3)
        ]

        response = InvoiceListResponse(
            invoices=invoices,
            total=10,
            page=1,
            page_size=3,
        )

        assert len(response.invoices) == 3
        assert response.total == 10


class TestQuotaSchemas:
    """Tests for quota schemas."""

    def test_usage_quota_response(self):
        """Test usage quota response."""
        now = datetime.utcnow()
        response = UsageQuotaResponse(
            id=str(uuid4()),
            org_id=str(uuid4()),
            tier=SubscriptionTier.STARTER.value,
            monthly_token_limit=1_000_000,
            monthly_tokens_used=250_000,
            max_documents=500,
            current_documents=125,
            storage_limit_bytes=5 * 1024 * 1024 * 1024,
            storage_used_bytes=1 * 1024 * 1024 * 1024,
            daily_query_limit=500,
            daily_queries_used=100,
            max_members=5,
            current_members=2,
            period_start=now,
            period_end=now + timedelta(days=30),
        )

        assert response.monthly_token_limit == 1_000_000
        assert response.monthly_tokens_used == 250_000
        # 25% used
        assert response.monthly_tokens_used / response.monthly_token_limit == 0.25

    def test_quota_check_request(self):
        """Test quota check request."""
        request = QuotaCheckRequest(
            quota_type=QuotaType.TOKENS,
            requested_amount=10000,
        )

        assert request.quota_type == QuotaType.TOKENS
        assert request.requested_amount == 10000

    def test_quota_check_request_storage(self):
        """Test quota check for storage."""
        request = QuotaCheckRequest(
            quota_type=QuotaType.STORAGE,
            requested_amount=1024 * 1024,  # 1 MB
        )

        assert request.quota_type == QuotaType.STORAGE

    def test_quota_check_request_documents(self):
        """Test quota check for documents."""
        request = QuotaCheckRequest(
            quota_type=QuotaType.DOCUMENTS,
            requested_amount=1,
        )

        assert request.quota_type == QuotaType.DOCUMENTS

    def test_quota_check_request_queries(self):
        """Test quota check for queries."""
        request = QuotaCheckRequest(
            quota_type=QuotaType.QUERIES,
            requested_amount=1,
        )

        assert request.quota_type == QuotaType.QUERIES

    def test_quota_check_response_allowed(self):
        """Test quota check response when allowed."""
        response = QuotaCheckResponse(
            allowed=True,
            current_usage=50000,
            limit=100000,
            requested_amount=10000,
            remaining=40000,
        )

        assert response.allowed is True
        assert response.remaining == 40000

    def test_quota_check_response_denied(self):
        """Test quota check response when denied."""
        response = QuotaCheckResponse(
            allowed=False,
            current_usage=95000,
            limit=100000,
            requested_amount=10000,
            remaining=5000,
            reason="Requested amount exceeds remaining quota",
        )

        assert response.allowed is False
        assert response.reason is not None

    def test_quota_type_enum(self):
        """Test quota type enum values."""
        assert QuotaType.TOKENS.value == "tokens"
        assert QuotaType.DOCUMENTS.value == "documents"
        assert QuotaType.STORAGE.value == "storage"
        assert QuotaType.QUERIES.value == "queries"
        assert QuotaType.MEMBERS.value == "members"


class TestCheckoutSchemas:
    """Tests for checkout and portal schemas."""

    def test_checkout_session_request(self):
        """Test checkout session request."""
        request = CreateCheckoutSessionRequest(
            tier=SubscriptionTier.STARTER,
            billing_interval=BillingInterval.MONTHLY,
            success_url="https://app.example.com/success",
            cancel_url="https://app.example.com/cancel",
        )

        assert request.tier == SubscriptionTier.STARTER
        assert request.success_url == "https://app.example.com/success"

    def test_checkout_session_request_yearly(self):
        """Test checkout session with yearly billing."""
        request = CreateCheckoutSessionRequest(
            tier=SubscriptionTier.PRO,
            billing_interval=BillingInterval.YEARLY,
            success_url="https://app.example.com/success",
            cancel_url="https://app.example.com/cancel",
        )

        assert request.billing_interval == BillingInterval.YEARLY

    def test_checkout_session_response(self):
        """Test checkout session response."""
        response = CreateCheckoutSessionResponse(
            session_id="cs_test123",
            url="https://checkout.stripe.com/c/pay/cs_test123",
        )

        assert response.session_id == "cs_test123"
        assert "checkout.stripe.com" in response.url

    def test_portal_session_request(self):
        """Test portal session request."""
        request = CreatePortalSessionRequest(
            return_url="https://app.example.com/settings",
        )

        assert request.return_url == "https://app.example.com/settings"

    def test_portal_session_response(self):
        """Test portal session response."""
        response = CreatePortalSessionResponse(
            url="https://billing.stripe.com/p/session/test123",
        )

        assert "billing.stripe.com" in response.url


class TestPaymentMethodSchemas:
    """Tests for payment method schemas."""

    def test_payment_method_create(self):
        """Test payment method create request."""
        request = PaymentMethodCreate(
            stripe_payment_method_id="pm_test123",
            set_as_default=True,
        )

        assert request.stripe_payment_method_id == "pm_test123"
        assert request.set_as_default is True

    def test_payment_method_create_not_default(self):
        """Test payment method create without default."""
        request = PaymentMethodCreate(
            stripe_payment_method_id="pm_test456",
        )

        assert request.set_as_default is False  # Default

    def test_payment_method_response(self):
        """Test payment method response."""
        now = datetime.utcnow()
        response = PaymentMethodResponse(
            id=str(uuid4()),
            org_id=str(uuid4()),
            stripe_payment_method_id="pm_test123",
            type="card",
            card_brand="visa",
            card_last4="4242",
            card_exp_month=12,
            card_exp_year=2025,
            is_default=True,
            created_at=now,
        )

        assert response.card_brand == "visa"
        assert response.card_last4 == "4242"
        assert response.is_default is True

    def test_payment_method_list_response(self):
        """Test payment method list response."""
        now = datetime.utcnow()
        methods = [
            PaymentMethodResponse(
                id=str(uuid4()),
                org_id=str(uuid4()),
                stripe_payment_method_id=f"pm_{i}",
                type="card",
                card_brand="visa",
                card_last4=f"{i}{i}{i}{i}",
                card_exp_month=12,
                card_exp_year=2025,
                is_default=i == 0,
                created_at=now,
            )
            for i in range(3)
        ]

        response = PaymentMethodListResponse(
            payment_methods=methods,
            default_id=methods[0].id,
        )

        assert len(response.payment_methods) == 3
        assert response.default_id == methods[0].id


class TestPricingSchemas:
    """Tests for pricing schemas."""

    def test_pricing_tier(self):
        """Test pricing tier schema."""
        tier = PricingTier(
            tier=SubscriptionTier.STARTER,
            name="Starter",
            description="For small teams",
            monthly_price_cents=2900,
            yearly_price_cents=29000,
            features=[
                "Up to 500 documents",
                "1M tokens/month",
                "5 team members",
            ],
            limits={
                "documents": 500,
                "tokens_monthly": 1_000_000,
                "storage_gb": 5,
                "members": 5,
            },
            popular=True,
        )

        assert tier.tier == SubscriptionTier.STARTER
        assert tier.monthly_price_cents == 2900
        assert tier.popular is True
        assert len(tier.features) == 3

    def test_pricing_response(self):
        """Test pricing response with multiple tiers."""
        tiers = [
            PricingTier(
                tier=SubscriptionTier.FREE,
                name="Free",
                description="For individuals",
                monthly_price_cents=0,
                yearly_price_cents=0,
                features=["50 documents", "100K tokens/month"],
                limits={"documents": 50, "tokens_monthly": 100_000},
            ),
            PricingTier(
                tier=SubscriptionTier.STARTER,
                name="Starter",
                description="For small teams",
                monthly_price_cents=2900,
                yearly_price_cents=29000,
                features=["500 documents", "1M tokens/month"],
                limits={"documents": 500, "tokens_monthly": 1_000_000},
                popular=True,
            ),
        ]

        response = PricingResponse(
            tiers=tiers,
            currency="usd",
        )

        assert len(response.tiers) == 2
        assert response.currency == "usd"
        assert response.tiers[1].popular is True


class TestPaginationSchemas:
    """Tests for pagination schemas."""

    def test_pagination_defaults(self):
        """Test pagination with defaults."""
        params = PaginationParams()

        assert params.page == 1
        assert params.page_size == 20

    def test_pagination_custom(self):
        """Test pagination with custom values."""
        params = PaginationParams(page=3, page_size=50)

        assert params.page == 3
        assert params.page_size == 50

    def test_pagination_invalid_page(self):
        """Test pagination with invalid page."""
        with pytest.raises(ValidationError):
            PaginationParams(page=0)  # Must be >= 1

    def test_pagination_invalid_page_size(self):
        """Test pagination with invalid page size."""
        with pytest.raises(ValidationError):
            PaginationParams(page_size=0)  # Must be >= 1

    def test_pagination_max_page_size(self):
        """Test pagination with max page size."""
        with pytest.raises(ValidationError):
            PaginationParams(page_size=1001)  # Max is 100


class TestBillingIntervalEnum:
    """Tests for billing interval enum."""

    def test_billing_interval_values(self):
        """Test billing interval enum values."""
        assert BillingInterval.MONTHLY.value == "monthly"
        assert BillingInterval.YEARLY.value == "yearly"


class TestGranularityEnum:
    """Tests for granularity enum."""

    def test_granularity_values(self):
        """Test granularity enum values."""
        assert Granularity.HOURLY.value == "hourly"
        assert Granularity.DAILY.value == "daily"
        assert Granularity.WEEKLY.value == "weekly"
        assert Granularity.MONTHLY.value == "monthly"
