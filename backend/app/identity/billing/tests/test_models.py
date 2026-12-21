"""
Tests for billing models.

Tests model creation, validation, relationships, and business logic methods.
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4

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


class TestSubscriptionModel:
    """Tests for Subscription model."""

    def test_create_subscription(self, org_id: str, user_id: str):
        """Test creating a subscription with required fields."""
        subscription = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.STARTER.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=datetime.utcnow(),
            current_period_end=datetime.utcnow() + timedelta(days=30),
            created_by_id=user_id,
        )

        assert subscription.org_id == org_id
        assert subscription.tier == SubscriptionTier.STARTER.value
        assert subscription.status == SubscriptionStatus.ACTIVE.value
        assert subscription.billing_interval == "monthly"
        assert subscription.created_by_id == user_id

    def test_subscription_with_stripe_id(self, org_id: str, user_id: str):
        """Test subscription with Stripe subscription ID."""
        subscription = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            stripe_subscription_id="sub_test123",
            tier=SubscriptionTier.PRO.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="yearly",
            current_period_start=datetime.utcnow(),
            current_period_end=datetime.utcnow() + timedelta(days=365),
            created_by_id=user_id,
        )

        assert subscription.stripe_subscription_id == "sub_test123"
        assert subscription.tier == SubscriptionTier.PRO.value
        assert subscription.billing_interval == "yearly"

    def test_subscription_with_trial(self, org_id: str, user_id: str):
        """Test subscription with trial period."""
        now = datetime.utcnow()
        trial_end = now + timedelta(days=14)

        subscription = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.PRO.value,
            status=SubscriptionStatus.TRIALING.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=trial_end,
            trial_start=now,
            trial_end=trial_end,
            created_by_id=user_id,
        )

        assert subscription.status == SubscriptionStatus.TRIALING.value
        assert subscription.trial_start == now
        assert subscription.trial_end == trial_end

    def test_subscription_canceled(self, org_id: str, user_id: str):
        """Test canceled subscription."""
        now = datetime.utcnow()

        subscription = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.STARTER.value,
            status=SubscriptionStatus.CANCELED.value,
            billing_interval="monthly",
            current_period_start=now - timedelta(days=15),
            current_period_end=now + timedelta(days=15),
            cancel_at_period_end=True,
            canceled_at=now,
            created_by_id=user_id,
        )

        assert subscription.status == SubscriptionStatus.CANCELED.value
        assert subscription.cancel_at_period_end is True
        assert subscription.canceled_at == now

    def test_subscription_status_enum(self):
        """Test all subscription status values."""
        assert SubscriptionStatus.ACTIVE.value == "active"
        assert SubscriptionStatus.TRIALING.value == "trialing"
        assert SubscriptionStatus.PAST_DUE.value == "past_due"
        assert SubscriptionStatus.CANCELED.value == "canceled"
        assert SubscriptionStatus.UNPAID.value == "unpaid"
        assert SubscriptionStatus.INCOMPLETE.value == "incomplete"
        assert SubscriptionStatus.INCOMPLETE_EXPIRED.value == "incomplete_expired"
        assert SubscriptionStatus.PAUSED.value == "paused"


class TestPaymentModel:
    """Tests for Payment model."""

    def test_create_payment(self, org_id: str, subscription_id: str):
        """Test creating a payment."""
        payment = Payment(
            id=str(uuid4()),
            org_id=org_id,
            subscription_id=subscription_id,
            stripe_payment_intent_id="pi_test123",
            stripe_charge_id="ch_test123",
            amount_cents=2900,
            currency="usd",
            status=PaymentStatus.SUCCEEDED.value,
            description="Monthly subscription",
        )

        assert payment.org_id == org_id
        assert payment.subscription_id == subscription_id
        assert payment.amount_cents == 2900
        assert payment.currency == "usd"
        assert payment.status == PaymentStatus.SUCCEEDED.value

    def test_failed_payment(self, org_id: str, subscription_id: str):
        """Test creating a failed payment."""
        payment = Payment(
            id=str(uuid4()),
            org_id=org_id,
            subscription_id=subscription_id,
            stripe_payment_intent_id="pi_failed",
            amount_cents=2900,
            currency="usd",
            status=PaymentStatus.FAILED.value,
            failure_code="card_declined",
            failure_message="Your card was declined.",
        )

        assert payment.status == PaymentStatus.FAILED.value
        assert payment.failure_code == "card_declined"
        assert payment.failure_message == "Your card was declined."

    def test_pending_payment(self, org_id: str, subscription_id: str):
        """Test creating a pending payment."""
        payment = Payment(
            id=str(uuid4()),
            org_id=org_id,
            subscription_id=subscription_id,
            stripe_payment_intent_id="pi_pending",
            amount_cents=2900,
            currency="usd",
            status=PaymentStatus.PENDING.value,
        )

        assert payment.status == PaymentStatus.PENDING.value

    def test_refunded_payment(self, org_id: str, subscription_id: str):
        """Test creating a refunded payment."""
        payment = Payment(
            id=str(uuid4()),
            org_id=org_id,
            subscription_id=subscription_id,
            stripe_payment_intent_id="pi_refund",
            stripe_charge_id="ch_refund",
            amount_cents=2900,
            currency="usd",
            status=PaymentStatus.REFUNDED.value,
            refund_amount_cents=2900,
            refunded_at=datetime.utcnow(),
        )

        assert payment.status == PaymentStatus.REFUNDED.value
        assert payment.refund_amount_cents == 2900
        assert payment.refunded_at is not None

    def test_payment_status_enum(self):
        """Test all payment status values."""
        assert PaymentStatus.PENDING.value == "pending"
        assert PaymentStatus.PROCESSING.value == "processing"
        assert PaymentStatus.SUCCEEDED.value == "succeeded"
        assert PaymentStatus.FAILED.value == "failed"
        assert PaymentStatus.CANCELED.value == "canceled"
        assert PaymentStatus.REFUNDED.value == "refunded"
        assert PaymentStatus.PARTIALLY_REFUNDED.value == "partially_refunded"
        assert PaymentStatus.DISPUTED.value == "disputed"


class TestInvoiceModel:
    """Tests for Invoice model."""

    def test_create_invoice(self, org_id: str, subscription_id: str):
        """Test creating an invoice."""
        now = datetime.utcnow()
        invoice = Invoice(
            id=str(uuid4()),
            org_id=org_id,
            subscription_id=subscription_id,
            stripe_invoice_id="in_test123",
            number="INV-0001",
            status=InvoiceStatus.PAID.value,
            subtotal_cents=2900,
            tax_cents=0,
            total_cents=2900,
            currency="usd",
            period_start=now - timedelta(days=30),
            period_end=now,
            due_date=now - timedelta(days=25),
            paid_at=now - timedelta(days=25),
        )

        assert invoice.org_id == org_id
        assert invoice.number == "INV-0001"
        assert invoice.status == InvoiceStatus.PAID.value
        assert invoice.total_cents == 2900

    def test_draft_invoice(self, org_id: str, subscription_id: str):
        """Test creating a draft invoice."""
        now = datetime.utcnow()
        invoice = Invoice(
            id=str(uuid4()),
            org_id=org_id,
            subscription_id=subscription_id,
            stripe_invoice_id="in_draft",
            status=InvoiceStatus.DRAFT.value,
            subtotal_cents=2900,
            tax_cents=0,
            total_cents=2900,
            currency="usd",
            period_start=now,
            period_end=now + timedelta(days=30),
        )

        assert invoice.status == InvoiceStatus.DRAFT.value
        assert invoice.number is None
        assert invoice.paid_at is None

    def test_invoice_with_line_items(self, org_id: str, subscription_id: str):
        """Test invoice with line items."""
        now = datetime.utcnow()
        line_items = [
            {
                "description": "Pro Plan (Monthly)",
                "quantity": 1,
                "unit_amount_cents": 7900,
                "amount_cents": 7900,
            },
            {
                "description": "Additional Storage (10GB)",
                "quantity": 2,
                "unit_amount_cents": 500,
                "amount_cents": 1000,
            },
        ]

        invoice = Invoice(
            id=str(uuid4()),
            org_id=org_id,
            subscription_id=subscription_id,
            stripe_invoice_id="in_items",
            number="INV-0002",
            status=InvoiceStatus.OPEN.value,
            subtotal_cents=8900,
            tax_cents=0,
            total_cents=8900,
            currency="usd",
            period_start=now,
            period_end=now + timedelta(days=30),
            due_date=now + timedelta(days=5),
            line_items=line_items,
        )

        assert len(invoice.line_items) == 2
        assert invoice.line_items[0]["description"] == "Pro Plan (Monthly)"
        assert invoice.subtotal_cents == 8900

    def test_invoice_with_tax(self, org_id: str, subscription_id: str):
        """Test invoice with tax."""
        now = datetime.utcnow()
        invoice = Invoice(
            id=str(uuid4()),
            org_id=org_id,
            subscription_id=subscription_id,
            stripe_invoice_id="in_tax",
            number="INV-0003",
            status=InvoiceStatus.PAID.value,
            subtotal_cents=2900,
            tax_cents=580,  # 20% VAT
            total_cents=3480,
            currency="usd",
            period_start=now - timedelta(days=30),
            period_end=now,
            paid_at=now,
        )

        assert invoice.tax_cents == 580
        assert invoice.total_cents == 3480

    def test_invoice_status_enum(self):
        """Test all invoice status values."""
        assert InvoiceStatus.DRAFT.value == "draft"
        assert InvoiceStatus.OPEN.value == "open"
        assert InvoiceStatus.PAID.value == "paid"
        assert InvoiceStatus.VOID.value == "void"
        assert InvoiceStatus.UNCOLLECTIBLE.value == "uncollectible"


class TestUsageQuotaModel:
    """Tests for UsageQuota model."""

    def test_create_usage_quota(self, org_id: str):
        """Test creating a usage quota."""
        now = datetime.utcnow()
        quota = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.STARTER.value,
            monthly_token_limit=1_000_000,
            monthly_tokens_used=0,
            max_documents=500,
            current_documents=0,
            storage_limit_bytes=5 * 1024 * 1024 * 1024,
            storage_used_bytes=0,
            daily_query_limit=500,
            daily_queries_used=0,
            max_members=5,
            current_members=1,
            period_start=now,
            period_end=now + timedelta(days=30),
        )

        assert quota.org_id == org_id
        assert quota.tier == SubscriptionTier.STARTER.value
        assert quota.monthly_token_limit == 1_000_000
        assert quota.monthly_tokens_used == 0

    def test_free_tier_quota(self, org_id: str):
        """Test free tier quota limits."""
        now = datetime.utcnow()
        quota = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.FREE.value,
            monthly_token_limit=100_000,
            monthly_tokens_used=0,
            max_documents=50,
            current_documents=0,
            storage_limit_bytes=100 * 1024 * 1024,  # 100 MB
            storage_used_bytes=0,
            daily_query_limit=50,
            daily_queries_used=0,
            max_members=1,
            current_members=1,
            period_start=now,
            period_end=now + timedelta(days=30),
        )

        assert quota.monthly_token_limit == 100_000
        assert quota.max_documents == 50
        assert quota.storage_limit_bytes == 100 * 1024 * 1024
        assert quota.daily_query_limit == 50
        assert quota.max_members == 1

    def test_quota_with_usage(self, org_id: str):
        """Test quota with partial usage."""
        now = datetime.utcnow()
        quota = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.PRO.value,
            monthly_token_limit=10_000_000,
            monthly_tokens_used=5_000_000,
            max_documents=5000,
            current_documents=2500,
            storage_limit_bytes=50 * 1024 * 1024 * 1024,
            storage_used_bytes=25 * 1024 * 1024 * 1024,
            daily_query_limit=5000,
            daily_queries_used=2500,
            max_members=25,
            current_members=10,
            period_start=now,
            period_end=now + timedelta(days=30),
        )

        assert quota.monthly_tokens_used == 5_000_000
        assert quota.current_documents == 2500
        assert quota.daily_queries_used == 2500

    def test_quota_exceeded(self, org_id: str):
        """Test quota that has exceeded limits."""
        now = datetime.utcnow()
        quota = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.FREE.value,
            monthly_token_limit=100_000,
            monthly_tokens_used=105_000,  # Over limit
            max_documents=50,
            current_documents=50,  # At limit
            storage_limit_bytes=100 * 1024 * 1024,
            storage_used_bytes=100 * 1024 * 1024,  # At limit
            daily_query_limit=50,
            daily_queries_used=55,  # Over limit
            max_members=1,
            current_members=1,
            period_start=now,
            period_end=now + timedelta(days=30),
        )

        # Verify usage exceeds limits
        assert quota.monthly_tokens_used > quota.monthly_token_limit
        assert quota.daily_queries_used > quota.daily_query_limit
        assert quota.current_documents == quota.max_documents


class TestStripeCustomerModel:
    """Tests for StripeCustomer model."""

    def test_create_stripe_customer(self, org_id: str):
        """Test creating a Stripe customer."""
        customer = StripeCustomer(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id="cus_test123",
            email="billing@example.com",
            name="Test Organization",
        )

        assert customer.org_id == org_id
        assert customer.stripe_customer_id == "cus_test123"
        assert customer.email == "billing@example.com"
        assert customer.name == "Test Organization"

    def test_stripe_customer_with_metadata(self, org_id: str):
        """Test Stripe customer with metadata."""
        metadata = {
            "company_size": "50-100",
            "industry": "Technology",
        }

        customer = StripeCustomer(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id="cus_meta123",
            email="billing@example.com",
            metadata=metadata,
        )

        assert customer.metadata == metadata
        assert customer.metadata["company_size"] == "50-100"

    def test_stripe_customer_with_default_payment_method(self, org_id: str):
        """Test Stripe customer with default payment method."""
        customer = StripeCustomer(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id="cus_pm123",
            email="billing@example.com",
            default_payment_method_id="pm_default123",
        )

        assert customer.default_payment_method_id == "pm_default123"


class TestPaymentMethodModel:
    """Tests for PaymentMethod model."""

    def test_create_payment_method(self, org_id: str):
        """Test creating a payment method."""
        customer_id = str(uuid4())
        payment_method = PaymentMethod(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id=customer_id,
            stripe_payment_method_id="pm_test123",
            type="card",
            card_brand="visa",
            card_last4="4242",
            card_exp_month=12,
            card_exp_year=2025,
            is_default=True,
        )

        assert payment_method.org_id == org_id
        assert payment_method.type == "card"
        assert payment_method.card_brand == "visa"
        assert payment_method.card_last4 == "4242"
        assert payment_method.is_default is True

    def test_payment_method_mastercard(self, org_id: str):
        """Test payment method with Mastercard."""
        customer_id = str(uuid4())
        payment_method = PaymentMethod(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id=customer_id,
            stripe_payment_method_id="pm_mc123",
            type="card",
            card_brand="mastercard",
            card_last4="5555",
            card_exp_month=6,
            card_exp_year=2026,
            is_default=False,
        )

        assert payment_method.card_brand == "mastercard"
        assert payment_method.card_last4 == "5555"
        assert payment_method.is_default is False

    def test_payment_method_amex(self, org_id: str):
        """Test payment method with American Express."""
        customer_id = str(uuid4())
        payment_method = PaymentMethod(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id=customer_id,
            stripe_payment_method_id="pm_amex123",
            type="card",
            card_brand="amex",
            card_last4="1234",
            card_exp_month=3,
            card_exp_year=2027,
            is_default=False,
        )

        assert payment_method.card_brand == "amex"

    def test_non_default_payment_method(self, org_id: str):
        """Test non-default payment method."""
        customer_id = str(uuid4())
        payment_method = PaymentMethod(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id=customer_id,
            stripe_payment_method_id="pm_nondefault",
            type="card",
            card_brand="visa",
            card_last4="1234",
            card_exp_month=1,
            card_exp_year=2026,
            is_default=False,
        )

        assert payment_method.is_default is False


class TestModelDefaults:
    """Tests for model default values."""

    def test_subscription_default_timestamps(self, org_id: str, user_id: str):
        """Test that subscription has default timestamps."""
        subscription = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.FREE.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=datetime.utcnow(),
            current_period_end=datetime.utcnow() + timedelta(days=30),
            created_by_id=user_id,
        )

        # Default values should be set
        assert subscription.cancel_at_period_end is False
        assert subscription.canceled_at is None
        assert subscription.ended_at is None
        assert subscription.trial_start is None
        assert subscription.trial_end is None

    def test_payment_default_values(self, org_id: str, subscription_id: str):
        """Test that payment has default values."""
        payment = Payment(
            id=str(uuid4()),
            org_id=org_id,
            subscription_id=subscription_id,
            stripe_payment_intent_id="pi_test",
            amount_cents=2900,
            currency="usd",
            status=PaymentStatus.PENDING.value,
        )

        assert payment.stripe_charge_id is None
        assert payment.failure_code is None
        assert payment.failure_message is None
        assert payment.refund_amount_cents is None
        assert payment.refunded_at is None

    def test_invoice_default_values(self, org_id: str, subscription_id: str):
        """Test that invoice has default values."""
        now = datetime.utcnow()
        invoice = Invoice(
            id=str(uuid4()),
            org_id=org_id,
            subscription_id=subscription_id,
            stripe_invoice_id="in_test",
            status=InvoiceStatus.DRAFT.value,
            subtotal_cents=2900,
            tax_cents=0,
            total_cents=2900,
            currency="usd",
            period_start=now,
            period_end=now + timedelta(days=30),
        )

        assert invoice.number is None
        assert invoice.due_date is None
        assert invoice.paid_at is None
        assert invoice.hosted_invoice_url is None
        assert invoice.invoice_pdf is None
        assert invoice.line_items == [] or invoice.line_items is None
        assert invoice.metadata == {} or invoice.metadata is None

    def test_usage_quota_default_timestamps(self, org_id: str):
        """Test that usage quota has proper date tracking."""
        now = datetime.utcnow()
        quota = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.FREE.value,
            monthly_token_limit=100_000,
            monthly_tokens_used=0,
            max_documents=50,
            current_documents=0,
            storage_limit_bytes=100 * 1024 * 1024,
            storage_used_bytes=0,
            daily_query_limit=50,
            daily_queries_used=0,
            max_members=1,
            current_members=1,
            period_start=now,
            period_end=now + timedelta(days=30),
        )

        assert quota.period_start is not None
        assert quota.period_end is not None
        assert quota.period_end > quota.period_start


class TestModelRelationships:
    """Tests for model relationship validations."""

    def test_subscription_requires_org_id(self, user_id: str):
        """Test that subscription requires org_id."""
        # This should work fine since we're testing model instantiation
        # In the actual database, org_id would be a foreign key constraint
        with pytest.raises((TypeError, ValueError)):
            Subscription(
                id=str(uuid4()),
                # org_id missing
                tier=SubscriptionTier.FREE.value,
                status=SubscriptionStatus.ACTIVE.value,
                billing_interval="monthly",
                current_period_start=datetime.utcnow(),
                current_period_end=datetime.utcnow() + timedelta(days=30),
                created_by_id=user_id,
            )

    def test_payment_requires_subscription_id(self, org_id: str):
        """Test that payment requires subscription_id."""
        with pytest.raises((TypeError, ValueError)):
            Payment(
                id=str(uuid4()),
                org_id=org_id,
                # subscription_id missing
                stripe_payment_intent_id="pi_test",
                amount_cents=2900,
                currency="usd",
                status=PaymentStatus.PENDING.value,
            )

    def test_invoice_requires_subscription_id(self, org_id: str):
        """Test that invoice requires subscription_id."""
        now = datetime.utcnow()
        with pytest.raises((TypeError, ValueError)):
            Invoice(
                id=str(uuid4()),
                org_id=org_id,
                # subscription_id missing
                stripe_invoice_id="in_test",
                status=InvoiceStatus.DRAFT.value,
                subtotal_cents=2900,
                tax_cents=0,
                total_cents=2900,
                currency="usd",
                period_start=now,
                period_end=now + timedelta(days=30),
            )
