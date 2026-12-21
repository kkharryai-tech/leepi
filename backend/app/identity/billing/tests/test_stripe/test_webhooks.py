"""
Tests for Stripe webhook handler.

Tests webhook event processing and local state updates.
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
)
from app.identity.billing.stripe.webhooks import StripeWebhookHandler


@pytest.fixture
def mock_subscription_repo():
    """Create mocked subscription repository."""
    return AsyncMock()


@pytest.fixture
def mock_payment_repo():
    """Create mocked payment repository."""
    return AsyncMock()


@pytest.fixture
def mock_invoice_repo():
    """Create mocked invoice repository."""
    return AsyncMock()


@pytest.fixture
def webhook_handler(mock_subscription_repo, mock_payment_repo, mock_invoice_repo):
    """Create webhook handler with mocked dependencies."""
    return StripeWebhookHandler(
        subscription_repo=mock_subscription_repo,
        payment_repo=mock_payment_repo,
        invoice_repo=mock_invoice_repo,
    )


class TestSubscriptionWebhooks:
    """Tests for subscription webhook events."""

    @pytest.mark.asyncio
    async def test_handle_subscription_created(
        self,
        webhook_handler: StripeWebhookHandler,
        mock_subscription_repo,
        stripe_webhook_subscription_created,
    ):
        """Test handling subscription.created event."""
        mock_subscription_repo.get_by_stripe_subscription_id.return_value = None
        mock_subscription_repo.create.return_value = MagicMock()

        await webhook_handler.handle_event(stripe_webhook_subscription_created)

        # Should create subscription
        mock_subscription_repo.create.assert_called_once()

    @pytest.mark.asyncio
    async def test_handle_subscription_updated(
        self,
        webhook_handler: StripeWebhookHandler,
        mock_subscription_repo,
        stripe_webhook_subscription_updated,
    ):
        """Test handling subscription.updated event."""
        now = datetime.utcnow()
        existing_sub = Subscription(
            id=str(uuid4()),
            org_id=str(uuid4()),
            stripe_subscription_id="sub_test123",
            tier=SubscriptionTier.STARTER.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            cancel_at_period_end=False,
            created_by_id=str(uuid4()),
        )
        mock_subscription_repo.get_by_stripe_subscription_id.return_value = existing_sub
        mock_subscription_repo.update.return_value = existing_sub

        await webhook_handler.handle_event(stripe_webhook_subscription_updated)

        # Should update subscription
        mock_subscription_repo.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_handle_subscription_deleted(
        self,
        webhook_handler: StripeWebhookHandler,
        mock_subscription_repo,
        stripe_webhook_subscription_deleted,
    ):
        """Test handling subscription.deleted event."""
        now = datetime.utcnow()
        existing_sub = Subscription(
            id=str(uuid4()),
            org_id=str(uuid4()),
            stripe_subscription_id="sub_test123",
            tier=SubscriptionTier.STARTER.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            created_by_id=str(uuid4()),
        )
        mock_subscription_repo.get_by_stripe_subscription_id.return_value = existing_sub
        mock_subscription_repo.update.return_value = existing_sub

        await webhook_handler.handle_event(stripe_webhook_subscription_deleted)

        # Should update status to canceled
        mock_subscription_repo.update.assert_called_once()
        call_args = mock_subscription_repo.update.call_args[0][0]
        assert call_args.status == SubscriptionStatus.CANCELED.value

    @pytest.mark.asyncio
    async def test_handle_subscription_updated_cancel_at_period_end(
        self,
        webhook_handler: StripeWebhookHandler,
        mock_subscription_repo,
    ):
        """Test handling subscription update with cancel_at_period_end change."""
        now = datetime.utcnow()
        existing_sub = Subscription(
            id=str(uuid4()),
            org_id=str(uuid4()),
            stripe_subscription_id="sub_test123",
            tier=SubscriptionTier.STARTER.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            cancel_at_period_end=False,
            created_by_id=str(uuid4()),
        )
        mock_subscription_repo.get_by_stripe_subscription_id.return_value = existing_sub
        mock_subscription_repo.update.return_value = existing_sub

        event = {
            "type": "customer.subscription.updated",
            "data": {
                "object": {
                    "id": "sub_test123",
                    "status": "active",
                    "cancel_at_period_end": True,
                    "canceled_at": int(now.timestamp()),
                },
                "previous_attributes": {
                    "cancel_at_period_end": False,
                },
            },
        }

        await webhook_handler.handle_event(event)

        call_args = mock_subscription_repo.update.call_args[0][0]
        assert call_args.cancel_at_period_end is True


class TestPaymentWebhooks:
    """Tests for payment webhook events."""

    @pytest.mark.asyncio
    async def test_handle_payment_succeeded(
        self,
        webhook_handler: StripeWebhookHandler,
        mock_subscription_repo,
        mock_payment_repo,
        mock_invoice_repo,
        stripe_webhook_payment_succeeded,
    ):
        """Test handling invoice.payment_succeeded event."""
        now = datetime.utcnow()
        existing_sub = Subscription(
            id=str(uuid4()),
            org_id=str(uuid4()),
            stripe_subscription_id="sub_test123",
            tier=SubscriptionTier.STARTER.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            created_by_id=str(uuid4()),
        )
        mock_subscription_repo.get_by_stripe_subscription_id.return_value = existing_sub
        mock_payment_repo.create.return_value = MagicMock()
        mock_invoice_repo.get_by_stripe_invoice_id.return_value = None
        mock_invoice_repo.create.return_value = MagicMock()

        await webhook_handler.handle_event(stripe_webhook_payment_succeeded)

        # Should create payment record
        mock_payment_repo.create.assert_called()

    @pytest.mark.asyncio
    async def test_handle_payment_failed(
        self,
        webhook_handler: StripeWebhookHandler,
        mock_subscription_repo,
        mock_payment_repo,
        stripe_webhook_payment_failed,
    ):
        """Test handling invoice.payment_failed event."""
        now = datetime.utcnow()
        existing_sub = Subscription(
            id=str(uuid4()),
            org_id=str(uuid4()),
            stripe_subscription_id="sub_test123",
            tier=SubscriptionTier.STARTER.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            created_by_id=str(uuid4()),
        )
        mock_subscription_repo.get_by_stripe_subscription_id.return_value = existing_sub
        mock_subscription_repo.update.return_value = existing_sub
        mock_payment_repo.create.return_value = MagicMock()

        await webhook_handler.handle_event(stripe_webhook_payment_failed)

        # Should update subscription status to past_due
        mock_subscription_repo.update.assert_called()

    @pytest.mark.asyncio
    async def test_handle_charge_refunded(
        self,
        webhook_handler: StripeWebhookHandler,
        mock_payment_repo,
    ):
        """Test handling charge.refunded event."""
        now = datetime.utcnow()
        existing_payment = Payment(
            id=str(uuid4()),
            org_id=str(uuid4()),
            subscription_id=str(uuid4()),
            stripe_payment_intent_id="pi_test123",
            stripe_charge_id="ch_test123",
            amount_cents=2900,
            currency="usd",
            status=PaymentStatus.SUCCEEDED.value,
            created_at=now,
            updated_at=now,
        )
        mock_payment_repo.get_by_stripe_charge_id.return_value = existing_payment
        mock_payment_repo.update.return_value = existing_payment

        event = {
            "type": "charge.refunded",
            "data": {
                "object": {
                    "id": "ch_test123",
                    "payment_intent": "pi_test123",
                    "amount_refunded": 2900,
                    "refunded": True,
                },
            },
        }

        await webhook_handler.handle_event(event)

        # Should update payment status to refunded
        mock_payment_repo.update.assert_called()


class TestInvoiceWebhooks:
    """Tests for invoice webhook events."""

    @pytest.mark.asyncio
    async def test_handle_invoice_created(
        self,
        webhook_handler: StripeWebhookHandler,
        mock_subscription_repo,
        mock_invoice_repo,
    ):
        """Test handling invoice.created event."""
        now = datetime.utcnow()
        existing_sub = Subscription(
            id=str(uuid4()),
            org_id=str(uuid4()),
            stripe_subscription_id="sub_test123",
            tier=SubscriptionTier.STARTER.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            created_by_id=str(uuid4()),
        )
        mock_subscription_repo.get_by_stripe_subscription_id.return_value = existing_sub
        mock_invoice_repo.create.return_value = MagicMock()

        event = {
            "type": "invoice.created",
            "data": {
                "object": {
                    "id": "in_new123",
                    "subscription": "sub_test123",
                    "customer": "cus_test123",
                    "status": "draft",
                    "subtotal": 2900,
                    "tax": 0,
                    "total": 2900,
                    "currency": "usd",
                    "period_start": int(now.timestamp()),
                    "period_end": int((now + timedelta(days=30)).timestamp()),
                    "lines": {"data": []},
                },
            },
        }

        await webhook_handler.handle_event(event)

        # Should create invoice
        mock_invoice_repo.create.assert_called_once()

    @pytest.mark.asyncio
    async def test_handle_invoice_paid(
        self,
        webhook_handler: StripeWebhookHandler,
        mock_subscription_repo,
        mock_invoice_repo,
        mock_payment_repo,
    ):
        """Test handling invoice.paid event."""
        now = datetime.utcnow()
        existing_sub = Subscription(
            id=str(uuid4()),
            org_id=str(uuid4()),
            stripe_subscription_id="sub_test123",
            tier=SubscriptionTier.STARTER.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            created_by_id=str(uuid4()),
        )
        existing_invoice = Invoice(
            id=str(uuid4()),
            org_id=existing_sub.org_id,
            subscription_id=existing_sub.id,
            stripe_invoice_id="in_test123",
            status=InvoiceStatus.OPEN.value,
            subtotal_cents=2900,
            total_cents=2900,
            currency="usd",
            period_start=now,
            period_end=now + timedelta(days=30),
            created_at=now,
            updated_at=now,
        )
        mock_subscription_repo.get_by_stripe_subscription_id.return_value = existing_sub
        mock_invoice_repo.get_by_stripe_invoice_id.return_value = existing_invoice
        mock_invoice_repo.update.return_value = existing_invoice

        event = {
            "type": "invoice.paid",
            "data": {
                "object": {
                    "id": "in_test123",
                    "subscription": "sub_test123",
                    "status": "paid",
                    "status_transitions": {
                        "paid_at": int(now.timestamp()),
                    },
                },
            },
        }

        await webhook_handler.handle_event(event)

        # Should update invoice status
        mock_invoice_repo.update.assert_called()
        call_args = mock_invoice_repo.update.call_args[0][0]
        assert call_args.status == InvoiceStatus.PAID.value

    @pytest.mark.asyncio
    async def test_handle_invoice_voided(
        self,
        webhook_handler: StripeWebhookHandler,
        mock_invoice_repo,
    ):
        """Test handling invoice.voided event."""
        now = datetime.utcnow()
        existing_invoice = Invoice(
            id=str(uuid4()),
            org_id=str(uuid4()),
            subscription_id=str(uuid4()),
            stripe_invoice_id="in_void123",
            status=InvoiceStatus.OPEN.value,
            subtotal_cents=2900,
            total_cents=2900,
            currency="usd",
            period_start=now,
            period_end=now + timedelta(days=30),
            created_at=now,
            updated_at=now,
        )
        mock_invoice_repo.get_by_stripe_invoice_id.return_value = existing_invoice
        mock_invoice_repo.update.return_value = existing_invoice

        event = {
            "type": "invoice.voided",
            "data": {
                "object": {
                    "id": "in_void123",
                    "status": "void",
                },
            },
        }

        await webhook_handler.handle_event(event)

        call_args = mock_invoice_repo.update.call_args[0][0]
        assert call_args.status == InvoiceStatus.VOID.value


class TestCustomerWebhooks:
    """Tests for customer webhook events."""

    @pytest.mark.asyncio
    async def test_handle_customer_subscription_trial_will_end(
        self,
        webhook_handler: StripeWebhookHandler,
        mock_subscription_repo,
    ):
        """Test handling customer.subscription.trial_will_end event."""
        now = datetime.utcnow()
        trial_end = now + timedelta(days=3)
        existing_sub = Subscription(
            id=str(uuid4()),
            org_id=str(uuid4()),
            stripe_subscription_id="sub_trial123",
            tier=SubscriptionTier.PRO.value,
            status=SubscriptionStatus.TRIALING.value,
            billing_interval="monthly",
            current_period_start=now - timedelta(days=11),
            current_period_end=trial_end,
            trial_start=now - timedelta(days=11),
            trial_end=trial_end,
            created_by_id=str(uuid4()),
        )
        mock_subscription_repo.get_by_stripe_subscription_id.return_value = existing_sub

        event = {
            "type": "customer.subscription.trial_will_end",
            "data": {
                "object": {
                    "id": "sub_trial123",
                    "trial_end": int(trial_end.timestamp()),
                },
            },
        }

        await webhook_handler.handle_event(event)

        # This event is typically used for notifications, not state changes
        # Handler should process without error


class TestPaymentMethodWebhooks:
    """Tests for payment method webhook events."""

    @pytest.mark.asyncio
    async def test_handle_payment_method_attached(
        self,
        webhook_handler: StripeWebhookHandler,
    ):
        """Test handling payment_method.attached event."""
        event = {
            "type": "payment_method.attached",
            "data": {
                "object": {
                    "id": "pm_new123",
                    "customer": "cus_test123",
                    "type": "card",
                    "card": {
                        "brand": "visa",
                        "last4": "4242",
                        "exp_month": 12,
                        "exp_year": 2025,
                    },
                },
            },
        }

        # Should handle without error
        await webhook_handler.handle_event(event)

    @pytest.mark.asyncio
    async def test_handle_payment_method_detached(
        self,
        webhook_handler: StripeWebhookHandler,
    ):
        """Test handling payment_method.detached event."""
        event = {
            "type": "payment_method.detached",
            "data": {
                "object": {
                    "id": "pm_old123",
                    "customer": None,
                },
            },
        }

        # Should handle without error
        await webhook_handler.handle_event(event)


class TestUnknownWebhookEvents:
    """Tests for unknown webhook events."""

    @pytest.mark.asyncio
    async def test_handle_unknown_event_type(
        self,
        webhook_handler: StripeWebhookHandler,
    ):
        """Test handling unknown event type."""
        event = {
            "type": "unknown.event.type",
            "data": {
                "object": {},
            },
        }

        # Should handle gracefully without error
        await webhook_handler.handle_event(event)

    @pytest.mark.asyncio
    async def test_handle_malformed_event(
        self,
        webhook_handler: StripeWebhookHandler,
    ):
        """Test handling malformed event."""
        event = {
            "type": "customer.subscription.created",
            # Missing data
        }

        # Should handle gracefully, may raise or log error
        try:
            await webhook_handler.handle_event(event)
        except (KeyError, TypeError):
            pass  # Expected for malformed events


class TestWebhookIdempotency:
    """Tests for webhook idempotency."""

    @pytest.mark.asyncio
    async def test_duplicate_subscription_created_event(
        self,
        webhook_handler: StripeWebhookHandler,
        mock_subscription_repo,
    ):
        """Test handling duplicate subscription.created event."""
        now = datetime.utcnow()
        existing_sub = Subscription(
            id=str(uuid4()),
            org_id=str(uuid4()),
            stripe_subscription_id="sub_exists123",
            tier=SubscriptionTier.STARTER.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            created_by_id=str(uuid4()),
        )
        mock_subscription_repo.get_by_stripe_subscription_id.return_value = existing_sub

        event = {
            "type": "customer.subscription.created",
            "data": {
                "object": {
                    "id": "sub_exists123",
                    "customer": "cus_test123",
                    "status": "active",
                },
            },
        }

        await webhook_handler.handle_event(event)

        # Should NOT create new subscription (already exists)
        mock_subscription_repo.create.assert_not_called()
