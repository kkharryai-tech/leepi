"""
Tests for billing domain events.

Tests event creation, serialization, and event type properties.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from app.identity.billing.events import (
    # Subscription events
    SubscriptionCreated,
    SubscriptionTierChanged,
    SubscriptionCanceled,
    SubscriptionReactivated,
    SubscriptionRenewed,
    SubscriptionTrialEnding,
    SubscriptionTrialEnded,
    SubscriptionPastDue,
    # Payment events
    PaymentSucceeded,
    PaymentFailed,
    PaymentRefunded,
    PaymentDisputed,
    # Invoice events
    InvoiceCreated,
    InvoicePaid,
    InvoicePaymentFailed,
    InvoiceUpcoming,
    # Quota events
    QuotaWarning,
    QuotaExceeded,
    QuotaReset,
    QuotaIncreased,
    QuotaDecreased,
    # Payment method events
    PaymentMethodAdded,
    PaymentMethodRemoved,
    PaymentMethodSetDefault,
    PaymentMethodExpiring,
    # Stripe customer events
    StripeCustomerCreated,
    StripeCustomerUpdated,
    # Budget events
    BudgetThresholdReached,
    CostAnomalyDetected,
)


class TestSubscriptionEvents:
    """Tests for subscription domain events."""

    def test_subscription_created_event(self):
        """Test SubscriptionCreated event."""
        event = SubscriptionCreated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            subscription_id="sub_test123",
            tier="starter",
            billing_interval="monthly",
            trial_days=14,
            trial_end="2025-02-01T00:00:00Z",
        )

        assert event.event_type == "subscription.created"
        assert event.subscription_id == "sub_test123"
        assert event.tier == "starter"
        assert event.trial_days == 14
        assert event.org_id is not None

    def test_subscription_created_no_trial(self):
        """Test SubscriptionCreated without trial."""
        event = SubscriptionCreated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            subscription_id="sub_notrial",
            tier="pro",
            billing_interval="yearly",
            trial_days=0,
        )

        assert event.trial_days == 0
        assert event.trial_end is None

    def test_subscription_tier_changed_upgrade(self):
        """Test SubscriptionTierChanged for upgrade."""
        event = SubscriptionTierChanged(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            subscription_id="sub_upgrade",
            old_tier="starter",
            new_tier="pro",
            change_type="upgrade",
            prorated=True,
        )

        assert event.event_type == "subscription.tier_changed"
        assert event.old_tier == "starter"
        assert event.new_tier == "pro"
        assert event.change_type == "upgrade"
        assert event.prorated is True

    def test_subscription_tier_changed_downgrade(self):
        """Test SubscriptionTierChanged for downgrade."""
        event = SubscriptionTierChanged(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            subscription_id="sub_downgrade",
            old_tier="pro",
            new_tier="starter",
            change_type="downgrade",
            effective_date="2025-02-01T00:00:00Z",
            prorated=False,
        )

        assert event.change_type == "downgrade"
        assert event.effective_date is not None
        assert event.prorated is False

    def test_subscription_canceled_event(self):
        """Test SubscriptionCanceled event."""
        event = SubscriptionCanceled(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            subscription_id="sub_cancel",
            tier="starter",
            reason="Too expensive",
            immediate=False,
            cancel_at="2025-02-01T00:00:00Z",
        )

        assert event.event_type == "subscription.canceled"
        assert event.reason == "Too expensive"
        assert event.immediate is False
        assert event.cancel_at is not None

    def test_subscription_canceled_immediate(self):
        """Test immediate cancellation."""
        event = SubscriptionCanceled(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            subscription_id="sub_cancel_now",
            tier="starter",
            immediate=True,
        )

        assert event.immediate is True
        assert event.cancel_at is None

    def test_subscription_reactivated_event(self):
        """Test SubscriptionReactivated event."""
        event = SubscriptionReactivated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            subscription_id="sub_reactivate",
            tier="starter",
            previous_status="canceled",
        )

        assert event.event_type == "subscription.reactivated"
        assert event.previous_status == "canceled"

    def test_subscription_renewed_event(self):
        """Test SubscriptionRenewed event."""
        event = SubscriptionRenewed(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            subscription_id="sub_renew",
            tier="pro",
            period_start="2025-01-01T00:00:00Z",
            period_end="2025-02-01T00:00:00Z",
            amount_cents=7900,
        )

        assert event.event_type == "subscription.renewed"
        assert event.amount_cents == 7900

    def test_subscription_trial_ending_event(self):
        """Test SubscriptionTrialEnding event."""
        event = SubscriptionTrialEnding(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            subscription_id="sub_trial",
            tier="pro",
            trial_end="2025-01-20T00:00:00Z",
            days_remaining=3,
        )

        assert event.event_type == "subscription.trial_ending"
        assert event.days_remaining == 3

    def test_subscription_trial_ended_event(self):
        """Test SubscriptionTrialEnded event."""
        event = SubscriptionTrialEnded(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            subscription_id="sub_trial_end",
            tier="pro",
            converted_to_paid=True,
        )

        assert event.event_type == "subscription.trial_ended"
        assert event.converted_to_paid is True

    def test_subscription_past_due_event(self):
        """Test SubscriptionPastDue event."""
        event = SubscriptionPastDue(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            subscription_id="sub_pastdue",
            tier="starter",
            amount_due_cents=2900,
            days_past_due=5,
        )

        assert event.event_type == "subscription.past_due"
        assert event.amount_due_cents == 2900
        assert event.days_past_due == 5


class TestPaymentEvents:
    """Tests for payment domain events."""

    def test_payment_succeeded_event(self):
        """Test PaymentSucceeded event."""
        event = PaymentSucceeded(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            payment_id="pay_success",
            subscription_id="sub_test",
            amount_cents=2900,
            currency="usd",
            stripe_payment_intent_id="pi_test123",
        )

        assert event.event_type == "payment.succeeded"
        assert event.amount_cents == 2900
        assert event.currency == "usd"

    def test_payment_failed_event(self):
        """Test PaymentFailed event."""
        event = PaymentFailed(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            payment_id="pay_failed",
            subscription_id="sub_test",
            amount_cents=2900,
            currency="usd",
            failure_code="card_declined",
            failure_reason="Your card was declined",
            retry_count=1,
            next_retry_at="2025-01-20T00:00:00Z",
        )

        assert event.event_type == "payment.failed"
        assert event.failure_code == "card_declined"
        assert event.retry_count == 1

    def test_payment_refunded_event(self):
        """Test PaymentRefunded event."""
        event = PaymentRefunded(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            payment_id="pay_refund",
            subscription_id="sub_test",
            refund_amount_cents=2900,
            original_amount_cents=2900,
            currency="usd",
            reason="Customer request",
            is_partial=False,
        )

        assert event.event_type == "payment.refunded"
        assert event.is_partial is False
        assert event.refund_amount_cents == event.original_amount_cents

    def test_payment_refunded_partial(self):
        """Test partial refund event."""
        event = PaymentRefunded(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            payment_id="pay_partial",
            subscription_id="sub_test",
            refund_amount_cents=1000,
            original_amount_cents=2900,
            is_partial=True,
        )

        assert event.is_partial is True
        assert event.refund_amount_cents < event.original_amount_cents

    def test_payment_disputed_event(self):
        """Test PaymentDisputed event."""
        event = PaymentDisputed(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            payment_id="pay_dispute",
            subscription_id="sub_test",
            amount_cents=2900,
            reason="fraudulent",
            evidence_due_by="2025-02-01T00:00:00Z",
        )

        assert event.event_type == "payment.disputed"
        assert event.reason == "fraudulent"


class TestInvoiceEvents:
    """Tests for invoice domain events."""

    def test_invoice_created_event(self):
        """Test InvoiceCreated event."""
        event = InvoiceCreated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            invoice_id="inv_new",
            subscription_id="sub_test",
            total_cents=2900,
            currency="usd",
            due_date="2025-02-01T00:00:00Z",
        )

        assert event.event_type == "invoice.created"
        assert event.total_cents == 2900

    def test_invoice_paid_event(self):
        """Test InvoicePaid event."""
        event = InvoicePaid(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            invoice_id="inv_paid",
            subscription_id="sub_test",
            total_cents=2900,
            currency="usd",
            payment_id="pay_test",
        )

        assert event.event_type == "invoice.paid"
        assert event.payment_id == "pay_test"

    def test_invoice_payment_failed_event(self):
        """Test InvoicePaymentFailed event."""
        event = InvoicePaymentFailed(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            invoice_id="inv_failed",
            subscription_id="sub_test",
            amount_due_cents=2900,
            attempt_count=2,
            next_attempt_at="2025-01-20T00:00:00Z",
        )

        assert event.event_type == "invoice.payment_failed"
        assert event.attempt_count == 2

    def test_invoice_upcoming_event(self):
        """Test InvoiceUpcoming event."""
        event = InvoiceUpcoming(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            subscription_id="sub_test",
            amount_cents=2900,
            currency="usd",
            billing_date="2025-02-01",
        )

        assert event.event_type == "invoice.upcoming"
        assert event.billing_date == "2025-02-01"


class TestQuotaEvents:
    """Tests for quota domain events."""

    def test_quota_warning_event(self):
        """Test QuotaWarning event."""
        event = QuotaWarning(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            quota_type="tokens",
            current_usage=80000,
            limit=100000,
            percentage_used=80.0,
            threshold_percent=80,
        )

        assert event.event_type == "quota.warning"
        assert event.percentage_used == 80.0
        assert event.threshold_percent == 80

    def test_quota_warning_90_percent(self):
        """Test 90% quota warning."""
        event = QuotaWarning(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            quota_type="documents",
            current_usage=45,
            limit=50,
            percentage_used=90.0,
            threshold_percent=90,
        )

        assert event.threshold_percent == 90

    def test_quota_exceeded_event(self):
        """Test QuotaExceeded event."""
        event = QuotaExceeded(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            quota_type="tokens",
            current_usage=100000,
            limit=100000,
            requested_amount=10000,
            action_blocked="Query execution blocked due to token limit",
        )

        assert event.event_type == "quota.exceeded"
        assert event.action_blocked is not None

    def test_quota_reset_event(self):
        """Test QuotaReset event."""
        event = QuotaReset(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            reset_type="daily",
            quota_types_reset=["queries"],
            previous_usage={"queries": 45},
        )

        assert event.event_type == "quota.reset"
        assert event.reset_type == "daily"
        assert "queries" in event.quota_types_reset

    def test_quota_reset_monthly(self):
        """Test monthly quota reset."""
        event = QuotaReset(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            reset_type="monthly",
            quota_types_reset=["tokens", "queries", "storage"],
            previous_usage={"tokens": 500000, "queries": 1000},
        )

        assert event.reset_type == "monthly"
        assert len(event.quota_types_reset) == 3

    def test_quota_increased_event(self):
        """Test QuotaIncreased event."""
        event = QuotaIncreased(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            quota_type="tokens",
            old_limit=100000,
            new_limit=1000000,
            reason="tier_upgrade",
        )

        assert event.event_type == "quota.increased"
        assert event.new_limit > event.old_limit
        assert event.reason == "tier_upgrade"

    def test_quota_decreased_event(self):
        """Test QuotaDecreased event."""
        event = QuotaDecreased(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            quota_type="documents",
            old_limit=500,
            new_limit=50,
            current_usage=100,
            over_limit=True,
            reason="tier_downgrade",
        )

        assert event.event_type == "quota.decreased"
        assert event.new_limit < event.old_limit
        assert event.over_limit is True


class TestPaymentMethodEvents:
    """Tests for payment method domain events."""

    def test_payment_method_added_event(self):
        """Test PaymentMethodAdded event."""
        event = PaymentMethodAdded(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            payment_method_id="pm_local",
            stripe_payment_method_id="pm_stripe123",
            type="card",
            card_brand="visa",
            card_last4="4242",
            is_default=True,
        )

        assert event.event_type == "payment_method.added"
        assert event.card_brand == "visa"
        assert event.is_default is True

    def test_payment_method_removed_event(self):
        """Test PaymentMethodRemoved event."""
        event = PaymentMethodRemoved(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            payment_method_id="pm_local",
            stripe_payment_method_id="pm_stripe123",
            was_default=False,
        )

        assert event.event_type == "payment_method.removed"
        assert event.was_default is False

    def test_payment_method_set_default_event(self):
        """Test PaymentMethodSetDefault event."""
        event = PaymentMethodSetDefault(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            payment_method_id="pm_new_default",
            stripe_payment_method_id="pm_stripe456",
            previous_default_id="pm_old_default",
        )

        assert event.event_type == "payment_method.set_default"
        assert event.previous_default_id is not None

    def test_payment_method_expiring_event(self):
        """Test PaymentMethodExpiring event."""
        event = PaymentMethodExpiring(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            payment_method_id="pm_expiring",
            card_brand="mastercard",
            card_last4="5555",
            exp_month=2,
            exp_year=2025,
            days_until_expiry=30,
        )

        assert event.event_type == "payment_method.expiring"
        assert event.days_until_expiry == 30


class TestStripeCustomerEvents:
    """Tests for Stripe customer domain events."""

    def test_stripe_customer_created_event(self):
        """Test StripeCustomerCreated event."""
        event = StripeCustomerCreated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            stripe_customer_id="cus_test123",
            email="billing@example.com",
        )

        assert event.event_type == "stripe_customer.created"
        assert event.stripe_customer_id == "cus_test123"

    def test_stripe_customer_updated_event(self):
        """Test StripeCustomerUpdated event."""
        event = StripeCustomerUpdated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            stripe_customer_id="cus_test123",
            updated_fields=["email", "name"],
        )

        assert event.event_type == "stripe_customer.updated"
        assert "email" in event.updated_fields


class TestBudgetEvents:
    """Tests for budget domain events."""

    def test_budget_threshold_reached_event(self):
        """Test BudgetThresholdReached event."""
        event = BudgetThresholdReached(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            threshold_percent=75,
            current_spend_cents=7500,
            budget_cents=10000,
            period="monthly",
        )

        assert event.event_type == "budget.threshold_reached"
        assert event.threshold_percent == 75
        assert event.period == "monthly"

    def test_budget_threshold_100_percent(self):
        """Test 100% budget threshold."""
        event = BudgetThresholdReached(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            threshold_percent=100,
            current_spend_cents=10500,
            budget_cents=10000,
            period="monthly",
        )

        assert event.threshold_percent == 100
        assert event.current_spend_cents > event.budget_cents

    def test_cost_anomaly_detected_event(self):
        """Test CostAnomalyDetected event."""
        event = CostAnomalyDetected(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            anomaly_type="spike",
            current_period_spend_cents=50000,
            average_spend_cents=10000,
            percent_increase=400.0,
            details="Unusual spending spike detected - 5x normal usage",
        )

        assert event.event_type == "cost.anomaly_detected"
        assert event.anomaly_type == "spike"
        assert event.percent_increase == 400.0


class TestEventDefaults:
    """Tests for event default values."""

    def test_subscription_created_defaults(self):
        """Test SubscriptionCreated default values."""
        event = SubscriptionCreated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )

        assert event.subscription_id == ""
        assert event.tier == ""
        assert event.billing_interval == "monthly"
        assert event.trial_days == 0
        assert event.trial_end is None

    def test_payment_failed_defaults(self):
        """Test PaymentFailed default values."""
        event = PaymentFailed(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )

        assert event.payment_id == ""
        assert event.subscription_id == ""
        assert event.amount_cents == 0
        assert event.currency == "usd"
        assert event.failure_code is None
        assert event.failure_reason == ""
        assert event.retry_count == 0
        assert event.next_retry_at is None

    def test_quota_warning_defaults(self):
        """Test QuotaWarning default values."""
        event = QuotaWarning(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
        )

        assert event.quota_type == ""
        assert event.current_usage == 0
        assert event.limit == 0
        assert event.percentage_used == 0.0
        assert event.threshold_percent == 80
