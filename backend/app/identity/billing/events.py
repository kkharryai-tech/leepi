"""
Domain events for the billing module.

Defines events for subscription lifecycle, payments, invoices,
and quota management.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any

from app.platform.events.base import DomainEvent


# === Subscription Events ===

@dataclass
class SubscriptionCreated(DomainEvent):
    """Emitted when a new subscription is created."""
    subscription_id: str = ""
    tier: str = ""
    billing_interval: str = "monthly"
    trial_days: int = 0
    trial_end: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "subscription.created"


@dataclass
class SubscriptionTierChanged(DomainEvent):
    """Emitted when subscription tier changes (upgrade/downgrade)."""
    subscription_id: str = ""
    old_tier: str = ""
    new_tier: str = ""
    change_type: str = ""  # "upgrade" or "downgrade"
    effective_date: Optional[str] = None
    prorated: bool = True

    @property
    def event_type(self) -> str:
        return "subscription.tier_changed"


@dataclass
class SubscriptionCanceled(DomainEvent):
    """Emitted when subscription is canceled."""
    subscription_id: str = ""
    tier: str = ""
    reason: Optional[str] = None
    immediate: bool = False
    cancel_at: Optional[str] = None  # ISO timestamp when cancellation takes effect

    @property
    def event_type(self) -> str:
        return "subscription.canceled"


@dataclass
class SubscriptionReactivated(DomainEvent):
    """Emitted when a canceled subscription is reactivated."""
    subscription_id: str = ""
    tier: str = ""
    previous_status: str = ""

    @property
    def event_type(self) -> str:
        return "subscription.reactivated"


@dataclass
class SubscriptionRenewed(DomainEvent):
    """Emitted when subscription renews for a new period."""
    subscription_id: str = ""
    tier: str = ""
    period_start: str = ""
    period_end: str = ""
    amount_cents: int = 0

    @property
    def event_type(self) -> str:
        return "subscription.renewed"


@dataclass
class SubscriptionTrialEnding(DomainEvent):
    """Emitted when subscription trial is about to end (3 days before)."""
    subscription_id: str = ""
    tier: str = ""
    trial_end: str = ""
    days_remaining: int = 0

    @property
    def event_type(self) -> str:
        return "subscription.trial_ending"


@dataclass
class SubscriptionTrialEnded(DomainEvent):
    """Emitted when subscription trial has ended."""
    subscription_id: str = ""
    tier: str = ""
    converted_to_paid: bool = False

    @property
    def event_type(self) -> str:
        return "subscription.trial_ended"


@dataclass
class SubscriptionPastDue(DomainEvent):
    """Emitted when subscription becomes past due."""
    subscription_id: str = ""
    tier: str = ""
    amount_due_cents: int = 0
    days_past_due: int = 0

    @property
    def event_type(self) -> str:
        return "subscription.past_due"


# === Payment Events ===

@dataclass
class PaymentSucceeded(DomainEvent):
    """Emitted when a payment succeeds."""
    payment_id: str = ""
    subscription_id: str = ""
    amount_cents: int = 0
    currency: str = "usd"
    stripe_payment_intent_id: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "payment.succeeded"


@dataclass
class PaymentFailed(DomainEvent):
    """Emitted when a payment fails."""
    payment_id: str = ""
    subscription_id: str = ""
    amount_cents: int = 0
    currency: str = "usd"
    failure_code: Optional[str] = None
    failure_reason: str = ""
    retry_count: int = 0
    next_retry_at: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "payment.failed"


@dataclass
class PaymentRefunded(DomainEvent):
    """Emitted when a payment is refunded."""
    payment_id: str = ""
    subscription_id: str = ""
    refund_amount_cents: int = 0
    original_amount_cents: int = 0
    currency: str = "usd"
    reason: Optional[str] = None
    is_partial: bool = False

    @property
    def event_type(self) -> str:
        return "payment.refunded"


@dataclass
class PaymentDisputed(DomainEvent):
    """Emitted when a payment is disputed (chargeback)."""
    payment_id: str = ""
    subscription_id: str = ""
    amount_cents: int = 0
    reason: str = ""
    evidence_due_by: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "payment.disputed"


# === Invoice Events ===

@dataclass
class InvoiceCreated(DomainEvent):
    """Emitted when an invoice is created."""
    invoice_id: str = ""
    subscription_id: str = ""
    total_cents: int = 0
    currency: str = "usd"
    due_date: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "invoice.created"


@dataclass
class InvoicePaid(DomainEvent):
    """Emitted when an invoice is paid."""
    invoice_id: str = ""
    subscription_id: str = ""
    total_cents: int = 0
    currency: str = "usd"
    payment_id: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "invoice.paid"


@dataclass
class InvoicePaymentFailed(DomainEvent):
    """Emitted when invoice payment fails."""
    invoice_id: str = ""
    subscription_id: str = ""
    amount_due_cents: int = 0
    attempt_count: int = 0
    next_attempt_at: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "invoice.payment_failed"


@dataclass
class InvoiceUpcoming(DomainEvent):
    """Emitted when an invoice is upcoming (sent 7 days before)."""
    subscription_id: str = ""
    amount_cents: int = 0
    currency: str = "usd"
    billing_date: str = ""

    @property
    def event_type(self) -> str:
        return "invoice.upcoming"


# === Quota Events ===

@dataclass
class QuotaWarning(DomainEvent):
    """Emitted when usage approaches quota limit (80%, 90%)."""
    quota_type: str = ""  # "tokens", "documents", "storage", "queries"
    current_usage: int = 0
    limit: int = 0
    percentage_used: float = 0.0
    threshold_percent: int = 80  # 80 or 90

    @property
    def event_type(self) -> str:
        return "quota.warning"


@dataclass
class QuotaExceeded(DomainEvent):
    """Emitted when quota is exceeded."""
    quota_type: str = ""
    current_usage: int = 0
    limit: int = 0
    requested_amount: int = 0
    action_blocked: str = ""  # Description of what was blocked

    @property
    def event_type(self) -> str:
        return "quota.exceeded"


@dataclass
class QuotaReset(DomainEvent):
    """Emitted when quotas are reset (daily/monthly)."""
    reset_type: str = ""  # "daily" or "monthly"
    quota_types_reset: list = field(default_factory=list)  # ["tokens", "queries", etc.]
    previous_usage: Dict[str, int] = field(default_factory=dict)

    @property
    def event_type(self) -> str:
        return "quota.reset"


@dataclass
class QuotaIncreased(DomainEvent):
    """Emitted when quota limits are increased (e.g., tier upgrade)."""
    quota_type: str = ""
    old_limit: int = 0
    new_limit: int = 0
    reason: str = ""  # "tier_upgrade", "add_on", "manual"

    @property
    def event_type(self) -> str:
        return "quota.increased"


@dataclass
class QuotaDecreased(DomainEvent):
    """Emitted when quota limits are decreased (e.g., tier downgrade)."""
    quota_type: str = ""
    old_limit: int = 0
    new_limit: int = 0
    current_usage: int = 0
    over_limit: bool = False  # True if current usage exceeds new limit
    reason: str = ""

    @property
    def event_type(self) -> str:
        return "quota.decreased"


# === Payment Method Events ===

@dataclass
class PaymentMethodAdded(DomainEvent):
    """Emitted when a payment method is added."""
    payment_method_id: str = ""
    stripe_payment_method_id: str = ""
    type: str = ""  # "card", "bank_account", etc.
    card_brand: Optional[str] = None
    card_last4: Optional[str] = None
    is_default: bool = False

    @property
    def event_type(self) -> str:
        return "payment_method.added"


@dataclass
class PaymentMethodRemoved(DomainEvent):
    """Emitted when a payment method is removed."""
    payment_method_id: str = ""
    stripe_payment_method_id: str = ""
    was_default: bool = False

    @property
    def event_type(self) -> str:
        return "payment_method.removed"


@dataclass
class PaymentMethodSetDefault(DomainEvent):
    """Emitted when a payment method is set as default."""
    payment_method_id: str = ""
    stripe_payment_method_id: str = ""
    previous_default_id: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "payment_method.set_default"


@dataclass
class PaymentMethodExpiring(DomainEvent):
    """Emitted when a payment method is about to expire (30 days before)."""
    payment_method_id: str = ""
    card_brand: str = ""
    card_last4: str = ""
    exp_month: int = 0
    exp_year: int = 0
    days_until_expiry: int = 0

    @property
    def event_type(self) -> str:
        return "payment_method.expiring"


# === Stripe Customer Events ===

@dataclass
class StripeCustomerCreated(DomainEvent):
    """Emitted when a Stripe customer is created."""
    stripe_customer_id: str = ""
    email: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "stripe_customer.created"


@dataclass
class StripeCustomerUpdated(DomainEvent):
    """Emitted when Stripe customer info is updated."""
    stripe_customer_id: str = ""
    updated_fields: list = field(default_factory=list)

    @property
    def event_type(self) -> str:
        return "stripe_customer.updated"


# === Budget/Cost Events ===

@dataclass
class BudgetThresholdReached(DomainEvent):
    """Emitted when organization spending reaches a budget threshold."""
    threshold_percent: int = 0  # 50, 75, 90, 100
    current_spend_cents: int = 0
    budget_cents: int = 0
    period: str = ""  # "daily", "weekly", "monthly"

    @property
    def event_type(self) -> str:
        return "budget.threshold_reached"


@dataclass
class CostAnomalyDetected(DomainEvent):
    """Emitted when unusual spending pattern is detected."""
    anomaly_type: str = ""  # "spike", "unusual_pattern"
    current_period_spend_cents: int = 0
    average_spend_cents: int = 0
    percent_increase: float = 0.0
    details: str = ""

    @property
    def event_type(self) -> str:
        return "cost.anomaly_detected"
