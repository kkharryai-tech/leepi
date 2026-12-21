"""
SQLAlchemy models for the billing module.

Defines Subscription, Payment, Invoice, UsageQuota, StripeCustomer,
and PaymentMethod models for subscription and billing management.
"""

from datetime import datetime
from typing import Optional, Dict, Any, List
from uuid import uuid4
from enum import Enum

from sqlalchemy import (
    String,
    Boolean,
    DateTime,
    Integer,
    BigInteger,
    Float,
    Text,
    ForeignKey,
    Index,
    JSON,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship, Mapped, mapped_column
from sqlalchemy.sql import func

from app.platform.database.connection import Base
from app.identity.tenants.models import SubscriptionTier


class SubscriptionStatus(str, Enum):
    """Subscription status enumeration."""
    ACTIVE = "active"
    TRIALING = "trialing"
    PAST_DUE = "past_due"
    CANCELED = "canceled"
    UNPAID = "unpaid"
    INCOMPLETE = "incomplete"
    INCOMPLETE_EXPIRED = "incomplete_expired"
    PAUSED = "paused"

    @classmethod
    def active_statuses(cls) -> List["SubscriptionStatus"]:
        """Return list of statuses that allow feature access."""
        return [cls.ACTIVE, cls.TRIALING]

    def is_active(self) -> bool:
        """Check if this status allows feature access."""
        return self in self.active_statuses()


class PaymentStatus(str, Enum):
    """Payment status enumeration."""
    PENDING = "pending"
    PROCESSING = "processing"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    REFUNDED = "refunded"
    PARTIALLY_REFUNDED = "partially_refunded"
    DISPUTED = "disputed"
    CANCELED = "canceled"

    def is_successful(self) -> bool:
        """Check if this status represents a successful payment."""
        return self == PaymentStatus.SUCCEEDED


class InvoiceStatus(str, Enum):
    """Invoice status enumeration."""
    DRAFT = "draft"
    OPEN = "open"
    PAID = "paid"
    UNCOLLECTIBLE = "uncollectible"
    VOID = "void"

    def is_paid(self) -> bool:
        """Check if this invoice is paid."""
        return self == InvoiceStatus.PAID


class Subscription(Base):
    """
    Subscription model - tracks organization's subscription to a plan.

    Each organization has exactly one subscription record that tracks
    their current plan, billing cycle, and Stripe subscription.
    """
    __tablename__ = "subscriptions"

    # Primary key
    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )

    # Organization reference (1:1 relationship)
    org_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )

    # Stripe subscription ID
    stripe_subscription_id: Mapped[Optional[str]] = mapped_column(
        String(100),
        unique=True,
        nullable=True,
    )

    # Plan details
    tier: Mapped[str] = mapped_column(
        String(20),
        default=SubscriptionTier.FREE.value,
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(30),
        default=SubscriptionStatus.ACTIVE.value,
        nullable=False,
    )

    # Billing cycle
    billing_period_start: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    billing_period_end: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # Billing interval (monthly or yearly)
    billing_interval: Mapped[str] = mapped_column(
        String(20),
        default="monthly",
        nullable=False,
    )

    # Trial info
    trial_start: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    trial_end: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # Cancellation
    cancel_at_period_end: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )

    canceled_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    cancellation_reason: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
    )

    # Metadata
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(
        JSON,
        default=dict,
        nullable=False,
    )

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=True,
    )

    # Relationships
    payments = relationship(
        "Payment",
        back_populates="subscription",
        cascade="all, delete-orphan",
    )
    invoices = relationship(
        "Invoice",
        back_populates="subscription",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        Index("ix_subscriptions_tier_status", "tier", "status"),
    )

    @property
    def status_enum(self) -> SubscriptionStatus:
        """Get status as enum."""
        return SubscriptionStatus(self.status)

    @property
    def tier_enum(self) -> SubscriptionTier:
        """Get tier as enum."""
        return SubscriptionTier(self.tier)

    @property
    def is_active(self) -> bool:
        """Check if subscription allows feature access."""
        return self.status_enum.is_active()

    @property
    def is_trialing(self) -> bool:
        """Check if subscription is in trial period."""
        return self.status == SubscriptionStatus.TRIALING.value

    @property
    def is_canceled(self) -> bool:
        """Check if subscription is canceled."""
        return self.status == SubscriptionStatus.CANCELED.value

    @property
    def days_until_trial_end(self) -> Optional[int]:
        """Get days remaining in trial, or None if not trialing."""
        if not self.is_trialing or not self.trial_end:
            return None
        delta = self.trial_end - datetime.utcnow()
        return max(0, delta.days)

    def cancel(self, reason: Optional[str] = None, immediate: bool = False) -> None:
        """Cancel the subscription."""
        self.canceled_at = datetime.utcnow()
        self.cancellation_reason = reason
        if immediate:
            self.status = SubscriptionStatus.CANCELED.value
        else:
            self.cancel_at_period_end = True

    def reactivate(self) -> None:
        """Reactivate a canceled subscription."""
        self.canceled_at = None
        self.cancellation_reason = None
        self.cancel_at_period_end = False
        self.status = SubscriptionStatus.ACTIVE.value

    def to_dict(self) -> Dict[str, Any]:
        """Convert subscription to dictionary."""
        return {
            "id": self.id,
            "org_id": self.org_id,
            "tier": self.tier,
            "status": self.status,
            "stripe_subscription_id": self.stripe_subscription_id,
            "billing_period_start": self.billing_period_start.isoformat() if self.billing_period_start else None,
            "billing_period_end": self.billing_period_end.isoformat() if self.billing_period_end else None,
            "billing_interval": self.billing_interval,
            "trial_start": self.trial_start.isoformat() if self.trial_start else None,
            "trial_end": self.trial_end.isoformat() if self.trial_end else None,
            "cancel_at_period_end": self.cancel_at_period_end,
            "canceled_at": self.canceled_at.isoformat() if self.canceled_at else None,
            "is_active": self.is_active,
            "is_trialing": self.is_trialing,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    def __repr__(self) -> str:
        return f"<Subscription(id={self.id}, org_id={self.org_id}, tier={self.tier}, status={self.status})>"


class StripeCustomer(Base):
    """
    Stripe customer model - links organization to Stripe customer.

    Each organization can have one Stripe customer record that stores
    their Stripe customer ID and payment method information.
    """
    __tablename__ = "stripe_customers"

    # Primary key
    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )

    # Organization reference
    org_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )

    # Stripe customer ID
    stripe_customer_id: Mapped[str] = mapped_column(
        String(100),
        unique=True,
        nullable=False,
    )

    # Default payment method
    default_payment_method_id: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
    )

    # Customer info snapshot
    email: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
    )

    name: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
    )

    # Billing address (JSON)
    billing_address: Mapped[Dict[str, Any]] = mapped_column(
        JSON,
        default=dict,
        nullable=False,
    )

    # Tax info
    tax_exempt: Mapped[str] = mapped_column(
        String(20),
        default="none",
        nullable=False,
    )  # none, exempt, reverse

    # Metadata
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(
        JSON,
        default=dict,
        nullable=False,
    )

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=True,
    )

    # Relationships
    payment_methods = relationship(
        "PaymentMethod",
        back_populates="customer",
        cascade="all, delete-orphan",
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "org_id": self.org_id,
            "stripe_customer_id": self.stripe_customer_id,
            "default_payment_method_id": self.default_payment_method_id,
            "email": self.email,
            "name": self.name,
            "tax_exempt": self.tax_exempt,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self) -> str:
        return f"<StripeCustomer(id={self.id}, org_id={self.org_id}, stripe_id={self.stripe_customer_id})>"


class PaymentMethod(Base):
    """
    Payment method model - stores payment method info for a customer.

    Links to Stripe payment methods and caches card details for display.
    """
    __tablename__ = "payment_methods"

    # Primary key
    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )

    # Customer reference
    customer_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("stripe_customers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # Stripe payment method ID
    stripe_payment_method_id: Mapped[str] = mapped_column(
        String(100),
        unique=True,
        nullable=False,
    )

    # Type (card, bank_account, etc.)
    type: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
    )

    # Card details (if card)
    card_brand: Mapped[Optional[str]] = mapped_column(
        String(20),
        nullable=True,
    )  # visa, mastercard, amex, etc.

    card_last4: Mapped[Optional[str]] = mapped_column(
        String(4),
        nullable=True,
    )

    card_exp_month: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
    )

    card_exp_year: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
    )

    # Default flag
    is_default: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    customer = relationship("StripeCustomer", back_populates="payment_methods")

    @property
    def is_expired(self) -> bool:
        """Check if card is expired."""
        if not self.card_exp_month or not self.card_exp_year:
            return False
        now = datetime.utcnow()
        # Card is valid through the end of the expiration month
        if self.card_exp_month == 12:
            exp_date = datetime(self.card_exp_year + 1, 1, 1)
        else:
            exp_date = datetime(self.card_exp_year, self.card_exp_month + 1, 1)
        return now >= exp_date

    @property
    def display_name(self) -> str:
        """Get display name for the payment method."""
        if self.type == "card" and self.card_brand and self.card_last4:
            return f"{self.card_brand.title()} ****{self.card_last4}"
        return f"{self.type.title()} payment method"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "customer_id": self.customer_id,
            "stripe_payment_method_id": self.stripe_payment_method_id,
            "type": self.type,
            "card_brand": self.card_brand,
            "card_last4": self.card_last4,
            "card_exp_month": self.card_exp_month,
            "card_exp_year": self.card_exp_year,
            "is_default": self.is_default,
            "is_expired": self.is_expired,
            "display_name": self.display_name,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self) -> str:
        return f"<PaymentMethod(id={self.id}, type={self.type}, last4={self.card_last4})>"


class Payment(Base):
    """
    Payment model - tracks individual payments/charges.

    Records all payment attempts and their outcomes.
    """
    __tablename__ = "payments"

    # Primary key
    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )

    # References
    subscription_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("subscriptions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    org_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Stripe references
    stripe_payment_intent_id: Mapped[Optional[str]] = mapped_column(
        String(100),
        unique=True,
        nullable=True,
    )

    stripe_charge_id: Mapped[Optional[str]] = mapped_column(
        String(100),
        unique=True,
        nullable=True,
    )

    # Amount in cents
    amount_cents: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    currency: Mapped[str] = mapped_column(
        String(3),
        default="usd",
        nullable=False,
    )

    # Status
    status: Mapped[str] = mapped_column(
        String(30),
        default=PaymentStatus.PENDING.value,
        nullable=False,
    )

    # Description
    description: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
    )

    # Failure info
    failure_code: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
    )

    failure_message: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
    )

    # Refund info
    refunded_amount_cents: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )

    refunded_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # Metadata
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(
        JSON,
        default=dict,
        nullable=False,
    )

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=True,
    )

    # Relationships
    subscription = relationship("Subscription", back_populates="payments")

    __table_args__ = (
        Index("ix_payments_org_created", "org_id", "created_at"),
        Index("ix_payments_status_created", "status", "created_at"),
    )

    @property
    def status_enum(self) -> PaymentStatus:
        """Get status as enum."""
        return PaymentStatus(self.status)

    @property
    def amount_dollars(self) -> float:
        """Get amount in dollars."""
        return self.amount_cents / 100.0

    @property
    def refunded_dollars(self) -> float:
        """Get refunded amount in dollars."""
        return self.refunded_amount_cents / 100.0

    @property
    def net_amount_cents(self) -> int:
        """Get net amount after refunds."""
        return self.amount_cents - self.refunded_amount_cents

    @property
    def is_successful(self) -> bool:
        """Check if payment was successful."""
        return self.status_enum.is_successful()

    @property
    def is_refunded(self) -> bool:
        """Check if payment is fully refunded."""
        return self.status == PaymentStatus.REFUNDED.value

    def mark_succeeded(self, charge_id: Optional[str] = None) -> None:
        """Mark payment as succeeded."""
        self.status = PaymentStatus.SUCCEEDED.value
        if charge_id:
            self.stripe_charge_id = charge_id

    def mark_failed(self, code: str, message: str) -> None:
        """Mark payment as failed."""
        self.status = PaymentStatus.FAILED.value
        self.failure_code = code
        self.failure_message = message

    def refund(self, amount_cents: Optional[int] = None) -> None:
        """Process a refund."""
        refund_amount = amount_cents or self.amount_cents
        self.refunded_amount_cents += refund_amount
        self.refunded_at = datetime.utcnow()
        if self.refunded_amount_cents >= self.amount_cents:
            self.status = PaymentStatus.REFUNDED.value
        else:
            self.status = PaymentStatus.PARTIALLY_REFUNDED.value

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "subscription_id": self.subscription_id,
            "org_id": self.org_id,
            "stripe_payment_intent_id": self.stripe_payment_intent_id,
            "stripe_charge_id": self.stripe_charge_id,
            "amount_cents": self.amount_cents,
            "amount_dollars": self.amount_dollars,
            "currency": self.currency,
            "status": self.status,
            "description": self.description,
            "failure_code": self.failure_code,
            "failure_message": self.failure_message,
            "refunded_amount_cents": self.refunded_amount_cents,
            "net_amount_cents": self.net_amount_cents,
            "is_successful": self.is_successful,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    def __repr__(self) -> str:
        return f"<Payment(id={self.id}, amount={self.amount_cents}, status={self.status})>"


class Invoice(Base):
    """
    Invoice model - tracks invoices for subscriptions.

    Stores invoice details including line items and payment status.
    """
    __tablename__ = "invoices"

    # Primary key
    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )

    # References
    subscription_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("subscriptions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    org_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Stripe reference
    stripe_invoice_id: Mapped[Optional[str]] = mapped_column(
        String(100),
        unique=True,
        nullable=True,
    )

    # Invoice number (human-readable)
    invoice_number: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
    )

    # Amounts in cents
    subtotal_cents: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    tax_cents: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )

    discount_cents: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )

    total_cents: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    amount_paid_cents: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )

    amount_due_cents: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    currency: Mapped[str] = mapped_column(
        String(3),
        default="usd",
        nullable=False,
    )

    # Status
    status: Mapped[str] = mapped_column(
        String(20),
        default=InvoiceStatus.DRAFT.value,
        nullable=False,
    )

    # Dates
    period_start: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    period_end: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    due_date: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    paid_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # PDF URL
    invoice_pdf_url: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
    )

    hosted_invoice_url: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
    )

    # Line items (JSON array)
    line_items: Mapped[List[Any]] = mapped_column(
        JSON,
        default=list,
        nullable=False,
    )

    # Metadata
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(
        JSON,
        default=dict,
        nullable=False,
    )

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=True,
    )

    # Relationships
    subscription = relationship("Subscription", back_populates="invoices")

    __table_args__ = (
        Index("ix_invoices_org_created", "org_id", "created_at"),
        Index("ix_invoices_status_due", "status", "due_date"),
    )

    @property
    def status_enum(self) -> InvoiceStatus:
        """Get status as enum."""
        return InvoiceStatus(self.status)

    @property
    def total_dollars(self) -> float:
        """Get total in dollars."""
        return self.total_cents / 100.0

    @property
    def amount_due_dollars(self) -> float:
        """Get amount due in dollars."""
        return self.amount_due_cents / 100.0

    @property
    def is_paid(self) -> bool:
        """Check if invoice is paid."""
        return self.status_enum.is_paid()

    @property
    def is_overdue(self) -> bool:
        """Check if invoice is overdue."""
        if self.is_paid or not self.due_date:
            return False
        return datetime.utcnow() > self.due_date

    def mark_paid(self, amount_cents: Optional[int] = None) -> None:
        """Mark invoice as paid."""
        self.status = InvoiceStatus.PAID.value
        self.paid_at = datetime.utcnow()
        self.amount_paid_cents = amount_cents or self.total_cents
        self.amount_due_cents = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "subscription_id": self.subscription_id,
            "org_id": self.org_id,
            "stripe_invoice_id": self.stripe_invoice_id,
            "invoice_number": self.invoice_number,
            "subtotal_cents": self.subtotal_cents,
            "tax_cents": self.tax_cents,
            "discount_cents": self.discount_cents,
            "total_cents": self.total_cents,
            "total_dollars": self.total_dollars,
            "amount_paid_cents": self.amount_paid_cents,
            "amount_due_cents": self.amount_due_cents,
            "amount_due_dollars": self.amount_due_dollars,
            "currency": self.currency,
            "status": self.status,
            "period_start": self.period_start.isoformat() if self.period_start else None,
            "period_end": self.period_end.isoformat() if self.period_end else None,
            "due_date": self.due_date.isoformat() if self.due_date else None,
            "paid_at": self.paid_at.isoformat() if self.paid_at else None,
            "invoice_pdf_url": self.invoice_pdf_url,
            "hosted_invoice_url": self.hosted_invoice_url,
            "line_items": self.line_items,
            "is_paid": self.is_paid,
            "is_overdue": self.is_overdue,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self) -> str:
        return f"<Invoice(id={self.id}, number={self.invoice_number}, status={self.status})>"


class UsageQuota(Base):
    """
    Usage quota model - tracks and enforces usage limits per organization.

    Stores current usage and limits for tokens, documents, storage,
    queries, and members based on the subscription tier.
    """
    __tablename__ = "usage_quotas"

    # Primary key
    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )

    # Organization reference (1:1)
    org_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )

    # Token quotas
    monthly_token_limit: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
    )

    tokens_used_this_period: Mapped[int] = mapped_column(
        BigInteger,
        default=0,
        nullable=False,
    )

    # Document quotas
    max_documents: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    documents_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )

    # Storage quotas (in bytes)
    storage_limit_bytes: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
    )

    storage_used_bytes: Mapped[int] = mapped_column(
        BigInteger,
        default=0,
        nullable=False,
    )

    # Query quotas
    daily_query_limit: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    queries_today: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )

    queries_today_reset_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # Member quotas
    max_members: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    members_count: Mapped[int] = mapped_column(
        Integer,
        default=1,
        nullable=False,
    )

    # Feature flags (based on tier)
    features: Mapped[Dict[str, Any]] = mapped_column(
        JSON,
        default=dict,
        nullable=False,
    )

    # Period tracking
    period_start: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    period_end: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    # Last reset timestamp
    last_monthly_reset: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=True,
    )

    __table_args__ = (
        Index("ix_usage_quotas_period", "period_start", "period_end"),
    )

    # Computed properties
    @property
    def tokens_remaining(self) -> int:
        """Get remaining tokens for this period."""
        return max(0, self.monthly_token_limit - self.tokens_used_this_period)

    @property
    def tokens_percentage_used(self) -> float:
        """Get percentage of tokens used."""
        if self.monthly_token_limit == 0:
            return 100.0
        return (self.tokens_used_this_period / self.monthly_token_limit) * 100

    @property
    def documents_remaining(self) -> int:
        """Get remaining document slots."""
        return max(0, self.max_documents - self.documents_count)

    @property
    def documents_percentage_used(self) -> float:
        """Get percentage of document slots used."""
        if self.max_documents == 0:
            return 100.0
        return (self.documents_count / self.max_documents) * 100

    @property
    def storage_remaining_bytes(self) -> int:
        """Get remaining storage in bytes."""
        return max(0, self.storage_limit_bytes - self.storage_used_bytes)

    @property
    def storage_percentage_used(self) -> float:
        """Get percentage of storage used."""
        if self.storage_limit_bytes == 0:
            return 100.0
        return (self.storage_used_bytes / self.storage_limit_bytes) * 100

    @property
    def queries_remaining_today(self) -> int:
        """Get remaining queries for today."""
        return max(0, self.daily_query_limit - self.queries_today)

    @property
    def members_remaining(self) -> int:
        """Get remaining member slots."""
        return max(0, self.max_members - self.members_count)

    def can_use_tokens(self, amount: int) -> bool:
        """Check if the requested token amount is available."""
        return self.tokens_remaining >= amount

    def can_add_document(self) -> bool:
        """Check if a document can be added."""
        return self.documents_remaining > 0

    def can_use_storage(self, bytes_amount: int) -> bool:
        """Check if the requested storage amount is available."""
        return self.storage_remaining_bytes >= bytes_amount

    def can_query(self) -> bool:
        """Check if a query can be executed."""
        return self.queries_remaining_today > 0

    def can_add_member(self) -> bool:
        """Check if a member can be added."""
        return self.members_remaining > 0

    def has_feature(self, feature: str) -> bool:
        """Check if a feature is enabled."""
        return self.features.get(feature, False)

    def consume_tokens(self, amount: int) -> None:
        """Consume tokens from the quota."""
        self.tokens_used_this_period += amount

    def release_tokens(self, amount: int) -> None:
        """Release tokens back to the quota."""
        self.tokens_used_this_period = max(0, self.tokens_used_this_period - amount)

    def increment_documents(self, amount: int = 1) -> None:
        """Increment document count."""
        self.documents_count += amount

    def decrement_documents(self, amount: int = 1) -> None:
        """Decrement document count."""
        self.documents_count = max(0, self.documents_count - amount)

    def consume_storage(self, bytes_amount: int) -> None:
        """Consume storage from the quota."""
        self.storage_used_bytes += bytes_amount

    def release_storage(self, bytes_amount: int) -> None:
        """Release storage back to the quota."""
        self.storage_used_bytes = max(0, self.storage_used_bytes - bytes_amount)

    def increment_queries(self) -> None:
        """Increment today's query count."""
        self.queries_today += 1

    def reset_daily_queries(self) -> None:
        """Reset daily query counter."""
        self.queries_today = 0
        self.queries_today_reset_at = datetime.utcnow()

    def reset_monthly_usage(self) -> None:
        """Reset monthly usage counters."""
        self.tokens_used_this_period = 0
        self.last_monthly_reset = datetime.utcnow()
        # Update period
        now = datetime.utcnow()
        self.period_start = now
        # Set period_end to first day of next month
        if now.month == 12:
            self.period_end = datetime(now.year + 1, 1, 1)
        else:
            self.period_end = datetime(now.year, now.month + 1, 1)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "org_id": self.org_id,
            "monthly_token_limit": self.monthly_token_limit,
            "tokens_used_this_period": self.tokens_used_this_period,
            "tokens_remaining": self.tokens_remaining,
            "tokens_percentage_used": self.tokens_percentage_used,
            "max_documents": self.max_documents,
            "documents_count": self.documents_count,
            "documents_remaining": self.documents_remaining,
            "documents_percentage_used": self.documents_percentage_used,
            "storage_limit_bytes": self.storage_limit_bytes,
            "storage_used_bytes": self.storage_used_bytes,
            "storage_remaining_bytes": self.storage_remaining_bytes,
            "storage_percentage_used": self.storage_percentage_used,
            "daily_query_limit": self.daily_query_limit,
            "queries_today": self.queries_today,
            "queries_remaining_today": self.queries_remaining_today,
            "max_members": self.max_members,
            "members_count": self.members_count,
            "members_remaining": self.members_remaining,
            "features": self.features,
            "period_start": self.period_start.isoformat() if self.period_start else None,
            "period_end": self.period_end.isoformat() if self.period_end else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    def __repr__(self) -> str:
        return f"<UsageQuota(id={self.id}, org_id={self.org_id}, tokens={self.tokens_used_this_period}/{self.monthly_token_limit})>"
