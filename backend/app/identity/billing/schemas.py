"""
Pydantic schemas for the billing module.

Defines request and response schemas for subscriptions, payments,
invoices, quotas, and Stripe integration.
"""

from datetime import datetime
from typing import Optional, Dict, Any, List
from enum import Enum

from pydantic import BaseModel, Field, field_validator, ConfigDict

from app.identity.tenants.models import SubscriptionTier
from app.identity.billing.models import (
    SubscriptionStatus,
    PaymentStatus,
    InvoiceStatus,
)


# === Enums for API ===

class Granularity(str, Enum):
    """Time granularity for analytics."""
    HOURLY = "hourly"
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"


class BillingInterval(str, Enum):
    """Billing interval options."""
    MONTHLY = "monthly"
    YEARLY = "yearly"


class QuotaType(str, Enum):
    """Types of quotas that can be checked."""
    TOKENS = "tokens"
    DOCUMENTS = "documents"
    STORAGE = "storage"
    QUERIES = "queries"
    MEMBERS = "members"


class ExportFormat(str, Enum):
    """Export format options."""
    CSV = "csv"
    JSON = "json"
    PDF = "pdf"


# === Subscription Schemas ===

class SubscriptionCreate(BaseModel):
    """Schema for creating a subscription."""
    tier: SubscriptionTier = Field(default=SubscriptionTier.FREE)
    billing_interval: BillingInterval = Field(default=BillingInterval.MONTHLY)
    trial_days: Optional[int] = Field(default=None, ge=0, le=90)

    model_config = ConfigDict(use_enum_values=True)


class SubscriptionUpdate(BaseModel):
    """Schema for updating a subscription."""
    tier: Optional[SubscriptionTier] = None
    billing_interval: Optional[BillingInterval] = None
    cancel_at_period_end: Optional[bool] = None

    model_config = ConfigDict(use_enum_values=True)


class TierChangeRequest(BaseModel):
    """Schema for upgrading or downgrading subscription."""
    new_tier: SubscriptionTier
    billing_interval: Optional[BillingInterval] = None
    prorate: bool = Field(default=True, description="Whether to prorate the change")

    model_config = ConfigDict(use_enum_values=True)


class SubscriptionResponse(BaseModel):
    """Response schema for subscription."""
    id: str
    org_id: str
    tier: str
    status: str
    stripe_subscription_id: Optional[str] = None
    billing_period_start: Optional[datetime] = None
    billing_period_end: Optional[datetime] = None
    billing_interval: str
    trial_start: Optional[datetime] = None
    trial_end: Optional[datetime] = None
    cancel_at_period_end: bool
    canceled_at: Optional[datetime] = None
    is_active: bool
    is_trialing: bool
    days_until_trial_end: Optional[int] = None
    created_at: datetime
    updated_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class SubscriptionCancelRequest(BaseModel):
    """Schema for canceling a subscription."""
    reason: Optional[str] = Field(default=None, max_length=500)
    immediate: bool = Field(default=False, description="Cancel immediately vs at period end")
    feedback: Optional[str] = Field(default=None, max_length=1000)


# === Payment Schemas ===

class PaymentResponse(BaseModel):
    """Response schema for payment."""
    id: str
    subscription_id: str
    org_id: str
    stripe_payment_intent_id: Optional[str] = None
    stripe_charge_id: Optional[str] = None
    amount_cents: int
    amount_dollars: float
    currency: str
    status: str
    description: Optional[str] = None
    failure_code: Optional[str] = None
    failure_message: Optional[str] = None
    refunded_amount_cents: int
    net_amount_cents: int
    is_successful: bool
    created_at: datetime
    updated_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class PaymentListResponse(BaseModel):
    """Response schema for list of payments."""
    payments: List[PaymentResponse]
    total: int
    page: int = 1
    page_size: int = 20


# === Invoice Schemas ===

class InvoiceLineItem(BaseModel):
    """Schema for invoice line item."""
    description: str
    quantity: int = 1
    unit_amount_cents: int
    total_cents: int
    period_start: Optional[datetime] = None
    period_end: Optional[datetime] = None


class InvoiceResponse(BaseModel):
    """Response schema for invoice."""
    id: str
    subscription_id: str
    org_id: str
    stripe_invoice_id: Optional[str] = None
    invoice_number: Optional[str] = None
    subtotal_cents: int
    tax_cents: int
    discount_cents: int
    total_cents: int
    total_dollars: float
    amount_paid_cents: int
    amount_due_cents: int
    amount_due_dollars: float
    currency: str
    status: str
    period_start: Optional[datetime] = None
    period_end: Optional[datetime] = None
    due_date: Optional[datetime] = None
    paid_at: Optional[datetime] = None
    invoice_pdf_url: Optional[str] = None
    hosted_invoice_url: Optional[str] = None
    line_items: List[Dict[str, Any]]
    is_paid: bool
    is_overdue: bool
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class InvoiceListResponse(BaseModel):
    """Response schema for list of invoices."""
    invoices: List[InvoiceResponse]
    total: int
    page: int = 1
    page_size: int = 20


# === Usage Quota Schemas ===

class UsageQuotaResponse(BaseModel):
    """Response schema for usage quota."""
    id: str
    org_id: str

    # Token quotas
    monthly_token_limit: int
    tokens_used_this_period: int
    tokens_remaining: int
    tokens_percentage_used: float

    # Document quotas
    max_documents: int
    documents_count: int
    documents_remaining: int
    documents_percentage_used: float

    # Storage quotas
    storage_limit_bytes: int
    storage_used_bytes: int
    storage_remaining_bytes: int
    storage_percentage_used: float

    # Query quotas
    daily_query_limit: int
    queries_today: int
    queries_remaining_today: int

    # Member quotas
    max_members: int
    members_count: int
    members_remaining: int

    # Features
    features: Dict[str, bool]

    # Period
    period_start: datetime
    period_end: datetime
    created_at: datetime
    updated_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class QuotaCheckRequest(BaseModel):
    """Schema for checking quota availability."""
    quota_type: QuotaType
    requested_amount: int = Field(default=1, ge=1, description="Amount to check")

    model_config = ConfigDict(use_enum_values=True)


class QuotaCheckResponse(BaseModel):
    """Response schema for quota check."""
    allowed: bool
    quota_type: Optional[str] = Field(default=None)
    current_usage: int
    limit: int
    requested_amount: int = Field(default=0)
    remaining: int
    percentage_used: float = Field(default=0.0)
    reason: Optional[str] = Field(default=None)
    message: Optional[str] = Field(default=None)  # Alias for backwards compatibility


class QuotaConsumeRequest(BaseModel):
    """Schema for consuming quota."""
    quota_type: QuotaType
    amount: int = Field(default=1, ge=1)

    model_config = ConfigDict(use_enum_values=True)


# === Stripe Integration Schemas ===

class CreateCheckoutSessionRequest(BaseModel):
    """Schema for creating a Stripe checkout session."""
    tier: SubscriptionTier
    billing_interval: BillingInterval = Field(default=BillingInterval.MONTHLY)
    success_url: str = Field(..., min_length=1)
    cancel_url: str = Field(..., min_length=1)

    model_config = ConfigDict(use_enum_values=True)

    @field_validator("success_url", "cancel_url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        """Validate that URLs are properly formatted."""
        if not v.startswith(("http://", "https://")):
            raise ValueError("URL must start with http:// or https://")
        return v


class CreateCheckoutSessionResponse(BaseModel):
    """Response schema for checkout session creation."""
    session_id: str
    url: str


class CreatePortalSessionRequest(BaseModel):
    """Schema for creating a Stripe customer portal session."""
    return_url: str = Field(..., min_length=1)

    @field_validator("return_url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        """Validate that URL is properly formatted."""
        if not v.startswith(("http://", "https://")):
            raise ValueError("URL must start with http:// or https://")
        return v


class CreatePortalSessionResponse(BaseModel):
    """Response schema for portal session creation."""
    url: str


class PaymentMethodCreate(BaseModel):
    """Schema for adding a payment method."""
    stripe_payment_method_id: str = Field(..., min_length=1)
    set_as_default: bool = Field(default=False)


class PaymentMethodResponse(BaseModel):
    """Response schema for payment method."""
    id: str
    customer_id: str
    stripe_payment_method_id: str
    type: str
    card_brand: Optional[str] = None
    card_last4: Optional[str] = None
    card_exp_month: Optional[int] = None
    card_exp_year: Optional[int] = None
    is_default: bool
    is_expired: bool
    display_name: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class PaymentMethodListResponse(BaseModel):
    """Response schema for list of payment methods."""
    payment_methods: List[PaymentMethodResponse]
    default_id: Optional[str] = None


# === Pricing Schemas ===

class TierFeatures(BaseModel):
    """Features available in a tier."""
    api_access: bool = False
    priority_support: bool = False
    custom_models: bool = False
    sso: bool = False
    audit_logs: bool = False
    advanced_analytics: bool = False
    custom_branding: bool = False
    dedicated_support: bool = False


class TierQuotas(BaseModel):
    """Quotas for a tier."""
    monthly_tokens: int
    max_documents: int
    storage_gb: float
    daily_queries: int
    max_members: int


class PricingTier(BaseModel):
    """Pricing information for a tier."""
    tier: str
    name: str
    description: str
    price_monthly_cents: int
    price_yearly_cents: int
    price_monthly_dollars: float
    price_yearly_dollars: float
    yearly_savings_percent: float
    features: TierFeatures
    quotas: TierQuotas
    is_popular: bool = False


class PricingResponse(BaseModel):
    """Response schema for pricing information."""
    tiers: List[PricingTier]
    currency: str = "usd"
    trial_days: int = 14


# === Billing Summary Schemas ===

class BillingSummary(BaseModel):
    """Summary of billing information for an organization."""
    subscription: SubscriptionResponse
    usage_quota: UsageQuotaResponse
    current_period_cost_cents: int
    projected_cost_cents: int
    payment_methods_count: int
    has_valid_payment_method: bool
    next_invoice_date: Optional[datetime] = None
    next_invoice_amount_cents: Optional[int] = None


class UsageAlertConfig(BaseModel):
    """Configuration for usage alerts."""
    tokens_warning_percent: int = Field(default=80, ge=0, le=100)
    tokens_critical_percent: int = Field(default=95, ge=0, le=100)
    storage_warning_percent: int = Field(default=80, ge=0, le=100)
    storage_critical_percent: int = Field(default=95, ge=0, le=100)
    notify_on_quota_exceeded: bool = True
    notify_on_payment_failed: bool = True


class UsageAlert(BaseModel):
    """Usage alert notification."""
    alert_type: str  # "warning", "critical", "exceeded"
    quota_type: str
    current_usage: int
    limit: int
    percentage_used: float
    message: str
    created_at: datetime


# === Webhook Schemas ===

class StripeWebhookPayload(BaseModel):
    """Schema for Stripe webhook payload (for documentation)."""
    id: str
    object: str
    api_version: Optional[str] = None
    created: int
    data: Dict[str, Any]
    livemode: bool
    pending_webhooks: int
    request: Optional[Dict[str, Any]] = None
    type: str


# === Pagination Schemas ===

class PaginationParams(BaseModel):
    """Pagination parameters."""
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=20, ge=1, le=100)

    @property
    def offset(self) -> int:
        """Calculate offset for database query."""
        return (self.page - 1) * self.page_size

    @property
    def limit(self) -> int:
        """Get limit for database query."""
        return self.page_size
