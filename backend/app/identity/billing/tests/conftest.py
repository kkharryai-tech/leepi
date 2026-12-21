"""
Pytest fixtures for the billing module tests.

Provides common fixtures for models, mocks, database setup, and Stripe mocking.
"""

import pytest
import os
import tempfile
from unittest.mock import AsyncMock, MagicMock
from datetime import datetime, timedelta
from uuid import uuid4
from typing import Dict, Any

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.platform.database.connection import Base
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
from app.identity.billing.repository import (
    SubscriptionRepository,
    PaymentRepository,
    InvoiceRepository,
    UsageQuotaRepository,
    StripeCustomerRepository,
    PaymentMethodRepository,
)
from app.identity.billing.quotas.manager import QuotaManager
from app.identity.billing.stripe.client import MockStripeClient


# ============== Database Fixtures ==============


@pytest.fixture(scope="function")
def db_engine():
    """Create test database engine with file-based SQLite."""
    fd, db_path = tempfile.mkstemp(suffix='.db')
    os.close(fd)

    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )

    # Import all models to ensure they're registered
    from app.identity.users.models import User  # noqa: F401
    from app.identity.tenants.models import Organization  # noqa: F401

    Base.metadata.create_all(engine)
    yield engine
    Base.metadata.drop_all(engine)
    engine.dispose()

    try:
        os.unlink(db_path)
    except OSError:
        pass


@pytest.fixture(scope="function")
def db_session(db_engine):
    """Create test database session."""
    SessionLocal = sessionmaker(bind=db_engine)
    session = SessionLocal()
    yield session
    session.close()


# ============== Mock Repository Fixtures ==============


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
def mock_quota_repo():
    """Create mocked usage quota repository."""
    return AsyncMock()


@pytest.fixture
def mock_customer_repo():
    """Create mocked Stripe customer repository."""
    return AsyncMock()


@pytest.fixture
def mock_payment_method_repo():
    """Create mocked payment method repository."""
    return AsyncMock()


@pytest.fixture
def mock_event_bus():
    """Create mocked event bus."""
    return MagicMock()


@pytest.fixture
def mock_stripe_client():
    """Create mocked Stripe client."""
    return MockStripeClient()


# ============== Service Fixtures ==============


@pytest.fixture
def quota_manager(mock_quota_repo, mock_event_bus):
    """Create QuotaManager with mocked dependencies."""
    return QuotaManager(
        quota_repo=mock_quota_repo,
        event_bus=mock_event_bus,
    )


@pytest.fixture
def billing_service(
    mock_subscription_repo,
    mock_payment_repo,
    mock_invoice_repo,
    mock_quota_repo,
    mock_customer_repo,
    mock_payment_method_repo,
    mock_event_bus,
    mock_stripe_client,
):
    """Create BillingService with mocked dependencies."""
    return BillingService(
        subscription_repo=mock_subscription_repo,
        payment_repo=mock_payment_repo,
        invoice_repo=mock_invoice_repo,
        quota_repo=mock_quota_repo,
        customer_repo=mock_customer_repo,
        payment_method_repo=mock_payment_method_repo,
        event_bus=mock_event_bus,
        stripe_client=mock_stripe_client,
    )


@pytest.fixture
def billing_service_with_db(db_session, mock_event_bus, mock_stripe_client):
    """Create BillingService with real database repositories."""
    return BillingService(
        subscription_repo=SubscriptionRepository(db_session),
        payment_repo=PaymentRepository(db_session),
        invoice_repo=InvoiceRepository(db_session),
        quota_repo=UsageQuotaRepository(db_session),
        customer_repo=StripeCustomerRepository(db_session),
        payment_method_repo=PaymentMethodRepository(db_session),
        event_bus=mock_event_bus,
        stripe_client=mock_stripe_client,
    )


# ============== ID Fixtures ==============


@pytest.fixture
def org_id() -> str:
    """Generate a sample organization ID."""
    return str(uuid4())


@pytest.fixture
def user_id() -> str:
    """Generate a sample user ID."""
    return str(uuid4())


@pytest.fixture
def subscription_id() -> str:
    """Generate a sample subscription ID."""
    return str(uuid4())


@pytest.fixture
def payment_id() -> str:
    """Generate a sample payment ID."""
    return str(uuid4())


@pytest.fixture
def invoice_id() -> str:
    """Generate a sample invoice ID."""
    return str(uuid4())


# ============== Model Fixtures ==============


@pytest.fixture
def sample_subscription(org_id: str) -> Subscription:
    """Create a sample subscription model."""
    now = datetime.utcnow()
    return Subscription(
        id=str(uuid4()),
        org_id=org_id,
        stripe_subscription_id="sub_test123",
        tier=SubscriptionTier.STARTER.value,
        status=SubscriptionStatus.ACTIVE.value,
        billing_interval="monthly",
        current_period_start=now,
        current_period_end=now + timedelta(days=30),
        trial_start=None,
        trial_end=None,
        cancel_at_period_end=False,
        canceled_at=None,
        ended_at=None,
        created_by_id=str(uuid4()),
        created_at=now,
        updated_at=now,
    )


@pytest.fixture
def sample_free_subscription(org_id: str) -> Subscription:
    """Create a sample free tier subscription."""
    now = datetime.utcnow()
    return Subscription(
        id=str(uuid4()),
        org_id=org_id,
        stripe_subscription_id=None,
        tier=SubscriptionTier.FREE.value,
        status=SubscriptionStatus.ACTIVE.value,
        billing_interval="monthly",
        current_period_start=now,
        current_period_end=now + timedelta(days=30),
        trial_start=None,
        trial_end=None,
        cancel_at_period_end=False,
        canceled_at=None,
        ended_at=None,
        created_by_id=str(uuid4()),
        created_at=now,
        updated_at=now,
    )


@pytest.fixture
def sample_trial_subscription(org_id: str) -> Subscription:
    """Create a sample subscription in trial."""
    now = datetime.utcnow()
    return Subscription(
        id=str(uuid4()),
        org_id=org_id,
        stripe_subscription_id="sub_trial123",
        tier=SubscriptionTier.PRO.value,
        status=SubscriptionStatus.TRIALING.value,
        billing_interval="monthly",
        current_period_start=now,
        current_period_end=now + timedelta(days=14),
        trial_start=now,
        trial_end=now + timedelta(days=14),
        cancel_at_period_end=False,
        canceled_at=None,
        ended_at=None,
        created_by_id=str(uuid4()),
        created_at=now,
        updated_at=now,
    )


@pytest.fixture
def sample_canceled_subscription(org_id: str) -> Subscription:
    """Create a sample canceled subscription."""
    now = datetime.utcnow()
    return Subscription(
        id=str(uuid4()),
        org_id=org_id,
        stripe_subscription_id="sub_canceled123",
        tier=SubscriptionTier.STARTER.value,
        status=SubscriptionStatus.CANCELED.value,
        billing_interval="monthly",
        current_period_start=now - timedelta(days=15),
        current_period_end=now + timedelta(days=15),
        trial_start=None,
        trial_end=None,
        cancel_at_period_end=True,
        canceled_at=now - timedelta(days=5),
        ended_at=None,
        created_by_id=str(uuid4()),
        created_at=now - timedelta(days=45),
        updated_at=now - timedelta(days=5),
    )


@pytest.fixture
def sample_past_due_subscription(org_id: str) -> Subscription:
    """Create a sample past due subscription."""
    now = datetime.utcnow()
    return Subscription(
        id=str(uuid4()),
        org_id=org_id,
        stripe_subscription_id="sub_pastdue123",
        tier=SubscriptionTier.STARTER.value,
        status=SubscriptionStatus.PAST_DUE.value,
        billing_interval="monthly",
        current_period_start=now - timedelta(days=35),
        current_period_end=now - timedelta(days=5),
        trial_start=None,
        trial_end=None,
        cancel_at_period_end=False,
        canceled_at=None,
        ended_at=None,
        created_by_id=str(uuid4()),
        created_at=now - timedelta(days=60),
        updated_at=now - timedelta(days=5),
    )


@pytest.fixture
def sample_stripe_customer(org_id: str) -> StripeCustomer:
    """Create a sample Stripe customer."""
    now = datetime.utcnow()
    return StripeCustomer(
        id=str(uuid4()),
        org_id=org_id,
        stripe_customer_id="cus_test123",
        email="billing@example.com",
        name="Test Organization",
        default_payment_method_id=None,
        metadata={},
        created_at=now,
        updated_at=now,
    )


@pytest.fixture
def sample_payment_method(org_id: str, sample_stripe_customer: StripeCustomer) -> PaymentMethod:
    """Create a sample payment method."""
    now = datetime.utcnow()
    return PaymentMethod(
        id=str(uuid4()),
        org_id=org_id,
        stripe_customer_id=sample_stripe_customer.id,
        stripe_payment_method_id="pm_test123",
        type="card",
        card_brand="visa",
        card_last4="4242",
        card_exp_month=12,
        card_exp_year=2025,
        is_default=True,
        created_at=now,
        updated_at=now,
    )


@pytest.fixture
def sample_payment(org_id: str, sample_subscription: Subscription) -> Payment:
    """Create a sample payment."""
    now = datetime.utcnow()
    return Payment(
        id=str(uuid4()),
        org_id=org_id,
        subscription_id=sample_subscription.id,
        stripe_payment_intent_id="pi_test123",
        stripe_charge_id="ch_test123",
        amount_cents=2900,
        currency="usd",
        status=PaymentStatus.SUCCEEDED.value,
        description="Subscription payment",
        metadata={},
        created_at=now,
        updated_at=now,
    )


@pytest.fixture
def sample_failed_payment(org_id: str, sample_subscription: Subscription) -> Payment:
    """Create a sample failed payment."""
    now = datetime.utcnow()
    return Payment(
        id=str(uuid4()),
        org_id=org_id,
        subscription_id=sample_subscription.id,
        stripe_payment_intent_id="pi_failed123",
        stripe_charge_id=None,
        amount_cents=2900,
        currency="usd",
        status=PaymentStatus.FAILED.value,
        failure_code="card_declined",
        failure_message="Your card was declined.",
        description="Subscription payment",
        metadata={},
        created_at=now,
        updated_at=now,
    )


@pytest.fixture
def sample_invoice(org_id: str, sample_subscription: Subscription) -> Invoice:
    """Create a sample invoice."""
    now = datetime.utcnow()
    return Invoice(
        id=str(uuid4()),
        org_id=org_id,
        subscription_id=sample_subscription.id,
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
        hosted_invoice_url="https://invoice.stripe.com/i/test123",
        invoice_pdf="https://invoice.stripe.com/pdf/test123",
        line_items=[
            {
                "description": "Starter Plan (Monthly)",
                "quantity": 1,
                "unit_amount_cents": 2900,
                "amount_cents": 2900,
            }
        ],
        metadata={},
        created_at=now - timedelta(days=30),
        updated_at=now - timedelta(days=25),
    )


@pytest.fixture
def sample_draft_invoice(org_id: str, sample_subscription: Subscription) -> Invoice:
    """Create a sample draft invoice."""
    now = datetime.utcnow()
    return Invoice(
        id=str(uuid4()),
        org_id=org_id,
        subscription_id=sample_subscription.id,
        stripe_invoice_id="in_draft123",
        number=None,
        status=InvoiceStatus.DRAFT.value,
        subtotal_cents=2900,
        tax_cents=0,
        total_cents=2900,
        currency="usd",
        period_start=now,
        period_end=now + timedelta(days=30),
        due_date=now + timedelta(days=5),
        paid_at=None,
        hosted_invoice_url=None,
        invoice_pdf=None,
        line_items=[
            {
                "description": "Starter Plan (Monthly)",
                "quantity": 1,
                "unit_amount_cents": 2900,
                "amount_cents": 2900,
            }
        ],
        metadata={},
        created_at=now,
        updated_at=now,
    )


@pytest.fixture
def sample_usage_quota(org_id: str) -> UsageQuota:
    """Create a sample usage quota for starter tier."""
    now = datetime.utcnow()
    return UsageQuota(
        id=str(uuid4()),
        org_id=org_id,
        tier=SubscriptionTier.STARTER.value,
        monthly_token_limit=1_000_000,
        monthly_tokens_used=250_000,
        max_documents=500,
        current_documents=125,
        storage_limit_bytes=5 * 1024 * 1024 * 1024,  # 5 GB
        storage_used_bytes=1 * 1024 * 1024 * 1024,  # 1 GB
        daily_query_limit=500,
        daily_queries_used=100,
        max_members=5,
        current_members=2,
        period_start=now.replace(day=1),
        period_end=(now.replace(day=1) + timedelta(days=32)).replace(day=1),
        last_reset_at=now.replace(day=1),
        created_at=now - timedelta(days=15),
        updated_at=now,
    )


@pytest.fixture
def sample_exhausted_quota(org_id: str) -> UsageQuota:
    """Create a sample quota that is nearly exhausted."""
    now = datetime.utcnow()
    return UsageQuota(
        id=str(uuid4()),
        org_id=org_id,
        tier=SubscriptionTier.FREE.value,
        monthly_token_limit=100_000,
        monthly_tokens_used=95_000,  # 95% used
        max_documents=50,
        current_documents=49,
        storage_limit_bytes=100 * 1024 * 1024,  # 100 MB
        storage_used_bytes=95 * 1024 * 1024,  # 95 MB used
        daily_query_limit=50,
        daily_queries_used=48,
        max_members=1,
        current_members=1,
        period_start=now.replace(day=1),
        period_end=(now.replace(day=1) + timedelta(days=32)).replace(day=1),
        last_reset_at=now.replace(day=1),
        created_at=now - timedelta(days=15),
        updated_at=now,
    )


@pytest.fixture
def sample_exceeded_quota(org_id: str) -> UsageQuota:
    """Create a sample quota that has exceeded limits."""
    now = datetime.utcnow()
    return UsageQuota(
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
        daily_queries_used=50,  # At limit
        max_members=1,
        current_members=1,
        period_start=now.replace(day=1),
        period_end=(now.replace(day=1) + timedelta(days=32)).replace(day=1),
        last_reset_at=now.replace(day=1),
        created_at=now - timedelta(days=15),
        updated_at=now,
    )


# ============== Schema Fixtures ==============


@pytest.fixture
def subscription_create_request() -> SubscriptionCreate:
    """Create a sample subscription create request."""
    return SubscriptionCreate(
        tier=SubscriptionTier.STARTER,
        billing_interval=BillingInterval.MONTHLY,
        payment_method_id="pm_test123",
    )


@pytest.fixture
def subscription_create_with_trial() -> SubscriptionCreate:
    """Create a sample subscription create request with trial."""
    return SubscriptionCreate(
        tier=SubscriptionTier.PRO,
        billing_interval=BillingInterval.MONTHLY,
        payment_method_id="pm_test123",
        trial_days=14,
    )


@pytest.fixture
def tier_upgrade_request() -> TierChangeRequest:
    """Create a sample tier upgrade request."""
    return TierChangeRequest(
        new_tier=SubscriptionTier.PRO,
        prorate=True,
    )


@pytest.fixture
def tier_downgrade_request() -> TierChangeRequest:
    """Create a sample tier downgrade request."""
    return TierChangeRequest(
        new_tier=SubscriptionTier.STARTER,
        prorate=False,
    )


@pytest.fixture
def subscription_cancel_request() -> SubscriptionCancelRequest:
    """Create a sample subscription cancel request."""
    return SubscriptionCancelRequest(
        reason="Too expensive",
        feedback="Great product, but need to reduce costs",
        immediate=False,
    )


@pytest.fixture
def quota_check_request() -> QuotaCheckRequest:
    """Create a sample quota check request."""
    return QuotaCheckRequest(
        quota_type=QuotaType.TOKENS,
        requested_amount=10000,
    )


@pytest.fixture
def checkout_session_request() -> CreateCheckoutSessionRequest:
    """Create a sample checkout session request."""
    return CreateCheckoutSessionRequest(
        tier=SubscriptionTier.STARTER,
        billing_interval=BillingInterval.MONTHLY,
        success_url="https://app.example.com/billing/success",
        cancel_url="https://app.example.com/billing/cancel",
    )


@pytest.fixture
def portal_session_request() -> CreatePortalSessionRequest:
    """Create a sample portal session request."""
    return CreatePortalSessionRequest(
        return_url="https://app.example.com/settings/billing",
    )


@pytest.fixture
def payment_method_create_request() -> PaymentMethodCreate:
    """Create a sample payment method create request."""
    return PaymentMethodCreate(
        stripe_payment_method_id="pm_new123",
        set_as_default=True,
    )


@pytest.fixture
def pagination_params() -> PaginationParams:
    """Create sample pagination params."""
    return PaginationParams(page=1, page_size=20)


# ============== Stripe Mock Data ==============


@pytest.fixture
def stripe_subscription_data() -> Dict[str, Any]:
    """Create sample Stripe subscription data."""
    now = int(datetime.utcnow().timestamp())
    return {
        "id": "sub_test123",
        "customer": "cus_test123",
        "status": "active",
        "items": {
            "data": [
                {
                    "id": "si_test123",
                    "price": {
                        "id": "price_starter_monthly",
                        "product": "prod_starter",
                        "unit_amount": 2900,
                        "currency": "usd",
                        "recurring": {"interval": "month"},
                    },
                }
            ]
        },
        "current_period_start": now,
        "current_period_end": now + 30 * 24 * 60 * 60,
        "trial_start": None,
        "trial_end": None,
        "cancel_at_period_end": False,
        "canceled_at": None,
        "ended_at": None,
        "metadata": {},
    }


@pytest.fixture
def stripe_customer_data() -> Dict[str, Any]:
    """Create sample Stripe customer data."""
    return {
        "id": "cus_test123",
        "email": "billing@example.com",
        "name": "Test Organization",
        "metadata": {},
        "invoice_settings": {
            "default_payment_method": "pm_test123",
        },
    }


@pytest.fixture
def stripe_payment_method_data() -> Dict[str, Any]:
    """Create sample Stripe payment method data."""
    return {
        "id": "pm_test123",
        "type": "card",
        "card": {
            "brand": "visa",
            "last4": "4242",
            "exp_month": 12,
            "exp_year": 2025,
        },
    }


@pytest.fixture
def stripe_invoice_data() -> Dict[str, Any]:
    """Create sample Stripe invoice data."""
    now = int(datetime.utcnow().timestamp())
    return {
        "id": "in_test123",
        "subscription": "sub_test123",
        "customer": "cus_test123",
        "number": "INV-0001",
        "status": "paid",
        "subtotal": 2900,
        "tax": 0,
        "total": 2900,
        "currency": "usd",
        "period_start": now - 30 * 24 * 60 * 60,
        "period_end": now,
        "due_date": now - 25 * 24 * 60 * 60,
        "status_transitions": {
            "paid_at": now - 25 * 24 * 60 * 60,
        },
        "hosted_invoice_url": "https://invoice.stripe.com/i/test123",
        "invoice_pdf": "https://invoice.stripe.com/pdf/test123",
        "lines": {
            "data": [
                {
                    "description": "Starter Plan (Monthly)",
                    "quantity": 1,
                    "price": {"unit_amount": 2900},
                    "amount": 2900,
                }
            ]
        },
        "metadata": {},
    }


@pytest.fixture
def stripe_payment_intent_data() -> Dict[str, Any]:
    """Create sample Stripe payment intent data."""
    return {
        "id": "pi_test123",
        "status": "succeeded",
        "amount": 2900,
        "currency": "usd",
        "customer": "cus_test123",
        "payment_method": "pm_test123",
        "metadata": {},
        "latest_charge": "ch_test123",
    }


@pytest.fixture
def stripe_checkout_session_data() -> Dict[str, Any]:
    """Create sample Stripe checkout session data."""
    return {
        "id": "cs_test123",
        "url": "https://checkout.stripe.com/c/pay/cs_test123",
        "customer": "cus_test123",
        "subscription": "sub_test123",
        "payment_status": "unpaid",
        "status": "open",
    }


@pytest.fixture
def stripe_portal_session_data() -> Dict[str, Any]:
    """Create sample Stripe portal session data."""
    return {
        "id": "bps_test123",
        "url": "https://billing.stripe.com/p/session/test123",
        "customer": "cus_test123",
    }


# ============== Webhook Event Fixtures ==============


@pytest.fixture
def stripe_webhook_subscription_created() -> Dict[str, Any]:
    """Create sample webhook event for subscription.created."""
    return {
        "id": "evt_test123",
        "type": "customer.subscription.created",
        "data": {
            "object": {
                "id": "sub_new123",
                "customer": "cus_test123",
                "status": "active",
                "items": {"data": []},
                "current_period_start": int(datetime.utcnow().timestamp()),
                "current_period_end": int((datetime.utcnow() + timedelta(days=30)).timestamp()),
                "metadata": {"org_id": str(uuid4())},
            }
        },
    }


@pytest.fixture
def stripe_webhook_payment_succeeded() -> Dict[str, Any]:
    """Create sample webhook event for invoice.payment_succeeded."""
    return {
        "id": "evt_test456",
        "type": "invoice.payment_succeeded",
        "data": {
            "object": {
                "id": "in_test123",
                "subscription": "sub_test123",
                "customer": "cus_test123",
                "total": 2900,
                "currency": "usd",
                "status": "paid",
            }
        },
    }


@pytest.fixture
def stripe_webhook_payment_failed() -> Dict[str, Any]:
    """Create sample webhook event for invoice.payment_failed."""
    return {
        "id": "evt_test789",
        "type": "invoice.payment_failed",
        "data": {
            "object": {
                "id": "in_failed123",
                "subscription": "sub_test123",
                "customer": "cus_test123",
                "total": 2900,
                "currency": "usd",
                "status": "open",
                "attempt_count": 1,
            }
        },
    }


@pytest.fixture
def stripe_webhook_subscription_updated() -> Dict[str, Any]:
    """Create sample webhook event for subscription.updated."""
    return {
        "id": "evt_update123",
        "type": "customer.subscription.updated",
        "data": {
            "object": {
                "id": "sub_test123",
                "customer": "cus_test123",
                "status": "active",
                "cancel_at_period_end": True,
                "items": {"data": []},
                "metadata": {},
            },
            "previous_attributes": {
                "cancel_at_period_end": False,
            },
        },
    }


@pytest.fixture
def stripe_webhook_subscription_deleted() -> Dict[str, Any]:
    """Create sample webhook event for subscription.deleted."""
    return {
        "id": "evt_delete123",
        "type": "customer.subscription.deleted",
        "data": {
            "object": {
                "id": "sub_test123",
                "customer": "cus_test123",
                "status": "canceled",
                "items": {"data": []},
                "metadata": {},
            }
        },
    }
