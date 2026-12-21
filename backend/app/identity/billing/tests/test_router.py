"""
Tests for billing API router.

Tests REST API endpoints, request validation, and response formats.
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient
from fastapi import FastAPI

from app.identity.tenants.models import SubscriptionTier
from app.identity.billing.models import (
    Subscription,
    SubscriptionStatus,
    Payment,
    PaymentStatus,
    Invoice,
    InvoiceStatus,
    UsageQuota,
    PaymentMethod,
)
from app.identity.billing.schemas import (
    QuotaCheckResponse,
    CreateCheckoutSessionResponse,
    CreatePortalSessionResponse,
    PricingResponse,
    PricingTier,
)
from app.identity.billing.router import router
from app.identity.billing.service import BillingService


@pytest.fixture
def mock_billing_service():
    """Create mocked billing service."""
    return AsyncMock(spec=BillingService)


@pytest.fixture
def app(mock_billing_service):
    """Create test FastAPI app with mocked dependencies."""
    app = FastAPI()
    app.include_router(router)

    # Override dependency
    from app.identity.billing.dependencies import get_billing_service

    app.dependency_overrides[get_billing_service] = lambda: mock_billing_service

    return app


@pytest.fixture
def client(app):
    """Create test client."""
    return TestClient(app)


class TestSubscriptionEndpoints:
    """Tests for subscription endpoints."""

    def test_get_subscription(self, client, mock_billing_service, org_id: str):
        """Test getting current subscription."""
        now = datetime.utcnow()
        mock_billing_service.get_subscription.return_value = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.STARTER.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            created_by_id=str(uuid4()),
            created_at=now,
            updated_at=now,
        )

        response = client.get(f"/api/v1/billing/subscription?org_id={org_id}")

        assert response.status_code == 200
        data = response.json()
        assert data["tier"] == SubscriptionTier.STARTER.value
        assert data["status"] == "active"

    def test_get_subscription_not_found(self, client, mock_billing_service, org_id: str):
        """Test getting non-existent subscription."""
        mock_billing_service.get_subscription.return_value = None

        response = client.get(f"/api/v1/billing/subscription?org_id={org_id}")

        assert response.status_code == 404

    def test_create_subscription(self, client, mock_billing_service, org_id: str, user_id: str):
        """Test creating a subscription."""
        now = datetime.utcnow()
        mock_billing_service.create_subscription.return_value = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.STARTER.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            created_by_id=user_id,
            created_at=now,
            updated_at=now,
        )

        response = client.post(
            f"/api/v1/billing/subscription?org_id={org_id}&user_id={user_id}",
            json={
                "tier": "starter",
                "billing_interval": "monthly",
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["tier"] == SubscriptionTier.STARTER.value

    def test_upgrade_subscription(self, client, mock_billing_service, org_id: str, user_id: str):
        """Test upgrading subscription."""
        now = datetime.utcnow()
        # Mock current subscription
        mock_billing_service.get_subscription.return_value = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.STARTER.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            created_by_id=user_id,
            created_at=now,
            updated_at=now,
        )
        mock_billing_service.change_tier.return_value = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.PRO.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            created_by_id=user_id,
            created_at=now,
            updated_at=now,
        )

        response = client.post(
            f"/api/v1/billing/subscription/upgrade?org_id={org_id}&user_id={user_id}",
            json={
                "new_tier": "pro",
                "prorate": True,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["tier"] == SubscriptionTier.PRO.value

    def test_upgrade_invalid_tier_order(self, client, mock_billing_service, org_id: str, user_id: str):
        """Test upgrade with invalid tier order (downgrade attempt)."""
        now = datetime.utcnow()
        mock_billing_service.get_subscription.return_value = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.PRO.value,  # Already on PRO
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            created_by_id=user_id,
            created_at=now,
            updated_at=now,
        )

        response = client.post(
            f"/api/v1/billing/subscription/upgrade?org_id={org_id}&user_id={user_id}",
            json={
                "new_tier": "starter",  # Lower tier
                "prorate": True,
            },
        )

        assert response.status_code == 400

    def test_downgrade_subscription(self, client, mock_billing_service, org_id: str, user_id: str):
        """Test downgrading subscription."""
        now = datetime.utcnow()
        mock_billing_service.get_subscription.return_value = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.PRO.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            created_by_id=user_id,
            created_at=now,
            updated_at=now,
        )
        mock_billing_service.change_tier.return_value = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.STARTER.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            created_by_id=user_id,
            created_at=now,
            updated_at=now,
        )

        response = client.post(
            f"/api/v1/billing/subscription/downgrade?org_id={org_id}&user_id={user_id}",
            json={
                "new_tier": "starter",
                "prorate": False,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["tier"] == SubscriptionTier.STARTER.value

    def test_cancel_subscription(self, client, mock_billing_service, org_id: str, user_id: str):
        """Test canceling subscription."""
        now = datetime.utcnow()
        mock_billing_service.cancel_subscription.return_value = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.STARTER.value,
            status=SubscriptionStatus.CANCELED.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            cancel_at_period_end=True,
            canceled_at=now,
            created_by_id=user_id,
            created_at=now,
            updated_at=now,
        )

        response = client.post(
            f"/api/v1/billing/subscription/cancel?org_id={org_id}&user_id={user_id}",
            json={
                "reason": "Too expensive",
                "immediate": False,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "canceled"
        assert data["cancel_at_period_end"] is True

    def test_reactivate_subscription(self, client, mock_billing_service, org_id: str, user_id: str):
        """Test reactivating subscription."""
        now = datetime.utcnow()
        mock_billing_service.reactivate_subscription.return_value = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.STARTER.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            cancel_at_period_end=False,
            canceled_at=None,
            created_by_id=user_id,
            created_at=now,
            updated_at=now,
        )

        response = client.post(
            f"/api/v1/billing/subscription/reactivate?org_id={org_id}&user_id={user_id}",
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "active"


class TestCheckoutEndpoints:
    """Tests for checkout and portal endpoints."""

    def test_create_checkout_session(self, client, mock_billing_service, org_id: str, user_id: str):
        """Test creating checkout session."""
        mock_billing_service.create_checkout_session.return_value = CreateCheckoutSessionResponse(
            session_id="cs_test123",
            url="https://checkout.stripe.com/c/pay/cs_test123",
        )

        response = client.post(
            f"/api/v1/billing/checkout/session?org_id={org_id}&user_id={user_id}",
            json={
                "tier": "starter",
                "billing_interval": "monthly",
                "success_url": "https://app.example.com/success",
                "cancel_url": "https://app.example.com/cancel",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["session_id"] == "cs_test123"
        assert "checkout.stripe.com" in data["url"]

    def test_create_portal_session(self, client, mock_billing_service, org_id: str):
        """Test creating portal session."""
        mock_billing_service.create_portal_session.return_value = CreatePortalSessionResponse(
            url="https://billing.stripe.com/p/session/test123",
        )

        response = client.post(
            f"/api/v1/billing/portal/session?org_id={org_id}",
            json={
                "return_url": "https://app.example.com/settings",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert "billing.stripe.com" in data["url"]


class TestPaymentMethodEndpoints:
    """Tests for payment method endpoints."""

    def test_list_payment_methods(self, client, mock_billing_service, org_id: str):
        """Test listing payment methods."""
        now = datetime.utcnow()
        mock_billing_service.list_payment_methods.return_value = [
            PaymentMethod(
                id=str(uuid4()),
                org_id=org_id,
                stripe_customer_id=str(uuid4()),
                stripe_payment_method_id="pm_test123",
                type="card",
                card_brand="visa",
                card_last4="4242",
                card_exp_month=12,
                card_exp_year=2025,
                is_default=True,
                created_at=now,
                updated_at=now,
            ),
        ]

        response = client.get(f"/api/v1/billing/payment-methods?org_id={org_id}")

        assert response.status_code == 200
        data = response.json()
        assert len(data["payment_methods"]) == 1
        assert data["payment_methods"][0]["card_brand"] == "visa"

    def test_add_payment_method(self, client, mock_billing_service, org_id: str, user_id: str):
        """Test adding payment method."""
        now = datetime.utcnow()
        mock_billing_service.add_payment_method.return_value = PaymentMethod(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id=str(uuid4()),
            stripe_payment_method_id="pm_new123",
            type="card",
            card_brand="mastercard",
            card_last4="5555",
            card_exp_month=6,
            card_exp_year=2026,
            is_default=True,
            created_at=now,
            updated_at=now,
        )

        response = client.post(
            f"/api/v1/billing/payment-methods?org_id={org_id}&user_id={user_id}",
            json={
                "stripe_payment_method_id": "pm_new123",
                "set_as_default": True,
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["card_brand"] == "mastercard"

    def test_remove_payment_method(self, client, mock_billing_service, org_id: str, user_id: str):
        """Test removing payment method."""
        pm_id = str(uuid4())
        mock_billing_service.remove_payment_method.return_value = None

        response = client.delete(
            f"/api/v1/billing/payment-methods/{pm_id}?org_id={org_id}&user_id={user_id}",
        )

        assert response.status_code == 204

    def test_set_default_payment_method(self, client, mock_billing_service, org_id: str, user_id: str):
        """Test setting default payment method."""
        pm_id = str(uuid4())
        mock_billing_service.set_default_payment_method.return_value = None

        response = client.post(
            f"/api/v1/billing/payment-methods/{pm_id}/default?org_id={org_id}&user_id={user_id}",
        )

        assert response.status_code == 204


class TestInvoiceEndpoints:
    """Tests for invoice endpoints."""

    def test_list_invoices(self, client, mock_billing_service, org_id: str):
        """Test listing invoices."""
        now = datetime.utcnow()
        mock_billing_service.list_invoices.return_value = (
            [
                Invoice(
                    id=str(uuid4()),
                    org_id=org_id,
                    subscription_id=str(uuid4()),
                    stripe_invoice_id="in_test123",
                    number="INV-0001",
                    status=InvoiceStatus.PAID.value,
                    subtotal_cents=2900,
                    tax_cents=0,
                    total_cents=2900,
                    currency="usd",
                    period_start=now - timedelta(days=30),
                    period_end=now,
                    created_at=now,
                    updated_at=now,
                ),
            ],
            1,
        )

        response = client.get(f"/api/v1/billing/invoices?org_id={org_id}")

        assert response.status_code == 200
        data = response.json()
        assert len(data["invoices"]) == 1
        assert data["total"] == 1

    def test_get_invoice(self, client, mock_billing_service, org_id: str):
        """Test getting single invoice."""
        now = datetime.utcnow()
        invoice_id = str(uuid4())
        mock_billing_service.get_invoice.return_value = Invoice(
            id=invoice_id,
            org_id=org_id,
            subscription_id=str(uuid4()),
            stripe_invoice_id="in_test123",
            number="INV-0001",
            status=InvoiceStatus.PAID.value,
            subtotal_cents=2900,
            tax_cents=0,
            total_cents=2900,
            currency="usd",
            period_start=now - timedelta(days=30),
            period_end=now,
            created_at=now,
            updated_at=now,
        )

        response = client.get(f"/api/v1/billing/invoices/{invoice_id}?org_id={org_id}")

        assert response.status_code == 200
        data = response.json()
        assert data["number"] == "INV-0001"

    def test_get_invoice_not_found(self, client, mock_billing_service, org_id: str):
        """Test getting non-existent invoice."""
        invoice_id = str(uuid4())
        mock_billing_service.get_invoice.return_value = None

        response = client.get(f"/api/v1/billing/invoices/{invoice_id}?org_id={org_id}")

        assert response.status_code == 404


class TestPaymentEndpoints:
    """Tests for payment endpoints."""

    def test_list_payments(self, client, mock_billing_service, org_id: str):
        """Test listing payments."""
        now = datetime.utcnow()
        mock_billing_service.list_payments.return_value = (
            [
                Payment(
                    id=str(uuid4()),
                    org_id=org_id,
                    subscription_id=str(uuid4()),
                    stripe_payment_intent_id="pi_test123",
                    stripe_charge_id="ch_test123",
                    amount_cents=2900,
                    currency="usd",
                    status=PaymentStatus.SUCCEEDED.value,
                    created_at=now,
                    updated_at=now,
                ),
            ],
            1,
        )

        response = client.get(f"/api/v1/billing/payments?org_id={org_id}")

        assert response.status_code == 200
        data = response.json()
        assert len(data["payments"]) == 1
        assert data["total"] == 1


class TestQuotaEndpoints:
    """Tests for quota endpoints."""

    def test_get_usage_quota(self, client, mock_billing_service, org_id: str):
        """Test getting usage quota."""
        now = datetime.utcnow()
        mock_billing_service.get_usage_quota.return_value = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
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
            created_at=now,
            updated_at=now,
        )

        response = client.get(f"/api/v1/billing/quota?org_id={org_id}")

        assert response.status_code == 200
        data = response.json()
        assert data["monthly_token_limit"] == 1_000_000
        assert data["monthly_tokens_used"] == 250_000

    def test_get_usage_quota_not_found(self, client, mock_billing_service, org_id: str):
        """Test getting non-existent quota."""
        mock_billing_service.get_usage_quota.return_value = None

        response = client.get(f"/api/v1/billing/quota?org_id={org_id}")

        assert response.status_code == 404

    def test_check_quota_allowed(self, client, mock_billing_service, org_id: str):
        """Test quota check when allowed."""
        mock_billing_service.check_quota.return_value = QuotaCheckResponse(
            allowed=True,
            current_usage=50000,
            limit=1000000,
            requested_amount=10000,
            remaining=940000,
        )

        response = client.post(
            f"/api/v1/billing/quota/check?org_id={org_id}",
            json={
                "quota_type": "tokens",
                "requested_amount": 10000,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["allowed"] is True

    def test_check_quota_denied(self, client, mock_billing_service, org_id: str):
        """Test quota check when denied."""
        mock_billing_service.check_quota.return_value = QuotaCheckResponse(
            allowed=False,
            current_usage=95000,
            limit=100000,
            requested_amount=10000,
            remaining=5000,
            reason="Requested amount exceeds remaining quota",
        )

        response = client.post(
            f"/api/v1/billing/quota/check?org_id={org_id}",
            json={
                "quota_type": "tokens",
                "requested_amount": 10000,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["allowed"] is False
        assert data["reason"] is not None


class TestPricingEndpoint:
    """Tests for pricing endpoint."""

    def test_get_pricing(self, client, mock_billing_service):
        """Test getting pricing information."""
        mock_billing_service.get_pricing.return_value = PricingResponse(
            tiers=[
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
            ],
            currency="usd",
        )

        response = client.get("/api/v1/billing/pricing")

        assert response.status_code == 200
        data = response.json()
        assert len(data["tiers"]) == 2
        assert data["currency"] == "usd"


class TestWebhookEndpoint:
    """Tests for Stripe webhook endpoint."""

    def test_webhook_missing_signature(self, client):
        """Test webhook without signature."""
        response = client.post(
            "/api/v1/billing/webhooks/stripe",
            content=b'{"type": "test"}',
            headers={"Content-Type": "application/json"},
        )

        assert response.status_code == 400

    def test_webhook_stripe_not_configured(self, client, mock_billing_service):
        """Test webhook when Stripe not configured."""
        with patch(
            "app.identity.billing.router.get_stripe_client",
            return_value=None,
        ):
            response = client.post(
                "/api/v1/billing/webhooks/stripe",
                content=b'{"type": "test"}',
                headers={
                    "Content-Type": "application/json",
                    "Stripe-Signature": "test_sig",
                },
            )

            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "ignored"
