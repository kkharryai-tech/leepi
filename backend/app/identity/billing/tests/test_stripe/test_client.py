"""
Tests for Stripe client.

Tests Stripe API wrapper functionality with mocked Stripe SDK.
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4
from unittest.mock import MagicMock, patch, AsyncMock

from app.identity.tenants.models import SubscriptionTier
from app.identity.billing.stripe.client import StripeClient, MockStripeClient
from app.identity.billing.schemas import BillingInterval


class TestMockStripeClient:
    """Tests for MockStripeClient (used in testing)."""

    @pytest.fixture
    def client(self):
        """Create mock Stripe client."""
        return MockStripeClient()

    def test_create_customer(self, client, org_id: str):
        """Test creating a Stripe customer."""
        result = client.create_customer(
            email="test@example.com",
            name="Test Org",
            metadata={"org_id": org_id},
        )

        assert result is not None
        assert "id" in result
        assert result["id"].startswith("cus_mock_")
        assert result["email"] == "test@example.com"
        assert result["name"] == "Test Org"

    def test_get_customer(self, client):
        """Test getting a customer."""
        # Create first
        created = client.create_customer(
            email="get@example.com",
            name="Get Test",
        )

        result = client.get_customer(created["id"])

        assert result is not None
        assert result["id"] == created["id"]

    def test_update_customer(self, client):
        """Test updating a customer."""
        created = client.create_customer(
            email="update@example.com",
            name="Original Name",
        )

        result = client.update_customer(
            created["id"],
            name="Updated Name",
        )

        assert result["name"] == "Updated Name"

    def test_create_subscription(self, client, org_id: str):
        """Test creating a subscription."""
        # Create customer first
        customer = client.create_customer(
            email="sub@example.com",
            name="Sub Test",
        )

        result = client.create_subscription(
            customer_id=customer["id"],
            price_id="price_starter_monthly",
            metadata={"org_id": org_id},
        )

        assert result is not None
        assert "id" in result
        assert result["id"].startswith("sub_mock_")
        assert result["customer"] == customer["id"]
        assert result["status"] == "active"

    def test_create_subscription_with_trial(self, client):
        """Test creating subscription with trial."""
        customer = client.create_customer(
            email="trial@example.com",
            name="Trial Test",
        )

        result = client.create_subscription(
            customer_id=customer["id"],
            price_id="price_pro_monthly",
            trial_days=14,
        )

        assert result["status"] == "trialing"
        assert result["trial_end"] is not None

    def test_get_subscription(self, client):
        """Test getting a subscription."""
        customer = client.create_customer(
            email="getsub@example.com",
            name="Get Sub Test",
        )
        created = client.create_subscription(
            customer_id=customer["id"],
            price_id="price_starter_monthly",
        )

        result = client.get_subscription(created["id"])

        assert result is not None
        assert result["id"] == created["id"]

    def test_update_subscription(self, client):
        """Test updating a subscription."""
        customer = client.create_customer(
            email="updatesub@example.com",
            name="Update Sub Test",
        )
        created = client.create_subscription(
            customer_id=customer["id"],
            price_id="price_starter_monthly",
        )

        result = client.update_subscription(
            created["id"],
            price_id="price_pro_monthly",
            prorate=True,
        )

        assert result is not None

    def test_cancel_subscription(self, client):
        """Test canceling a subscription."""
        customer = client.create_customer(
            email="cancel@example.com",
            name="Cancel Test",
        )
        created = client.create_subscription(
            customer_id=customer["id"],
            price_id="price_starter_monthly",
        )

        result = client.cancel_subscription(created["id"], immediate=False)

        assert result["cancel_at_period_end"] is True

    def test_cancel_subscription_immediate(self, client):
        """Test immediate cancellation."""
        customer = client.create_customer(
            email="immediate@example.com",
            name="Immediate Cancel Test",
        )
        created = client.create_subscription(
            customer_id=customer["id"],
            price_id="price_starter_monthly",
        )

        result = client.cancel_subscription(created["id"], immediate=True)

        assert result["status"] == "canceled"

    def test_reactivate_subscription(self, client):
        """Test reactivating a subscription."""
        customer = client.create_customer(
            email="reactivate@example.com",
            name="Reactivate Test",
        )
        created = client.create_subscription(
            customer_id=customer["id"],
            price_id="price_starter_monthly",
        )
        client.cancel_subscription(created["id"], immediate=False)

        result = client.reactivate_subscription(created["id"])

        assert result["cancel_at_period_end"] is False

    def test_create_checkout_session(self, client):
        """Test creating checkout session."""
        customer = client.create_customer(
            email="checkout@example.com",
            name="Checkout Test",
        )

        result = client.create_checkout_session(
            customer_id=customer["id"],
            price_id="price_starter_monthly",
            success_url="https://app.example.com/success",
            cancel_url="https://app.example.com/cancel",
        )

        assert result is not None
        assert "id" in result
        assert "url" in result
        assert result["url"].startswith("https://checkout.stripe.mock/")

    def test_create_portal_session(self, client):
        """Test creating portal session."""
        customer = client.create_customer(
            email="portal@example.com",
            name="Portal Test",
        )

        result = client.create_portal_session(
            customer_id=customer["id"],
            return_url="https://app.example.com/settings",
        )

        assert result is not None
        assert "url" in result
        assert result["url"].startswith("https://billing.stripe.mock/")

    def test_attach_payment_method(self, client):
        """Test attaching payment method."""
        customer = client.create_customer(
            email="pm@example.com",
            name="PM Test",
        )

        result = client.attach_payment_method(
            payment_method_id="pm_test123",
            customer_id=customer["id"],
        )

        assert result is not None
        assert result["customer"] == customer["id"]

    def test_detach_payment_method(self, client):
        """Test detaching payment method."""
        result = client.detach_payment_method("pm_test123")

        assert result is not None
        assert result["customer"] is None

    def test_set_default_payment_method(self, client):
        """Test setting default payment method."""
        customer = client.create_customer(
            email="default@example.com",
            name="Default Test",
        )

        result = client.set_default_payment_method(
            customer_id=customer["id"],
            payment_method_id="pm_default123",
        )

        assert result["invoice_settings"]["default_payment_method"] == "pm_default123"

    def test_get_payment_method(self, client):
        """Test getting payment method."""
        result = client.get_payment_method("pm_get123")

        assert result is not None
        assert result["id"] == "pm_get123"
        assert result["type"] == "card"
        assert result["card"]["brand"] == "visa"
        assert result["card"]["last4"] == "4242"

    def test_list_invoices(self, client):
        """Test listing invoices."""
        customer = client.create_customer(
            email="invoices@example.com",
            name="Invoice Test",
        )

        result = client.list_invoices(customer_id=customer["id"], limit=10)

        assert result is not None
        assert "data" in result

    def test_get_invoice(self, client):
        """Test getting single invoice."""
        result = client.get_invoice("in_test123")

        assert result is not None
        assert result["id"] == "in_test123"

    def test_construct_webhook_event(self, client):
        """Test constructing webhook event."""
        payload = b'{"type": "customer.subscription.created", "data": {"object": {}}}'
        signature = "test_signature"

        result = client.construct_webhook_event(payload, signature)

        assert result is not None
        assert result["type"] == "customer.subscription.created"


class TestStripeClientIntegration:
    """Integration tests for StripeClient with mocked SDK."""

    @pytest.fixture
    def mock_stripe(self):
        """Mock Stripe module."""
        with patch("stripe.Customer") as mock_customer, \
             patch("stripe.Subscription") as mock_sub, \
             patch("stripe.checkout.Session") as mock_checkout, \
             patch("stripe.billing_portal.Session") as mock_portal, \
             patch("stripe.PaymentMethod") as mock_pm, \
             patch("stripe.Invoice") as mock_invoice, \
             patch("stripe.Webhook") as mock_webhook:
            yield {
                "Customer": mock_customer,
                "Subscription": mock_sub,
                "checkout.Session": mock_checkout,
                "billing_portal.Session": mock_portal,
                "PaymentMethod": mock_pm,
                "Invoice": mock_invoice,
                "Webhook": mock_webhook,
            }

    @pytest.fixture
    def client_with_api_key(self):
        """Create StripeClient with API key."""
        return StripeClient(api_key="sk_test_xxx", webhook_secret="whsec_xxx")

    def test_client_initialization(self, client_with_api_key):
        """Test client initialization."""
        assert client_with_api_key is not None

    def test_create_customer_with_stripe_sdk(self, client_with_api_key, mock_stripe, org_id: str):
        """Test creating customer calls Stripe SDK."""
        mock_stripe["Customer"].create.return_value = MagicMock(
            id="cus_real123",
            email="test@example.com",
            name="Test Org",
        )

        result = client_with_api_key.create_customer(
            email="test@example.com",
            name="Test Org",
            metadata={"org_id": org_id},
        )

        mock_stripe["Customer"].create.assert_called_once()
        assert result["id"] == "cus_real123"

    def test_create_subscription_with_stripe_sdk(self, client_with_api_key, mock_stripe):
        """Test creating subscription calls Stripe SDK."""
        now = int(datetime.utcnow().timestamp())
        mock_stripe["Subscription"].create.return_value = MagicMock(
            id="sub_real123",
            customer="cus_test123",
            status="active",
            current_period_start=now,
            current_period_end=now + 30 * 24 * 60 * 60,
            items=MagicMock(data=[]),
        )

        result = client_with_api_key.create_subscription(
            customer_id="cus_test123",
            price_id="price_starter_monthly",
        )

        mock_stripe["Subscription"].create.assert_called_once()
        assert result["id"] == "sub_real123"


class TestStripeClientEdgeCases:
    """Tests for edge cases and error handling."""

    @pytest.fixture
    def client(self):
        """Create mock client."""
        return MockStripeClient()

    def test_get_nonexistent_customer(self, client):
        """Test getting non-existent customer."""
        result = client.get_customer("cus_nonexistent")
        assert result is None

    def test_get_nonexistent_subscription(self, client):
        """Test getting non-existent subscription."""
        result = client.get_subscription("sub_nonexistent")
        assert result is None

    def test_cancel_nonexistent_subscription(self, client):
        """Test canceling non-existent subscription."""
        result = client.cancel_subscription("sub_nonexistent", immediate=False)
        assert result is None

    def test_create_subscription_without_customer(self, client):
        """Test creating subscription without valid customer."""
        result = client.create_subscription(
            customer_id="cus_invalid",
            price_id="price_starter_monthly",
        )
        # Mock client still creates subscription
        assert result is not None

    def test_concurrent_operations(self, client):
        """Test multiple concurrent operations."""
        # Create multiple customers
        customers = []
        for i in range(5):
            customer = client.create_customer(
                email=f"concurrent{i}@example.com",
                name=f"Concurrent Test {i}",
            )
            customers.append(customer)

        # Create subscriptions for each
        subscriptions = []
        for customer in customers:
            sub = client.create_subscription(
                customer_id=customer["id"],
                price_id="price_starter_monthly",
            )
            subscriptions.append(sub)

        assert len(subscriptions) == 5
        # All should be unique
        sub_ids = [s["id"] for s in subscriptions]
        assert len(set(sub_ids)) == 5


class TestStripeWebhookEventConstruction:
    """Tests for webhook event construction."""

    @pytest.fixture
    def client(self):
        """Create mock client."""
        return MockStripeClient()

    def test_construct_subscription_created_event(self, client):
        """Test constructing subscription.created event."""
        payload = b'''
        {
            "type": "customer.subscription.created",
            "data": {
                "object": {
                    "id": "sub_test",
                    "customer": "cus_test",
                    "status": "active"
                }
            }
        }
        '''

        result = client.construct_webhook_event(payload, "sig_test")

        assert result["type"] == "customer.subscription.created"
        assert result["data"]["object"]["id"] == "sub_test"

    def test_construct_payment_succeeded_event(self, client):
        """Test constructing invoice.payment_succeeded event."""
        payload = b'''
        {
            "type": "invoice.payment_succeeded",
            "data": {
                "object": {
                    "id": "in_test",
                    "subscription": "sub_test",
                    "total": 2900
                }
            }
        }
        '''

        result = client.construct_webhook_event(payload, "sig_test")

        assert result["type"] == "invoice.payment_succeeded"
        assert result["data"]["object"]["total"] == 2900

    def test_construct_payment_failed_event(self, client):
        """Test constructing invoice.payment_failed event."""
        payload = b'''
        {
            "type": "invoice.payment_failed",
            "data": {
                "object": {
                    "id": "in_failed",
                    "subscription": "sub_test",
                    "total": 2900,
                    "attempt_count": 1
                }
            }
        }
        '''

        result = client.construct_webhook_event(payload, "sig_test")

        assert result["type"] == "invoice.payment_failed"
        assert result["data"]["object"]["attempt_count"] == 1
