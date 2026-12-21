"""
Tests for billing repository layer.

Tests data access patterns, CRUD operations, and query methods.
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
from app.identity.billing.repository import (
    SubscriptionRepository,
    PaymentRepository,
    InvoiceRepository,
    UsageQuotaRepository,
    StripeCustomerRepository,
    PaymentMethodRepository,
)


class TestSubscriptionRepository:
    """Tests for SubscriptionRepository."""

    @pytest.fixture
    def repo(self, db_session):
        """Create repository instance."""
        return SubscriptionRepository(db_session)

    @pytest.mark.asyncio
    async def test_create_subscription(self, repo, org_id: str, user_id: str):
        """Test creating a subscription."""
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

        result = await repo.create(subscription)

        assert result.id == subscription.id
        assert result.org_id == org_id
        assert result.tier == SubscriptionTier.STARTER.value

    @pytest.mark.asyncio
    async def test_get_by_org_id(self, repo, org_id: str, user_id: str):
        """Test getting subscription by org_id."""
        subscription = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.PRO.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="yearly",
            current_period_start=datetime.utcnow(),
            current_period_end=datetime.utcnow() + timedelta(days=365),
            created_by_id=user_id,
        )
        await repo.create(subscription)

        result = await repo.get_by_org_id(org_id)

        assert result is not None
        assert result.org_id == org_id
        assert result.tier == SubscriptionTier.PRO.value

    @pytest.mark.asyncio
    async def test_get_by_org_id_not_found(self, repo):
        """Test getting subscription for non-existent org."""
        result = await repo.get_by_org_id(str(uuid4()))
        assert result is None

    @pytest.mark.asyncio
    async def test_get_by_stripe_subscription_id(self, repo, org_id: str, user_id: str):
        """Test getting subscription by Stripe ID."""
        stripe_sub_id = "sub_stripe123"
        subscription = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            stripe_subscription_id=stripe_sub_id,
            tier=SubscriptionTier.STARTER.value,
            status=SubscriptionStatus.ACTIVE.value,
            billing_interval="monthly",
            current_period_start=datetime.utcnow(),
            current_period_end=datetime.utcnow() + timedelta(days=30),
            created_by_id=user_id,
        )
        await repo.create(subscription)

        result = await repo.get_by_stripe_subscription_id(stripe_sub_id)

        assert result is not None
        assert result.stripe_subscription_id == stripe_sub_id

    @pytest.mark.asyncio
    async def test_update_subscription(self, repo, org_id: str, user_id: str):
        """Test updating a subscription."""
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
        await repo.create(subscription)

        subscription.tier = SubscriptionTier.PRO.value
        subscription.status = SubscriptionStatus.ACTIVE.value
        result = await repo.update(subscription)

        assert result.tier == SubscriptionTier.PRO.value

    @pytest.mark.asyncio
    async def test_list_expiring_trials(self, repo, org_id: str, user_id: str):
        """Test listing subscriptions with expiring trials."""
        now = datetime.utcnow()
        trial_end = now + timedelta(days=3)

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
        await repo.create(subscription)

        results = await repo.list_expiring_trials(days=7)

        assert len(results) >= 1
        assert any(s.id == subscription.id for s in results)


class TestPaymentRepository:
    """Tests for PaymentRepository."""

    @pytest.fixture
    def repo(self, db_session):
        """Create repository instance."""
        return PaymentRepository(db_session)

    @pytest.mark.asyncio
    async def test_create_payment(self, repo, org_id: str, subscription_id: str):
        """Test creating a payment."""
        payment = Payment(
            id=str(uuid4()),
            org_id=org_id,
            subscription_id=subscription_id,
            stripe_payment_intent_id="pi_test123",
            amount_cents=2900,
            currency="usd",
            status=PaymentStatus.SUCCEEDED.value,
        )

        result = await repo.create(payment)

        assert result.id == payment.id
        assert result.amount_cents == 2900

    @pytest.mark.asyncio
    async def test_get_by_id(self, repo, org_id: str, subscription_id: str):
        """Test getting payment by ID."""
        payment = Payment(
            id=str(uuid4()),
            org_id=org_id,
            subscription_id=subscription_id,
            stripe_payment_intent_id="pi_get123",
            amount_cents=2900,
            currency="usd",
            status=PaymentStatus.SUCCEEDED.value,
        )
        await repo.create(payment)

        result = await repo.get_by_id(payment.id)

        assert result is not None
        assert result.id == payment.id

    @pytest.mark.asyncio
    async def test_list_by_org(self, repo, org_id: str, subscription_id: str):
        """Test listing payments by org."""
        for i in range(5):
            payment = Payment(
                id=str(uuid4()),
                org_id=org_id,
                subscription_id=subscription_id,
                stripe_payment_intent_id=f"pi_list{i}",
                amount_cents=2900,
                currency="usd",
                status=PaymentStatus.SUCCEEDED.value,
            )
            await repo.create(payment)

        results, total = await repo.list_by_org(org_id, page=1, page_size=10)

        assert len(results) == 5
        assert total == 5

    @pytest.mark.asyncio
    async def test_list_by_org_pagination(self, repo, org_id: str, subscription_id: str):
        """Test payment pagination."""
        for i in range(15):
            payment = Payment(
                id=str(uuid4()),
                org_id=org_id,
                subscription_id=subscription_id,
                stripe_payment_intent_id=f"pi_page{i}",
                amount_cents=2900,
                currency="usd",
                status=PaymentStatus.SUCCEEDED.value,
            )
            await repo.create(payment)

        results, total = await repo.list_by_org(org_id, page=2, page_size=5)

        assert len(results) == 5
        assert total == 15

    @pytest.mark.asyncio
    async def test_get_by_stripe_payment_intent_id(self, repo, org_id: str, subscription_id: str):
        """Test getting payment by Stripe ID."""
        payment = Payment(
            id=str(uuid4()),
            org_id=org_id,
            subscription_id=subscription_id,
            stripe_payment_intent_id="pi_unique123",
            amount_cents=2900,
            currency="usd",
            status=PaymentStatus.SUCCEEDED.value,
        )
        await repo.create(payment)

        result = await repo.get_by_stripe_payment_intent_id("pi_unique123")

        assert result is not None
        assert result.stripe_payment_intent_id == "pi_unique123"


class TestInvoiceRepository:
    """Tests for InvoiceRepository."""

    @pytest.fixture
    def repo(self, db_session):
        """Create repository instance."""
        return InvoiceRepository(db_session)

    @pytest.mark.asyncio
    async def test_create_invoice(self, repo, org_id: str, subscription_id: str):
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
        )

        result = await repo.create(invoice)

        assert result.id == invoice.id
        assert result.number == "INV-0001"

    @pytest.mark.asyncio
    async def test_get_by_id(self, repo, org_id: str, subscription_id: str):
        """Test getting invoice by ID."""
        now = datetime.utcnow()
        invoice = Invoice(
            id=str(uuid4()),
            org_id=org_id,
            subscription_id=subscription_id,
            stripe_invoice_id="in_get123",
            status=InvoiceStatus.OPEN.value,
            subtotal_cents=2900,
            total_cents=2900,
            currency="usd",
            period_start=now,
            period_end=now + timedelta(days=30),
        )
        await repo.create(invoice)

        result = await repo.get_by_id(invoice.id, org_id)

        assert result is not None
        assert result.id == invoice.id

    @pytest.mark.asyncio
    async def test_list_by_org(self, repo, org_id: str, subscription_id: str):
        """Test listing invoices by org."""
        now = datetime.utcnow()
        for i in range(3):
            invoice = Invoice(
                id=str(uuid4()),
                org_id=org_id,
                subscription_id=subscription_id,
                stripe_invoice_id=f"in_list{i}",
                number=f"INV-{i:04d}",
                status=InvoiceStatus.PAID.value,
                subtotal_cents=2900,
                total_cents=2900,
                currency="usd",
                period_start=now - timedelta(days=30 * (i + 1)),
                period_end=now - timedelta(days=30 * i),
            )
            await repo.create(invoice)

        results, total = await repo.list_by_org(org_id, page=1, page_size=10)

        assert len(results) == 3
        assert total == 3

    @pytest.mark.asyncio
    async def test_get_by_stripe_invoice_id(self, repo, org_id: str, subscription_id: str):
        """Test getting invoice by Stripe ID."""
        now = datetime.utcnow()
        invoice = Invoice(
            id=str(uuid4()),
            org_id=org_id,
            subscription_id=subscription_id,
            stripe_invoice_id="in_unique456",
            status=InvoiceStatus.PAID.value,
            subtotal_cents=2900,
            total_cents=2900,
            currency="usd",
            period_start=now,
            period_end=now + timedelta(days=30),
        )
        await repo.create(invoice)

        result = await repo.get_by_stripe_invoice_id("in_unique456")

        assert result is not None
        assert result.stripe_invoice_id == "in_unique456"


class TestUsageQuotaRepository:
    """Tests for UsageQuotaRepository."""

    @pytest.fixture
    def repo(self, db_session):
        """Create repository instance."""
        return UsageQuotaRepository(db_session)

    @pytest.mark.asyncio
    async def test_create_quota(self, repo, org_id: str):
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

        result = await repo.create(quota)

        assert result.id == quota.id
        assert result.monthly_token_limit == 1_000_000

    @pytest.mark.asyncio
    async def test_get_by_org_id(self, repo, org_id: str):
        """Test getting quota by org_id."""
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
        await repo.create(quota)

        result = await repo.get_by_org_id(org_id)

        assert result is not None
        assert result.org_id == org_id

    @pytest.mark.asyncio
    async def test_update_quota(self, repo, org_id: str):
        """Test updating usage quota."""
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
        await repo.create(quota)

        quota.monthly_tokens_used = 50000
        quota.current_documents = 25
        result = await repo.update(quota)

        assert result.monthly_tokens_used == 50000
        assert result.current_documents == 25

    @pytest.mark.asyncio
    async def test_increment_usage(self, repo, org_id: str):
        """Test incrementing usage counters."""
        now = datetime.utcnow()
        quota = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            tier=SubscriptionTier.STARTER.value,
            monthly_token_limit=1_000_000,
            monthly_tokens_used=100_000,
            max_documents=500,
            current_documents=50,
            storage_limit_bytes=5 * 1024 * 1024 * 1024,
            storage_used_bytes=1 * 1024 * 1024 * 1024,
            daily_query_limit=500,
            daily_queries_used=100,
            max_members=5,
            current_members=2,
            period_start=now,
            period_end=now + timedelta(days=30),
        )
        await repo.create(quota)

        result = await repo.increment_tokens(org_id, 10000)

        assert result.monthly_tokens_used == 110_000


class TestStripeCustomerRepository:
    """Tests for StripeCustomerRepository."""

    @pytest.fixture
    def repo(self, db_session):
        """Create repository instance."""
        return StripeCustomerRepository(db_session)

    @pytest.mark.asyncio
    async def test_create_customer(self, repo, org_id: str):
        """Test creating a Stripe customer."""
        customer = StripeCustomer(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id="cus_test123",
            email="billing@example.com",
            name="Test Org",
        )

        result = await repo.create(customer)

        assert result.id == customer.id
        assert result.stripe_customer_id == "cus_test123"

    @pytest.mark.asyncio
    async def test_get_by_org_id(self, repo, org_id: str):
        """Test getting customer by org_id."""
        customer = StripeCustomer(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id="cus_org123",
            email="billing@example.com",
        )
        await repo.create(customer)

        result = await repo.get_by_org_id(org_id)

        assert result is not None
        assert result.org_id == org_id

    @pytest.mark.asyncio
    async def test_get_by_stripe_customer_id(self, repo, org_id: str):
        """Test getting customer by Stripe ID."""
        customer = StripeCustomer(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id="cus_stripe456",
            email="billing@example.com",
        )
        await repo.create(customer)

        result = await repo.get_by_stripe_customer_id("cus_stripe456")

        assert result is not None
        assert result.stripe_customer_id == "cus_stripe456"


class TestPaymentMethodRepository:
    """Tests for PaymentMethodRepository."""

    @pytest.fixture
    def repo(self, db_session):
        """Create repository instance."""
        return PaymentMethodRepository(db_session)

    @pytest.mark.asyncio
    async def test_create_payment_method(self, repo, org_id: str):
        """Test creating a payment method."""
        customer_id = str(uuid4())
        pm = PaymentMethod(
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

        result = await repo.create(pm)

        assert result.id == pm.id
        assert result.card_brand == "visa"

    @pytest.mark.asyncio
    async def test_list_by_org(self, repo, org_id: str):
        """Test listing payment methods by org."""
        customer_id = str(uuid4())
        for i in range(3):
            pm = PaymentMethod(
                id=str(uuid4()),
                org_id=org_id,
                stripe_customer_id=customer_id,
                stripe_payment_method_id=f"pm_list{i}",
                type="card",
                card_brand="visa",
                card_last4=f"{i}{i}{i}{i}",
                card_exp_month=12,
                card_exp_year=2025,
                is_default=i == 0,
            )
            await repo.create(pm)

        results = await repo.list_by_org(org_id)

        assert len(results) == 3

    @pytest.mark.asyncio
    async def test_get_default(self, repo, org_id: str):
        """Test getting default payment method."""
        customer_id = str(uuid4())

        # Non-default
        pm1 = PaymentMethod(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id=customer_id,
            stripe_payment_method_id="pm_nondefault",
            type="card",
            card_brand="visa",
            card_last4="1111",
            card_exp_month=12,
            card_exp_year=2025,
            is_default=False,
        )
        await repo.create(pm1)

        # Default
        pm2 = PaymentMethod(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id=customer_id,
            stripe_payment_method_id="pm_default",
            type="card",
            card_brand="mastercard",
            card_last4="5555",
            card_exp_month=6,
            card_exp_year=2026,
            is_default=True,
        )
        await repo.create(pm2)

        result = await repo.get_default(org_id)

        assert result is not None
        assert result.is_default is True
        assert result.card_brand == "mastercard"

    @pytest.mark.asyncio
    async def test_delete_payment_method(self, repo, org_id: str):
        """Test deleting a payment method."""
        customer_id = str(uuid4())
        pm = PaymentMethod(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id=customer_id,
            stripe_payment_method_id="pm_delete",
            type="card",
            card_brand="visa",
            card_last4="9999",
            card_exp_month=12,
            card_exp_year=2025,
            is_default=False,
        )
        await repo.create(pm)

        await repo.delete(pm.id)

        result = await repo.get_by_id(pm.id)
        assert result is None
