"""
Repository layer for the billing module.

Provides async data access for subscriptions, payments, invoices,
usage quotas, and Stripe customers.

History:
    - Feb 2026: Migrated from sync .query() to async select() pattern.
                Fixed type annotations (Session → AsyncSession).
"""

import structlog
from datetime import datetime
from typing import Optional, List, Tuple, Protocol
from uuid import uuid4

from sqlalchemy import select, update, and_, desc, func
from sqlalchemy.ext.asyncio import AsyncSession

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
from app.identity.billing.schemas import PaginationParams

logger = structlog.get_logger(__name__)


# =============================================================================
# Protocol Interfaces (for dependency injection)
# =============================================================================

class ISubscriptionRepository(Protocol):
    """Protocol defining the subscription repository interface."""
    async def create(self, subscription: Subscription) -> Subscription: ...
    async def get_by_id(self, subscription_id: str) -> Optional[Subscription]: ...
    async def get_by_org_id(self, org_id: str) -> Optional[Subscription]: ...
    async def get_by_stripe_id(self, stripe_subscription_id: str) -> Optional[Subscription]: ...
    async def update(self, subscription: Subscription) -> Subscription: ...


class IPaymentRepository(Protocol):
    """Protocol defining the payment repository interface."""
    async def create(self, payment: Payment) -> Payment: ...
    async def get_by_id(self, payment_id: str) -> Optional[Payment]: ...
    async def list_by_org(self, org_id: str, pagination: PaginationParams) -> Tuple[List[Payment], int]: ...
    async def update(self, payment: Payment) -> Payment: ...


class IInvoiceRepository(Protocol):
    """Protocol defining the invoice repository interface."""
    async def create(self, invoice: Invoice) -> Invoice: ...
    async def get_by_id(self, invoice_id: str) -> Optional[Invoice]: ...
    async def list_by_org(self, org_id: str, pagination: PaginationParams) -> Tuple[List[Invoice], int]: ...
    async def update(self, invoice: Invoice) -> Invoice: ...


class IUsageQuotaRepository(Protocol):
    """Protocol defining the usage quota repository interface."""
    async def create(self, quota: UsageQuota) -> UsageQuota: ...
    async def get_by_org_id(self, org_id: str) -> Optional[UsageQuota]: ...
    async def update(self, quota: UsageQuota) -> UsageQuota: ...
    async def increment_tokens(self, org_id: str, amount: int) -> Optional[UsageQuota]: ...
    async def increment_documents(self, org_id: str, amount: int = 1) -> Optional[UsageQuota]: ...
    async def increment_storage(self, org_id: str, bytes_amount: int) -> Optional[UsageQuota]: ...


class IStripeCustomerRepository(Protocol):
    """Protocol defining the Stripe customer repository interface."""
    async def create(self, customer: StripeCustomer) -> StripeCustomer: ...
    async def get_by_org_id(self, org_id: str) -> Optional[StripeCustomer]: ...
    async def get_by_stripe_id(self, stripe_customer_id: str) -> Optional[StripeCustomer]: ...
    async def update(self, customer: StripeCustomer) -> StripeCustomer: ...


class IPaymentMethodRepository(Protocol):
    """Protocol defining the payment method repository interface."""
    async def create(self, method: PaymentMethod) -> PaymentMethod: ...
    async def get_by_id(self, method_id: str) -> Optional[PaymentMethod]: ...
    async def list_by_customer(self, customer_id: str) -> List[PaymentMethod]: ...
    async def update(self, method: PaymentMethod) -> PaymentMethod: ...
    async def delete(self, method: PaymentMethod) -> bool: ...
    async def clear_default(self, customer_id: str) -> None: ...


# =============================================================================
# Subscription Repository
# =============================================================================

class SubscriptionRepository:
    """Repository for subscription operations using async patterns."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, subscription: Subscription) -> Subscription:
        """Create a new subscription."""
        if not subscription.id:
            subscription.id = str(uuid4())
        self.db.add(subscription)
        await self.db.commit()
        await self.db.refresh(subscription)
        logger.info("subscription_created", id=subscription.id, org_id=subscription.org_id)
        return subscription

    async def get_by_id(self, subscription_id: str, org_id: str = "") -> Optional[Subscription]:
        """Get subscription by ID, optionally scoped to org_id."""
        conditions = [Subscription.id == subscription_id]
        if org_id:
            conditions.append(Subscription.org_id == org_id)
        stmt = select(Subscription).where(*conditions)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_org_id(self, org_id: str) -> Optional[Subscription]:
        """Get subscription by organization ID."""
        stmt = select(Subscription).where(Subscription.org_id == org_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_stripe_id(self, stripe_subscription_id: str) -> Optional[Subscription]:
        """Get subscription by Stripe subscription ID."""
        stmt = select(Subscription).where(
            Subscription.stripe_subscription_id == stripe_subscription_id
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def update(self, subscription: Subscription) -> Subscription:
        """Update a subscription."""
        self.db.add(subscription)
        await self.db.commit()
        await self.db.refresh(subscription)
        logger.info("subscription_updated", id=subscription.id)
        return subscription

    async def delete(self, subscription: Subscription) -> bool:
        """Delete a subscription."""
        await self.db.delete(subscription)
        await self.db.commit()
        logger.info("subscription_deleted", id=subscription.id)
        return True

    async def list_expiring(self, before: datetime, limit: int = 100) -> List[Subscription]:
        """List subscriptions expiring before a date."""
        stmt = (
            select(Subscription)
            .where(
                and_(
                    Subscription.billing_period_end <= before,
                    Subscription.status.in_([
                        SubscriptionStatus.ACTIVE.value,
                        SubscriptionStatus.TRIALING.value,
                    ])
                )
            )
            .limit(limit)
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def list_by_status(self, status: SubscriptionStatus, limit: int = 100) -> List[Subscription]:
        """List subscriptions by status."""
        stmt = (
            select(Subscription)
            .where(Subscription.status == status.value)
            .limit(limit)
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())


# =============================================================================
# Payment Repository
# =============================================================================

class PaymentRepository:
    """Repository for payment operations using async patterns."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, payment: Payment) -> Payment:
        """Create a new payment."""
        if not payment.id:
            payment.id = str(uuid4())
        self.db.add(payment)
        await self.db.commit()
        await self.db.refresh(payment)
        logger.info("payment_created", id=payment.id, amount=payment.amount_cents)
        return payment

    async def get_by_id(self, payment_id: str, org_id: str = "") -> Optional[Payment]:
        """Get payment by ID, optionally scoped to org_id."""
        conditions = [Payment.id == payment_id]
        if org_id:
            conditions.append(Payment.org_id == org_id)
        stmt = select(Payment).where(*conditions)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_stripe_payment_intent_id(self, stripe_id: str) -> Optional[Payment]:
        """Get payment by Stripe payment intent ID."""
        stmt = select(Payment).where(Payment.stripe_payment_intent_id == stripe_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_subscription(
        self,
        subscription_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Payment], int]:
        """List payments by subscription with pagination."""
        # Count
        count_stmt = (
            select(func.count())
            .select_from(Payment)
            .where(Payment.subscription_id == subscription_id)
        )
        count_result = await self.db.execute(count_stmt)
        total = count_result.scalar() or 0

        # Data
        stmt = (
            select(Payment)
            .where(Payment.subscription_id == subscription_id)
            .order_by(desc(Payment.created_at))
            .offset(pagination.offset)
            .limit(pagination.limit)
        )
        result = await self.db.execute(stmt)
        payments = list(result.scalars().all())
        return payments, total

    async def list_by_org(
        self,
        org_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Payment], int]:
        """List payments by organization with pagination."""
        count_stmt = (
            select(func.count())
            .select_from(Payment)
            .where(Payment.org_id == org_id)
        )
        count_result = await self.db.execute(count_stmt)
        total = count_result.scalar() or 0

        stmt = (
            select(Payment)
            .where(Payment.org_id == org_id)
            .order_by(desc(Payment.created_at))
            .offset(pagination.offset)
            .limit(pagination.limit)
        )
        result = await self.db.execute(stmt)
        payments = list(result.scalars().all())
        return payments, total

    async def update(self, payment: Payment) -> Payment:
        """Update a payment."""
        self.db.add(payment)
        await self.db.commit()
        await self.db.refresh(payment)
        logger.info("payment_updated", id=payment.id, status=payment.status)
        return payment


# =============================================================================
# Invoice Repository
# =============================================================================

class InvoiceRepository:
    """Repository for invoice operations using async patterns."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, invoice: Invoice) -> Invoice:
        """Create a new invoice."""
        if not invoice.id:
            invoice.id = str(uuid4())
        self.db.add(invoice)
        await self.db.commit()
        await self.db.refresh(invoice)
        logger.info("invoice_created", id=invoice.id, total=invoice.total_cents)
        return invoice

    async def get_by_id(self, invoice_id: str, org_id: str = "") -> Optional[Invoice]:
        """Get invoice by ID, optionally scoped to org_id."""
        conditions = [Invoice.id == invoice_id]
        if org_id:
            conditions.append(Invoice.org_id == org_id)
        stmt = select(Invoice).where(*conditions)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_stripe_id(self, stripe_invoice_id: str) -> Optional[Invoice]:
        """Get invoice by Stripe invoice ID."""
        stmt = select(Invoice).where(Invoice.stripe_invoice_id == stripe_invoice_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_subscription(
        self,
        subscription_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Invoice], int]:
        """List invoices by subscription with pagination."""
        count_stmt = (
            select(func.count())
            .select_from(Invoice)
            .where(Invoice.subscription_id == subscription_id)
        )
        count_result = await self.db.execute(count_stmt)
        total = count_result.scalar() or 0

        stmt = (
            select(Invoice)
            .where(Invoice.subscription_id == subscription_id)
            .order_by(desc(Invoice.created_at))
            .offset(pagination.offset)
            .limit(pagination.limit)
        )
        result = await self.db.execute(stmt)
        invoices = list(result.scalars().all())
        return invoices, total

    async def list_by_org(
        self,
        org_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Invoice], int]:
        """List invoices by organization with pagination."""
        count_stmt = (
            select(func.count())
            .select_from(Invoice)
            .where(Invoice.org_id == org_id)
        )
        count_result = await self.db.execute(count_stmt)
        total = count_result.scalar() or 0

        stmt = (
            select(Invoice)
            .where(Invoice.org_id == org_id)
            .order_by(desc(Invoice.created_at))
            .offset(pagination.offset)
            .limit(pagination.limit)
        )
        result = await self.db.execute(stmt)
        invoices = list(result.scalars().all())
        return invoices, total

    async def update(self, invoice: Invoice) -> Invoice:
        """Update an invoice."""
        self.db.add(invoice)
        await self.db.commit()
        await self.db.refresh(invoice)
        logger.info("invoice_updated", id=invoice.id, status=invoice.status)
        return invoice


# =============================================================================
# Usage Quota Repository
# =============================================================================

class UsageQuotaRepository:
    """Repository for usage quota operations using async patterns."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, quota: UsageQuota) -> UsageQuota:
        """Create a new quota."""
        if not quota.id:
            quota.id = str(uuid4())
        self.db.add(quota)
        await self.db.commit()
        await self.db.refresh(quota)
        logger.info("quota_created", id=quota.id, org_id=quota.org_id)
        return quota

    async def get_by_org_id(self, org_id: str) -> Optional[UsageQuota]:
        """Get quota by organization ID."""
        stmt = select(UsageQuota).where(UsageQuota.org_id == org_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def update(self, quota: UsageQuota) -> UsageQuota:
        """Update a quota."""
        self.db.add(quota)
        await self.db.commit()
        await self.db.refresh(quota)
        return quota

    async def increment_tokens(self, org_id: str, amount: int) -> Optional[UsageQuota]:
        """Increment token usage atomically via SQL-level UPDATE."""
        stmt = (
            update(UsageQuota)
            .where(UsageQuota.org_id == org_id)
            .values(tokens_used_this_period=UsageQuota.tokens_used_this_period + amount)
            .returning(UsageQuota)
        )
        result = await self.db.execute(stmt)
        await self.db.commit()
        return result.scalar_one_or_none()

    async def increment_documents(self, org_id: str, amount: int = 1) -> Optional[UsageQuota]:
        """Increment document count atomically via SQL-level UPDATE."""
        stmt = (
            update(UsageQuota)
            .where(UsageQuota.org_id == org_id)
            .values(documents_count=UsageQuota.documents_count + amount)
            .returning(UsageQuota)
        )
        result = await self.db.execute(stmt)
        await self.db.commit()
        return result.scalar_one_or_none()

    async def increment_storage(self, org_id: str, bytes_amount: int) -> Optional[UsageQuota]:
        """Increment storage usage atomically via SQL-level UPDATE."""
        stmt = (
            update(UsageQuota)
            .where(UsageQuota.org_id == org_id)
            .values(storage_used_bytes=UsageQuota.storage_used_bytes + bytes_amount)
            .returning(UsageQuota)
        )
        result = await self.db.execute(stmt)
        await self.db.commit()
        return result.scalar_one_or_none()

    async def increment_queries(self, org_id: str) -> Optional[UsageQuota]:
        """Increment daily query count atomically via SQL-level UPDATE."""
        stmt = (
            update(UsageQuota)
            .where(UsageQuota.org_id == org_id)
            .values(queries_today=UsageQuota.queries_today + 1)
            .returning(UsageQuota)
        )
        result = await self.db.execute(stmt)
        await self.db.commit()
        return result.scalar_one_or_none()

    async def atomic_check_and_increment(
        self,
        org_id: str,
        field_name: str,
        limit_field_name: str,
        amount: int = 1,
    ) -> Optional[UsageQuota]:
        """Atomically check quota limit and increment in a single SQL UPDATE.

        Returns the updated UsageQuota if increment succeeded (within limit),
        or None if the limit would be exceeded or org not found.
        """
        usage_col = getattr(UsageQuota, field_name)
        limit_col = getattr(UsageQuota, limit_field_name)
        stmt = (
            update(UsageQuota)
            .where(
                and_(
                    UsageQuota.org_id == org_id,
                    usage_col + amount <= limit_col,
                )
            )
            .values({field_name: usage_col + amount})
            .returning(UsageQuota)
        )
        result = await self.db.execute(stmt)
        await self.db.commit()
        return result.scalar_one_or_none()

    async def reset_daily_queries(self, org_id: str) -> Optional[UsageQuota]:
        """Reset daily query counter."""
        quota = await self.get_by_org_id(org_id)
        if quota:
            quota.queries_today = 0
            quota.queries_today_reset_at = datetime.utcnow()
            return await self.update(quota)
        return None

    async def reset_monthly_usage(self, org_id: str) -> Optional[UsageQuota]:
        """Reset monthly usage counters."""
        quota = await self.get_by_org_id(org_id)
        if quota:
            quota.reset_monthly_usage()
            return await self.update(quota)
        return None


# =============================================================================
# Stripe Customer Repository
# =============================================================================

class StripeCustomerRepository:
    """Repository for Stripe customer operations using async patterns."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, customer: StripeCustomer) -> StripeCustomer:
        """Create a new customer."""
        if not customer.id:
            customer.id = str(uuid4())
        self.db.add(customer)
        await self.db.commit()
        await self.db.refresh(customer)
        logger.info("stripe_customer_created", id=customer.id, stripe_id=customer.stripe_customer_id)
        return customer

    async def get_by_org_id(self, org_id: str) -> Optional[StripeCustomer]:
        """Get customer by organization ID."""
        stmt = select(StripeCustomer).where(StripeCustomer.org_id == org_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_stripe_id(self, stripe_customer_id: str) -> Optional[StripeCustomer]:
        """Get customer by Stripe customer ID."""
        stmt = select(StripeCustomer).where(StripeCustomer.stripe_customer_id == stripe_customer_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def update(self, customer: StripeCustomer) -> StripeCustomer:
        """Update a customer."""
        self.db.add(customer)
        await self.db.commit()
        await self.db.refresh(customer)
        return customer


# =============================================================================
# Payment Method Repository
# =============================================================================

class PaymentMethodRepository:
    """Repository for payment method operations using async patterns."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, method: PaymentMethod) -> PaymentMethod:
        """Create a new payment method."""
        if not method.id:
            method.id = str(uuid4())
        self.db.add(method)
        await self.db.commit()
        await self.db.refresh(method)
        logger.info("payment_method_created", id=method.id, type=method.type)
        return method

    async def get_by_id(self, method_id: str) -> Optional[PaymentMethod]:
        """Get payment method by ID."""
        stmt = select(PaymentMethod).where(PaymentMethod.id == method_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_stripe_id(self, stripe_payment_method_id: str) -> Optional[PaymentMethod]:
        """Get payment method by Stripe payment method ID."""
        stmt = select(PaymentMethod).where(
            PaymentMethod.stripe_payment_method_id == stripe_payment_method_id
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_customer(self, customer_id: str) -> List[PaymentMethod]:
        """List payment methods by customer."""
        stmt = (
            select(PaymentMethod)
            .where(PaymentMethod.customer_id == customer_id)
            .order_by(desc(PaymentMethod.is_default), desc(PaymentMethod.created_at))
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def update(self, method: PaymentMethod) -> PaymentMethod:
        """Update a payment method."""
        self.db.add(method)
        await self.db.commit()
        await self.db.refresh(method)
        return method

    async def delete(self, method: PaymentMethod) -> bool:
        """Delete a payment method."""
        await self.db.delete(method)
        await self.db.commit()
        logger.info("payment_method_deleted", id=method.id)
        return True

    async def clear_default(self, customer_id: str) -> None:
        """Clear default flag from all payment methods for a customer."""
        from sqlalchemy import update as sql_update
        stmt = (
            sql_update(PaymentMethod)
            .where(PaymentMethod.customer_id == customer_id)
            .values(is_default=False)
        )
        await self.db.execute(stmt)
        await self.db.commit()
