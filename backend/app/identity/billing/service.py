"""
Billing service layer.

Provides business logic for subscription management, payments, invoices,
and quota enforcement.
"""

import structlog
from datetime import datetime
from typing import Optional, Protocol, Tuple, List, Dict, Any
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
from app.identity.billing.schemas import (
    SubscriptionCreate,
    SubscriptionUpdate,
    SubscriptionResponse,
    TierChangeRequest,
    SubscriptionCancelRequest,
    PaymentResponse,
    InvoiceResponse,
    UsageQuotaResponse,
    QuotaCheckRequest,
    QuotaCheckResponse,
    QuotaType,
    CreateCheckoutSessionRequest,
    CreateCheckoutSessionResponse,
    CreatePortalSessionRequest,
    CreatePortalSessionResponse,
    PaymentMethodCreate,
    PaymentMethodResponse,
    PricingTier,
    PricingResponse,
    TierFeatures,
    TierQuotas,
    PaginationParams,
    BillingInterval,
)
from app.identity.billing.events import (
    SubscriptionCreated,
    SubscriptionTierChanged,
    SubscriptionCanceled,
    SubscriptionReactivated,
    PaymentMethodAdded,
    PaymentMethodRemoved,
    PaymentMethodSetDefault,
)
from app.identity.billing.quotas.limits import (
    get_quota_limits,
    get_tier_features,
    get_tier_pricing,
    compare_tiers,
    can_downgrade_safely,
    get_stripe_price_id,
    DEFAULT_TRIAL_DAYS,
)
from app.identity.billing.quotas.manager import QuotaManager
from app.identity.billing.repository import (
    ISubscriptionRepository,
    IPaymentRepository,
    IInvoiceRepository,
    IUsageQuotaRepository,
    IStripeCustomerRepository,
    IPaymentMethodRepository,
)
from app.identity.billing.stripe.protocol import IStripeClient

logger = structlog.get_logger(__name__)


class IEventBus(Protocol):
    """Protocol for event bus."""
    async def publish(self, event: Any) -> None: ...


class IBillingService(Protocol):
    """
    Protocol for billing service.

    Defines the interface for subscription and billing operations.
    """

    # Subscription management
    async def create_subscription(
        self,
        org_id: str,
        request: SubscriptionCreate,
        user_id: str,
    ) -> Subscription: ...

    async def get_subscription(self, org_id: str) -> Optional[Subscription]: ...

    async def update_subscription(
        self,
        org_id: str,
        request: SubscriptionUpdate,
        user_id: str,
    ) -> Subscription: ...

    async def change_tier(
        self,
        org_id: str,
        request: TierChangeRequest,
        user_id: str,
    ) -> Subscription: ...

    async def cancel_subscription(
        self,
        org_id: str,
        request: SubscriptionCancelRequest,
        user_id: str,
    ) -> Subscription: ...

    async def reactivate_subscription(
        self,
        org_id: str,
        user_id: str,
    ) -> Subscription: ...

    # Stripe integration
    async def create_checkout_session(
        self,
        org_id: str,
        request: CreateCheckoutSessionRequest,
        user_id: str,
    ) -> CreateCheckoutSessionResponse: ...

    async def create_portal_session(
        self,
        org_id: str,
        request: CreatePortalSessionRequest,
    ) -> CreatePortalSessionResponse: ...

    # Payment methods
    async def add_payment_method(
        self,
        org_id: str,
        request: PaymentMethodCreate,
        user_id: str,
    ) -> PaymentMethod: ...

    async def remove_payment_method(
        self,
        org_id: str,
        payment_method_id: str,
        user_id: str,
    ) -> None: ...

    async def set_default_payment_method(
        self,
        org_id: str,
        payment_method_id: str,
        user_id: str,
    ) -> None: ...

    async def list_payment_methods(self, org_id: str) -> List[PaymentMethod]: ...

    # Invoices
    async def get_invoice(self, org_id: str, invoice_id: str) -> Optional[Invoice]: ...

    async def list_invoices(
        self,
        org_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Invoice], int]: ...

    # Payments
    async def list_payments(
        self,
        org_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Payment], int]: ...

    # Quotas
    async def get_usage_quota(self, org_id: str) -> Optional[UsageQuota]: ...

    async def check_quota(
        self,
        org_id: str,
        request: QuotaCheckRequest,
    ) -> QuotaCheckResponse: ...

    # Pricing
    async def get_pricing(self) -> PricingResponse: ...


class BillingService:
    """
    Billing service implementation.

    Provides all billing-related business logic.
    """

    def __init__(
        self,
        subscription_repo: ISubscriptionRepository,
        payment_repo: IPaymentRepository,
        invoice_repo: IInvoiceRepository,
        quota_repo: IUsageQuotaRepository,
        customer_repo: IStripeCustomerRepository,
        payment_method_repo: IPaymentMethodRepository,
        stripe_client: Optional[IStripeClient] = None,
        event_bus: Optional[IEventBus] = None,
    ):
        """
        Initialize billing service.

        Args:
            subscription_repo: Subscription repository
            payment_repo: Payment repository
            invoice_repo: Invoice repository
            quota_repo: Usage quota repository
            customer_repo: Stripe customer repository
            payment_method_repo: Payment method repository
            stripe_client: Stripe client (optional for testing)
            event_bus: Event bus (optional)
        """
        self.subscription_repo = subscription_repo
        self.payment_repo = payment_repo
        self.invoice_repo = invoice_repo
        self.quota_repo = quota_repo
        self.customer_repo = customer_repo
        self.payment_method_repo = payment_method_repo
        self.stripe_client = stripe_client
        self.event_bus = event_bus
        self.quota_manager = QuotaManager(quota_repo, event_bus)

    # === Subscription Management ===

    async def create_subscription(
        self,
        org_id: str,
        request: SubscriptionCreate,
        user_id: str,
    ) -> Subscription:
        """
        Create a new subscription for an organization.

        Args:
            org_id: Organization ID
            request: Subscription creation request
            user_id: User performing the action

        Returns:
            Created Subscription
        """
        # Check if subscription already exists
        existing = await self.subscription_repo.get_by_org_id(org_id)
        if existing:
            logger.warning("subscription_already_exists", org_id=org_id)
            return existing

        # Determine trial period
        trial_days = request.trial_days
        if trial_days is None and request.tier != SubscriptionTier.FREE:
            trial_days = DEFAULT_TRIAL_DAYS

        # Create subscription
        now = datetime.utcnow()
        subscription = Subscription(
            id=str(uuid4()),
            org_id=org_id,
            tier=request.tier.value if isinstance(request.tier, SubscriptionTier) else request.tier,
            status=SubscriptionStatus.TRIALING.value if trial_days else SubscriptionStatus.ACTIVE.value,
            billing_interval=request.billing_interval.value if isinstance(request.billing_interval, BillingInterval) else request.billing_interval,
            billing_period_start=now,
            billing_period_end=self._calculate_period_end(now, request.billing_interval),
        )

        if trial_days:
            subscription.trial_start = now
            subscription.trial_end = datetime.utcnow().replace(
                hour=0, minute=0, second=0, microsecond=0
            )
            from datetime import timedelta
            subscription.trial_end = now + timedelta(days=trial_days)

        created = await self.subscription_repo.create(subscription)

        # Initialize quotas
        await self.quota_manager.initialize_quota(
            org_id,
            SubscriptionTier(subscription.tier),
        )

        # Emit event
        await self._publish_event(SubscriptionCreated(
            org_id=org_id,
            user_id=user_id,
            subscription_id=created.id,
            tier=created.tier,
            billing_interval=created.billing_interval,
            trial_days=trial_days or 0,
            trial_end=created.trial_end.isoformat() if created.trial_end else None,
        ))

        logger.info(
            "subscription_created",
            org_id=org_id,
            subscription_id=created.id,
            tier=created.tier,
        )

        return created

    async def get_subscription(self, org_id: str) -> Optional[Subscription]:
        """Get subscription for an organization."""
        return await self.subscription_repo.get_by_org_id(org_id)

    async def update_subscription(
        self,
        org_id: str,
        request: SubscriptionUpdate,
        user_id: str,
    ) -> Subscription:
        """Update subscription settings."""
        subscription = await self.subscription_repo.get_by_org_id(org_id)
        if not subscription:
            raise ValueError(f"Subscription not found for org: {org_id}")

        if request.cancel_at_period_end is not None:
            subscription.cancel_at_period_end = request.cancel_at_period_end

        return await self.subscription_repo.update(subscription)

    async def change_tier(
        self,
        org_id: str,
        request: TierChangeRequest,
        user_id: str,
    ) -> Subscription:
        """
        Change subscription tier (upgrade or downgrade).

        Args:
            org_id: Organization ID
            request: Tier change request
            user_id: User performing the action

        Returns:
            Updated Subscription
        """
        subscription = await self.subscription_repo.get_by_org_id(org_id)
        if not subscription:
            raise ValueError(f"Subscription not found for org: {org_id}")

        old_tier = SubscriptionTier(subscription.tier)
        new_tier = request.new_tier

        # Determine change type
        change_type = compare_tiers(old_tier, new_tier)
        if change_type == "same":
            return subscription

        # For downgrades, check if safe
        if change_type == "downgrade":
            quota = await self.quota_repo.get_by_org_id(org_id)
            if quota:
                current_usage = {
                    "documents": quota.documents_count,
                    "storage_bytes": quota.storage_used_bytes,
                    "members": quota.members_count,
                }
                is_safe, issues = can_downgrade_safely(old_tier, new_tier, current_usage)
                if not is_safe:
                    raise ValueError(
                        f"Cannot downgrade: {'; '.join(issues)}"
                    )

        # Update Stripe if we have a Stripe subscription
        if subscription.stripe_subscription_id and self.stripe_client:
            price_id = get_stripe_price_id(
                new_tier,
                request.billing_interval.value if request.billing_interval else subscription.billing_interval,
            )
            if price_id:
                await self.stripe_client.update_subscription(
                    subscription.stripe_subscription_id,
                    price_id=price_id,
                    proration_behavior="create_prorations" if request.prorate else "none",
                )

        # Update local subscription
        subscription.tier = new_tier.value
        if request.billing_interval:
            subscription.billing_interval = request.billing_interval.value

        updated = await self.subscription_repo.update(subscription)

        # Update quotas
        await self.quota_manager.update_quota_for_tier(
            org_id,
            new_tier,
            old_tier,
            user_id,
        )

        # Emit event
        await self._publish_event(SubscriptionTierChanged(
            org_id=org_id,
            user_id=user_id,
            subscription_id=updated.id,
            old_tier=old_tier.value,
            new_tier=new_tier.value,
            change_type=change_type,
            prorated=request.prorate,
        ))

        logger.info(
            "subscription_tier_changed",
            org_id=org_id,
            old_tier=old_tier.value,
            new_tier=new_tier.value,
            change_type=change_type,
        )

        return updated

    async def cancel_subscription(
        self,
        org_id: str,
        request: SubscriptionCancelRequest,
        user_id: str,
    ) -> Subscription:
        """Cancel a subscription."""
        subscription = await self.subscription_repo.get_by_org_id(org_id)
        if not subscription:
            raise ValueError(f"Subscription not found for org: {org_id}")

        # Cancel in Stripe if applicable
        if subscription.stripe_subscription_id and self.stripe_client:
            await self.stripe_client.cancel_subscription(
                subscription.stripe_subscription_id,
                immediately=request.immediate,
            )

        # Update local subscription
        subscription.cancel(reason=request.reason, immediate=request.immediate)
        updated = await self.subscription_repo.update(subscription)

        # Emit event
        await self._publish_event(SubscriptionCanceled(
            org_id=org_id,
            user_id=user_id,
            subscription_id=updated.id,
            tier=updated.tier,
            reason=request.reason,
            immediate=request.immediate,
            cancel_at=updated.billing_period_end.isoformat() if not request.immediate and updated.billing_period_end else None,
        ))

        logger.info(
            "subscription_canceled",
            org_id=org_id,
            subscription_id=updated.id,
            immediate=request.immediate,
        )

        return updated

    async def reactivate_subscription(
        self,
        org_id: str,
        user_id: str,
    ) -> Subscription:
        """Reactivate a canceled subscription."""
        subscription = await self.subscription_repo.get_by_org_id(org_id)
        if not subscription:
            raise ValueError(f"Subscription not found for org: {org_id}")

        if not subscription.cancel_at_period_end and subscription.status != SubscriptionStatus.CANCELED.value:
            raise ValueError("Subscription is not canceled")

        # Reactivate in Stripe if applicable
        if subscription.stripe_subscription_id and self.stripe_client:
            await self.stripe_client.reactivate_subscription(
                subscription.stripe_subscription_id,
            )

        # Update local subscription
        previous_status = subscription.status
        subscription.reactivate()
        updated = await self.subscription_repo.update(subscription)

        # Emit event
        await self._publish_event(SubscriptionReactivated(
            org_id=org_id,
            user_id=user_id,
            subscription_id=updated.id,
            tier=updated.tier,
            previous_status=previous_status,
        ))

        logger.info(
            "subscription_reactivated",
            org_id=org_id,
            subscription_id=updated.id,
        )

        return updated

    # === Stripe Integration ===

    async def create_checkout_session(
        self,
        org_id: str,
        request: CreateCheckoutSessionRequest,
        user_id: str,
    ) -> CreateCheckoutSessionResponse:
        """Create a Stripe Checkout session."""
        if not self.stripe_client:
            raise ValueError("Stripe client not configured")

        # Get or create Stripe customer
        customer = await self._get_or_create_stripe_customer(org_id, user_id)

        # Get price ID
        price_id = get_stripe_price_id(
            request.tier,
            request.billing_interval.value,
        )
        if not price_id:
            raise ValueError(f"No Stripe price configured for {request.tier.value} {request.billing_interval.value}")

        # Create checkout session
        session = await self.stripe_client.create_checkout_session(
            customer_id=customer.stripe_customer_id,
            price_id=price_id,
            success_url=request.success_url,
            cancel_url=request.cancel_url,
            trial_period_days=DEFAULT_TRIAL_DAYS if request.tier != SubscriptionTier.FREE else None,
            metadata={"org_id": org_id, "tier": request.tier.value},
        )

        return CreateCheckoutSessionResponse(
            session_id=session["id"],
            url=session["url"],
        )

    async def create_portal_session(
        self,
        org_id: str,
        request: CreatePortalSessionRequest,
    ) -> CreatePortalSessionResponse:
        """Create a Stripe Customer Portal session."""
        if not self.stripe_client:
            raise ValueError("Stripe client not configured")

        customer = await self.customer_repo.get_by_org_id(org_id)
        if not customer:
            raise ValueError(f"No Stripe customer found for org: {org_id}")

        session = await self.stripe_client.create_billing_portal_session(
            customer_id=customer.stripe_customer_id,
            return_url=request.return_url,
        )

        return CreatePortalSessionResponse(url=session["url"])

    async def _get_or_create_stripe_customer(
        self,
        org_id: str,
        user_id: str,
    ) -> StripeCustomer:
        """Get or create Stripe customer for an organization."""
        customer = await self.customer_repo.get_by_org_id(org_id)
        if customer:
            return customer

        if not self.stripe_client:
            raise ValueError("Stripe client not configured")

        # Create in Stripe
        stripe_customer = await self.stripe_client.create_customer(
            email=f"org-{org_id}@leepi.ai",  # Placeholder, should be org billing email
            metadata={"org_id": org_id},
        )

        # Store locally
        customer = StripeCustomer(
            id=str(uuid4()),
            org_id=org_id,
            stripe_customer_id=stripe_customer["id"],
            email=stripe_customer.get("email"),
        )
        return await self.customer_repo.create(customer)

    # === Payment Methods ===

    async def add_payment_method(
        self,
        org_id: str,
        request: PaymentMethodCreate,
        user_id: str,
    ) -> PaymentMethod:
        """Add a payment method."""
        customer = await self.customer_repo.get_by_org_id(org_id)
        if not customer:
            customer = await self._get_or_create_stripe_customer(org_id, user_id)

        # Attach in Stripe
        if self.stripe_client:
            stripe_pm = await self.stripe_client.attach_payment_method(
                customer.stripe_customer_id,
                request.stripe_payment_method_id,
            )

            # If setting as default
            if request.set_as_default:
                await self.stripe_client.set_default_payment_method(
                    customer.stripe_customer_id,
                    request.stripe_payment_method_id,
                )
                # Clear existing defaults
                await self.payment_method_repo.clear_default(customer.id)

            # Create local record
            card = stripe_pm.get("card", {})
            payment_method = PaymentMethod(
                id=str(uuid4()),
                customer_id=customer.id,
                stripe_payment_method_id=stripe_pm["id"],
                type=stripe_pm.get("type", "card"),
                card_brand=card.get("brand"),
                card_last4=card.get("last4"),
                card_exp_month=card.get("exp_month"),
                card_exp_year=card.get("exp_year"),
                is_default=request.set_as_default,
            )
        else:
            # For testing without Stripe
            payment_method = PaymentMethod(
                id=str(uuid4()),
                customer_id=customer.id,
                stripe_payment_method_id=request.stripe_payment_method_id,
                type="card",
                is_default=request.set_as_default,
            )

        created = await self.payment_method_repo.create(payment_method)

        await self._publish_event(PaymentMethodAdded(
            org_id=org_id,
            user_id=user_id,
            payment_method_id=created.id,
            stripe_payment_method_id=created.stripe_payment_method_id,
            type=created.type,
            card_brand=created.card_brand,
            card_last4=created.card_last4,
            is_default=created.is_default,
        ))

        return created

    async def remove_payment_method(
        self,
        org_id: str,
        payment_method_id: str,
        user_id: str,
    ) -> None:
        """Remove a payment method."""
        payment_method = await self.payment_method_repo.get_by_id(payment_method_id)
        if not payment_method:
            raise ValueError(f"Payment method not found: {payment_method_id}")

        # Verify ownership through customer
        customer = await self.customer_repo.get_by_org_id(org_id)
        if not customer or payment_method.customer_id != customer.id:
            raise ValueError("Payment method does not belong to this organization")

        # Detach from Stripe
        if self.stripe_client:
            await self.stripe_client.detach_payment_method(
                payment_method.stripe_payment_method_id,
            )

        was_default = payment_method.is_default
        await self.payment_method_repo.delete(payment_method)

        await self._publish_event(PaymentMethodRemoved(
            org_id=org_id,
            user_id=user_id,
            payment_method_id=payment_method_id,
            stripe_payment_method_id=payment_method.stripe_payment_method_id,
            was_default=was_default,
        ))

    async def set_default_payment_method(
        self,
        org_id: str,
        payment_method_id: str,
        user_id: str,
    ) -> None:
        """Set a payment method as default."""
        payment_method = await self.payment_method_repo.get_by_id(payment_method_id)
        if not payment_method:
            raise ValueError(f"Payment method not found: {payment_method_id}")

        customer = await self.customer_repo.get_by_org_id(org_id)
        if not customer or payment_method.customer_id != customer.id:
            raise ValueError("Payment method does not belong to this organization")

        # Update in Stripe
        if self.stripe_client:
            await self.stripe_client.set_default_payment_method(
                customer.stripe_customer_id,
                payment_method.stripe_payment_method_id,
            )

        # Clear existing defaults and set new one
        await self.payment_method_repo.clear_default(customer.id)
        payment_method.is_default = True
        await self.payment_method_repo.update(payment_method)

        # Update customer record
        customer.default_payment_method_id = payment_method.stripe_payment_method_id
        await self.customer_repo.update(customer)

        await self._publish_event(PaymentMethodSetDefault(
            org_id=org_id,
            user_id=user_id,
            payment_method_id=payment_method_id,
            stripe_payment_method_id=payment_method.stripe_payment_method_id,
        ))

    async def list_payment_methods(self, org_id: str) -> List[PaymentMethod]:
        """List payment methods for an organization."""
        customer = await self.customer_repo.get_by_org_id(org_id)
        if not customer:
            return []
        return await self.payment_method_repo.list_by_customer(customer.id)

    # === Invoices ===

    async def get_invoice(self, org_id: str, invoice_id: str) -> Optional[Invoice]:
        """Get an invoice by ID."""
        invoice = await self.invoice_repo.get_by_id(invoice_id, org_id)
        return invoice

    async def list_invoices(
        self,
        org_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Invoice], int]:
        """List invoices for an organization."""
        return await self.invoice_repo.list_by_org(org_id, pagination)

    # === Payments ===

    async def list_payments(
        self,
        org_id: str,
        pagination: PaginationParams,
    ) -> Tuple[List[Payment], int]:
        """List payments for an organization."""
        return await self.payment_repo.list_by_org(org_id, pagination)

    # === Quotas ===

    async def get_usage_quota(self, org_id: str) -> Optional[UsageQuota]:
        """Get usage quota for an organization."""
        return await self.quota_repo.get_by_org_id(org_id)

    async def check_quota(
        self,
        org_id: str,
        request: QuotaCheckRequest,
    ) -> QuotaCheckResponse:
        """Check quota availability."""
        return await self.quota_manager.check_quota(
            org_id,
            request.quota_type,
            request.amount,
        )

    # === Pricing ===

    async def get_pricing(self) -> PricingResponse:
        """Get pricing information for all tiers."""
        tiers = []
        for tier in SubscriptionTier:
            pricing = get_tier_pricing(tier)
            quotas = get_quota_limits(tier)
            features = get_tier_features(tier)

            tiers.append(PricingTier(
                tier=tier.value,
                name=pricing["name"],
                description=pricing["description"],
                price_monthly_cents=pricing["price_monthly_cents"],
                price_yearly_cents=pricing["price_yearly_cents"],
                price_monthly_dollars=pricing["price_monthly_dollars"],
                price_yearly_dollars=pricing["price_yearly_dollars"],
                yearly_savings_percent=pricing["yearly_savings_percent"],
                features=TierFeatures(**{k: v for k, v in features.items() if k in TierFeatures.model_fields}),
                quotas=TierQuotas(
                    monthly_tokens=quotas["monthly_token_limit"],
                    max_documents=quotas["max_documents"],
                    storage_gb=quotas["storage_limit_bytes"] / (1024 * 1024 * 1024),
                    daily_queries=quotas["daily_query_limit"],
                    max_members=quotas["max_members"],
                ),
                is_popular=pricing.get("is_popular", False),
            ))

        return PricingResponse(
            tiers=tiers,
            currency="usd",
            trial_days=DEFAULT_TRIAL_DAYS,
        )

    # === Helper Methods ===

    def _calculate_period_end(self, start: datetime, interval: BillingInterval) -> datetime:
        """Calculate billing period end date."""
        from datetime import timedelta

        if isinstance(interval, str):
            interval = BillingInterval(interval)

        if interval == BillingInterval.YEARLY:
            # Add 1 year
            try:
                return start.replace(year=start.year + 1)
            except ValueError:
                # Feb 29 edge case
                return start.replace(year=start.year + 1, day=28)
        else:
            # Add 1 month
            month = start.month + 1
            year = start.year
            if month > 12:
                month = 1
                year += 1
            try:
                return start.replace(year=year, month=month)
            except ValueError:
                # Day doesn't exist in next month
                return start.replace(year=year, month=month, day=28)

    async def _publish_event(self, event: Any) -> None:
        """Publish domain event if event bus is available."""
        if self.event_bus:
            try:
                await self.event_bus.publish_async(event)
            except Exception as e:
                logger.error(
                    "event_publish_failed",
                    event_type=event.event_type,
                    error=str(e),
                )
