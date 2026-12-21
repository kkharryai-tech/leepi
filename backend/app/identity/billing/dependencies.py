"""
FastAPI dependency injection for the billing module.

Provides dependencies for accessing billing services, repositories,
and authorization checks. This is the CENTRAL MODULE for all tier/quota operations.

ALL tier lookups should use get_tier_context() from this module.
"""

from dataclasses import dataclass
from typing import Optional, Dict, Any

from fastapi import Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database.connection import get_db
from app.platform.config import get_settings
from app.identity.tenants.models import Organization, SubscriptionTier
from app.identity.billing.repository import (
    SubscriptionRepository,
    PaymentRepository,
    InvoiceRepository,
    UsageQuotaRepository,
    StripeCustomerRepository,
    PaymentMethodRepository,
)
from app.identity.billing.service import BillingService
from app.identity.billing.stripe.client import StripeClient, MockStripeClient
from app.identity.billing.quotas.manager import QuotaManager
from app.identity.billing.quotas.limits import get_quota_limits, get_tier_features
from app.identity.billing.models import Subscription, SubscriptionStatus


settings = get_settings()


# =============================================================================
# Tier Context — Central Tier Resolution (Single Source of Truth)
# =============================================================================

from app.platform.logging import get_logger
from functools import lru_cache
from time import time

logger = get_logger(__name__)

# Request-scoped tier cache (cleared per-request, TTL for background tasks)
_tier_cache: Dict[str, tuple] = {}  # {org_id: (TierContext, timestamp)}
_CACHE_TTL_SECONDS = 60  # 1 minute TTL for background tasks


@dataclass(frozen=True)
class TierContext:
    """
    Immutable tier context for the current request.
    
    All tier-related information is resolved once and available here.
    Use this instead of manual tier lookups throughout the codebase.
    
    Performance:
        - Single DB call per organization per request
        - Quotas/features are in-memory lookups (no additional DB calls)
        - Request-level caching prevents duplicate lookups
    """
    org_id: str
    tier: SubscriptionTier
    tier_value: str  # "free", "starter", "pro", "business"
    quotas: Dict[str, Any]
    features: Dict[str, bool]


def _build_tier_context(org_id: str, tier_value: str) -> TierContext:
    """Build TierContext from tier value string."""
    try:
        tier = SubscriptionTier(tier_value)
    except ValueError:
        logger.warning(
            f"Invalid tier value '{tier_value}' for org {org_id}, defaulting to FREE"
        )
        tier = SubscriptionTier.FREE
        tier_value = "free"
    
    return TierContext(
        org_id=org_id,
        tier=tier,
        tier_value=tier_value,
        quotas=get_quota_limits(tier),
        features=get_tier_features(tier),
    )


def _get_cached_context(org_id: str) -> Optional[TierContext]:
    """Get cached tier context if still valid."""
    if org_id in _tier_cache:
        ctx, timestamp = _tier_cache[org_id]
        if time() - timestamp < _CACHE_TTL_SECONDS:
            logger.debug(f"Tier cache HIT for org {org_id}: {ctx.tier_value}")
            return ctx
        else:
            # Cache expired
            del _tier_cache[org_id]
    return None


def _set_cached_context(org_id: str, ctx: TierContext) -> None:
    """Cache tier context with timestamp."""
    _tier_cache[org_id] = (ctx, time())
    logger.debug(f"Tier cache SET for org {org_id}: {ctx.tier_value}")


def get_tier_context_sync(org_id: str, db: Session) -> TierContext:
    """
    Synchronously get tier context for an organization.
    
    This is the ONLY place tier resolution should happen.
    All modules should import and use this function.
    
    Performance:
        - 1 DB call (SELECT subscription_tier WHERE id = org_id)
        - Request-level caching prevents duplicate calls
    
    Args:
        org_id: Organization ID
        db: Database session
        
    Returns:
        TierContext with resolved tier, quotas, and features
        Falls back to FREE tier on any error
    """
    # Check cache first
    cached = _get_cached_context(org_id)
    if cached:
        return cached
    
    try:
        logger.debug(f"Fetching tier for org {org_id}")
        result = db.execute(
            select(Organization.subscription_tier).where(Organization.id == org_id)
        )
        tier_value = result.scalar_one_or_none() or "free"
        
        ctx = _build_tier_context(org_id, tier_value)
        _set_cached_context(org_id, ctx)
        
        logger.debug(f"Tier resolved for org {org_id}: {tier_value}")
        return ctx
        
    except Exception as e:
        logger.error(
            f"Failed to fetch tier for org {org_id}: {e}. "
            f"Falling back to FREE tier.",
            exc_info=True
        )
        # Return safe default on any DB error
        return _build_tier_context(org_id, "free")


async def get_tier_context_async(org_id: str, db) -> TierContext:
    """
    Async version of get_tier_context for async endpoints.
    
    Performance:
        - 1 DB call (SELECT subscription_tier WHERE id = org_id)
        - Request-level caching prevents duplicate calls
    
    Args:
        org_id: Organization ID
        db: AsyncSession
        
    Returns:
        TierContext with resolved tier, quotas, and features
        Falls back to FREE tier on any error
    """
    # Check cache first
    cached = _get_cached_context(org_id)
    if cached:
        return cached
    
    try:
        logger.debug(f"Fetching tier for org {org_id} (async)")
        result = await db.execute(
            select(Organization.subscription_tier).where(Organization.id == org_id)
        )
        tier_value = result.scalar_one_or_none() or "free"
        
        ctx = _build_tier_context(org_id, tier_value)
        _set_cached_context(org_id, ctx)
        
        logger.debug(f"Tier resolved for org {org_id}: {tier_value}")
        return ctx
        
    except Exception as e:
        logger.error(
            f"Failed to fetch tier for org {org_id}: {e}. "
            f"Falling back to FREE tier.",
            exc_info=True
        )
        # Return safe default on any DB error
        return _build_tier_context(org_id, "free")


async def get_subscription_repository(
    db: AsyncSession = Depends(get_db),
) -> SubscriptionRepository:
    """Get subscription repository."""
    return SubscriptionRepository(db)


async def get_payment_repository(
    db: AsyncSession = Depends(get_db),
) -> PaymentRepository:
    """Get payment repository."""
    return PaymentRepository(db)


async def get_invoice_repository(
    db: AsyncSession = Depends(get_db),
) -> InvoiceRepository:
    """Get invoice repository."""
    return InvoiceRepository(db)


async def get_quota_repository(
    db: AsyncSession = Depends(get_db),
) -> UsageQuotaRepository:
    """Get usage quota repository."""
    return UsageQuotaRepository(db)


async def get_customer_repository(
    db: AsyncSession = Depends(get_db),
) -> StripeCustomerRepository:
    """Get Stripe customer repository."""
    return StripeCustomerRepository(db)


async def get_payment_method_repository(
    db: AsyncSession = Depends(get_db),
) -> PaymentMethodRepository:
    """Get payment method repository."""
    return PaymentMethodRepository(db)


def get_stripe_client() -> Optional[StripeClient]:
    """
    Get Stripe client.

    Returns None if Stripe is not configured, allowing for
    testing without Stripe integration.
    """
    stripe_key = getattr(settings, "stripe_secret_key", None)
    webhook_secret = getattr(settings, "stripe_webhook_secret", None)

    if stripe_key and webhook_secret:
        try:
            return StripeClient(
                api_key=stripe_key,
                webhook_secret=webhook_secret,
            )
        except ImportError:
            # Stripe SDK not installed
            return None
    return None


def get_mock_stripe_client() -> MockStripeClient:
    """Get mock Stripe client for testing."""
    return MockStripeClient()


def get_quota_manager(
    quota_repo: UsageQuotaRepository = Depends(get_quota_repository),
) -> QuotaManager:
    """Get quota manager."""
    return QuotaManager(quota_repo=quota_repo)


def get_billing_service(
    subscription_repo: SubscriptionRepository = Depends(get_subscription_repository),
    payment_repo: PaymentRepository = Depends(get_payment_repository),
    invoice_repo: InvoiceRepository = Depends(get_invoice_repository),
    quota_repo: UsageQuotaRepository = Depends(get_quota_repository),
    customer_repo: StripeCustomerRepository = Depends(get_customer_repository),
    payment_method_repo: PaymentMethodRepository = Depends(get_payment_method_repository),
    stripe_client: Optional[StripeClient] = Depends(get_stripe_client),
) -> BillingService:
    """
    Get billing service with all dependencies.

    The service is created with actual Stripe client if configured,
    otherwise None (for development/testing).
    """
    return BillingService(
        subscription_repo=subscription_repo,
        payment_repo=payment_repo,
        invoice_repo=invoice_repo,
        quota_repo=quota_repo,
        customer_repo=customer_repo,
        payment_method_repo=payment_method_repo,
        stripe_client=stripe_client,
    )


async def get_current_subscription(
    org_id: str,
    service: BillingService = Depends(get_billing_service),
) -> Subscription:
    """
    Get the current subscription for an organization.

    Raises HTTPException if subscription not found.
    """
    subscription = await service.get_subscription(org_id)
    if not subscription:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Subscription not found",
        )
    return subscription


async def require_active_subscription(
    org_id: str,
    service: BillingService = Depends(get_billing_service),
) -> Subscription:
    """
    Require an active subscription.

    Raises HTTPException if subscription is not active or trialing.
    """
    subscription = await service.get_subscription(org_id)
    if not subscription:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="No subscription found",
        )

    if not subscription.is_active:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=f"Subscription is {subscription.status}. An active subscription is required.",
        )

    return subscription


async def require_paid_subscription(
    org_id: str,
    service: BillingService = Depends(get_billing_service),
) -> Subscription:
    """
    Require a paid (non-free) subscription.

    Raises HTTPException if on free tier.
    """
    subscription = await require_active_subscription(org_id, service)

    from app.identity.tenants.models import SubscriptionTier
    if subscription.tier == SubscriptionTier.FREE.value:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="This feature requires a paid subscription",
        )

    return subscription


def require_feature(feature: str):
    """
    Dependency factory to require a specific feature.

    Usage:
        @router.get("/protected")
        async def protected_endpoint(
            _: None = Depends(require_feature("api_access")),
        ):
            ...
    """
    async def _check_feature(
        org_id: str,
        quota_manager: QuotaManager = Depends(get_quota_manager),
    ) -> None:
        has_feature = await quota_manager.has_feature(org_id, feature)
        if not has_feature:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Feature '{feature}' requires a higher subscription tier",
            )

    return _check_feature


def require_quota(quota_type: str, amount: int = 1):
    """
    Dependency factory to check and consume quota.

    Usage:
        @router.post("/query")
        async def execute_query(
            _: None = Depends(require_quota("queries", 1)),
        ):
            ...
    """
    async def _check_quota(
        org_id: str,
        quota_manager: QuotaManager = Depends(get_quota_manager),
    ) -> None:
        from app.identity.billing.schemas import QuotaType

        success, error = await quota_manager.check_and_consume(
            org_id,
            QuotaType(quota_type),
            amount,
        )
        if not success:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=error or f"Quota exceeded for {quota_type}",
            )

    return _check_quota
