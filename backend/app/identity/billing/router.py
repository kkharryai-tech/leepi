"""
FastAPI router for the billing module.

Provides REST API endpoints for subscription management, payments,
invoices, quotas, and Stripe integration.
"""

import structlog
from typing import List
from cachetools import TTLCache
from fastapi import APIRouter, Depends, HTTPException, status, Request, Header

from app.identity.auth.dependencies import get_current_user, CurrentUser
from app.identity.billing.service import BillingService
from app.identity.billing.dependencies import (
    get_billing_service,
    get_current_subscription,
    require_active_subscription,
)
from app.identity.billing.schemas import (
    SubscriptionCreate,
    SubscriptionResponse,
    TierChangeRequest,
    SubscriptionCancelRequest,
    PaymentResponse,
    PaymentListResponse,
    InvoiceResponse,
    InvoiceListResponse,
    UsageQuotaResponse,
    QuotaCheckRequest,
    QuotaCheckResponse,
    CreateCheckoutSessionRequest,
    CreateCheckoutSessionResponse,
    CreatePortalSessionRequest,
    CreatePortalSessionResponse,
    PaymentMethodCreate,
    PaymentMethodResponse,
    PaymentMethodListResponse,
    PricingResponse,
    PaginationParams,
)
from app.identity.billing.stripe.webhooks import StripeWebhookHandler
from app.identity.billing.stripe.client import StripeClient
from app.identity.billing.repository import (
    SubscriptionRepository,
    PaymentRepository,
    InvoiceRepository,
)

logger = structlog.get_logger(__name__)

# Stripe webhook idempotency — TTL cache tracks processed event IDs for 24h
_processed_webhook_events: TTLCache = TTLCache(maxsize=10000, ttl=86400)

router = APIRouter(prefix="/api/v1/billing", tags=["billing"])


# === Subscription Endpoints ===

@router.get(
    "/subscription",
    response_model=SubscriptionResponse,
    summary="Get current subscription",
)
async def get_subscription(
    current_user: CurrentUser,
    service: BillingService = Depends(get_billing_service),
):
    """Get the current subscription for an organization."""
    org_id = current_user.org_id
    subscription = await service.get_subscription(org_id)
    if not subscription:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Subscription not found",
        )
    return SubscriptionResponse.model_validate(subscription)


@router.post(
    "/subscription",
    response_model=SubscriptionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create subscription",
)
async def create_subscription(
    request: SubscriptionCreate,
    current_user: CurrentUser,
    service: BillingService = Depends(get_billing_service),
):
    """Create a new subscription for an organization."""
    org_id = current_user.org_id
    user_id = current_user.id
    subscription = await service.create_subscription(org_id, request, user_id)
    return SubscriptionResponse.model_validate(subscription)


@router.post(
    "/subscription/upgrade",
    response_model=SubscriptionResponse,
    summary="Upgrade subscription",
)
async def upgrade_subscription(
    request: TierChangeRequest,
    current_user: CurrentUser,
    service: BillingService = Depends(get_billing_service),
):
    """Upgrade subscription to a higher tier."""
    from app.identity.billing.quotas.limits import compare_tiers
    from app.identity.tenants.models import SubscriptionTier

    org_id = current_user.org_id
    user_id = current_user.id
    subscription = await service.get_subscription(org_id)
    if not subscription:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Subscription not found",
        )

    change_type = compare_tiers(
        SubscriptionTier(subscription.tier),
        request.new_tier,
    )
    if change_type != "upgrade":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New tier must be higher than current tier for upgrade",
        )

    updated = await service.change_tier(org_id, request, user_id)
    return SubscriptionResponse.model_validate(updated)


@router.post(
    "/subscription/downgrade",
    response_model=SubscriptionResponse,
    summary="Downgrade subscription",
)
async def downgrade_subscription(
    request: TierChangeRequest,
    current_user: CurrentUser,
    service: BillingService = Depends(get_billing_service),
):
    """Downgrade subscription to a lower tier."""
    from app.identity.billing.quotas.limits import compare_tiers
    from app.identity.tenants.models import SubscriptionTier

    org_id = current_user.org_id
    user_id = current_user.id
    subscription = await service.get_subscription(org_id)
    if not subscription:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Subscription not found",
        )

    change_type = compare_tiers(
        SubscriptionTier(subscription.tier),
        request.new_tier,
    )
    if change_type != "downgrade":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New tier must be lower than current tier for downgrade",
        )

    try:
        updated = await service.change_tier(org_id, request, user_id)
        return SubscriptionResponse.model_validate(updated)
    except ValueError as e:
        logger.warning(f"billing_downgrade_failed error={e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Subscription downgrade failed",
        )


@router.post(
    "/subscription/cancel",
    response_model=SubscriptionResponse,
    summary="Cancel subscription",
)
async def cancel_subscription(
    request: SubscriptionCancelRequest,
    current_user: CurrentUser,
    service: BillingService = Depends(get_billing_service),
):
    """Cancel the subscription."""
    org_id = current_user.org_id
    user_id = current_user.id
    try:
        subscription = await service.cancel_subscription(org_id, request, user_id)
        return SubscriptionResponse.model_validate(subscription)
    except ValueError as e:
        logger.warning(f"billing_cancel_failed error={e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Subscription cancellation failed",
        )


@router.post(
    "/subscription/reactivate",
    response_model=SubscriptionResponse,
    summary="Reactivate subscription",
)
async def reactivate_subscription(
    current_user: CurrentUser,
    service: BillingService = Depends(get_billing_service),
):
    """Reactivate a canceled subscription."""
    org_id = current_user.org_id
    user_id = current_user.id
    try:
        subscription = await service.reactivate_subscription(org_id, user_id)
        return SubscriptionResponse.model_validate(subscription)
    except ValueError as e:
        logger.warning(f"billing_reactivate_failed error={e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Subscription reactivation failed",
        )


# === Checkout and Portal Endpoints ===

@router.post(
    "/checkout/session",
    response_model=CreateCheckoutSessionResponse,
    summary="Create checkout session",
)
async def create_checkout_session(
    request: CreateCheckoutSessionRequest,
    current_user: CurrentUser,
    service: BillingService = Depends(get_billing_service),
):
    """Create a Stripe Checkout session for subscription purchase."""
    org_id = current_user.org_id
    user_id = current_user.id
    try:
        return await service.create_checkout_session(org_id, request, user_id)
    except ValueError as e:
        logger.warning(f"billing_checkout_failed error={e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to create checkout session",
        )


@router.post(
    "/portal/session",
    response_model=CreatePortalSessionResponse,
    summary="Create portal session",
)
async def create_portal_session(
    request: CreatePortalSessionRequest,
    current_user: CurrentUser,
    service: BillingService = Depends(get_billing_service),
):
    """Create a Stripe Customer Portal session for managing billing."""
    org_id = current_user.org_id
    try:
        return await service.create_portal_session(org_id, request)
    except ValueError as e:
        logger.warning(f"billing_portal_failed error={e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to create portal session",
        )


# === Payment Method Endpoints ===

@router.get(
    "/payment-methods",
    response_model=PaymentMethodListResponse,
    summary="List payment methods",
)
async def list_payment_methods(
    current_user: CurrentUser,
    service: BillingService = Depends(get_billing_service),
):
    """List all payment methods for an organization."""
    org_id = current_user.org_id
    methods = await service.list_payment_methods(org_id)
    default_id = None
    for m in methods:
        if m.is_default:
            default_id = m.id
            break

    return PaymentMethodListResponse(
        payment_methods=[PaymentMethodResponse.model_validate(m) for m in methods],
        default_id=default_id,
    )


@router.post(
    "/payment-methods",
    response_model=PaymentMethodResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Add payment method",
)
async def add_payment_method(
    request: PaymentMethodCreate,
    current_user: CurrentUser,
    service: BillingService = Depends(get_billing_service),
):
    """Add a new payment method."""
    org_id = current_user.org_id
    user_id = current_user.id
    method = await service.add_payment_method(org_id, request, user_id)
    return PaymentMethodResponse.model_validate(method)


@router.delete(
    "/payment-methods/{payment_method_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Remove payment method",
)
async def remove_payment_method(
    payment_method_id: str,
    current_user: CurrentUser,
    service: BillingService = Depends(get_billing_service),
):
    """Remove a payment method."""
    org_id = current_user.org_id
    user_id = current_user.id
    try:
        await service.remove_payment_method(org_id, payment_method_id, user_id)
    except ValueError as e:
        logger.warning(f"billing_remove_payment_method_failed error={e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to remove payment method",
        )


@router.post(
    "/payment-methods/{payment_method_id}/default",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Set default payment method",
)
async def set_default_payment_method(
    payment_method_id: str,
    current_user: CurrentUser,
    service: BillingService = Depends(get_billing_service),
):
    """Set a payment method as the default."""
    org_id = current_user.org_id
    user_id = current_user.id
    try:
        await service.set_default_payment_method(org_id, payment_method_id, user_id)
    except ValueError as e:
        logger.warning(f"billing_set_default_payment_failed error={e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to set default payment method",
        )


# === Invoice Endpoints ===

@router.get(
    "/invoices",
    response_model=InvoiceListResponse,
    summary="List invoices",
)
async def list_invoices(
    current_user: CurrentUser,
    page: int = 1,
    page_size: int = 20,
    service: BillingService = Depends(get_billing_service),
):
    """List invoices for an organization."""
    org_id = current_user.org_id
    pagination = PaginationParams(page=page, page_size=page_size)
    invoices, total = await service.list_invoices(org_id, pagination)
    return InvoiceListResponse(
        invoices=[InvoiceResponse.model_validate(i) for i in invoices],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/invoices/{invoice_id}",
    response_model=InvoiceResponse,
    summary="Get invoice",
)
async def get_invoice(
    invoice_id: str,
    current_user: CurrentUser,
    service: BillingService = Depends(get_billing_service),
):
    """Get a specific invoice."""
    org_id = current_user.org_id
    invoice = await service.get_invoice(org_id, invoice_id)
    if not invoice:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Invoice not found",
        )
    return InvoiceResponse.model_validate(invoice)


# === Payment Endpoints ===

@router.get(
    "/payments",
    response_model=PaymentListResponse,
    summary="List payments",
)
async def list_payments(
    current_user: CurrentUser,
    page: int = 1,
    page_size: int = 20,
    service: BillingService = Depends(get_billing_service),
):
    """List payments for an organization."""
    org_id = current_user.org_id
    pagination = PaginationParams(page=page, page_size=page_size)
    payments, total = await service.list_payments(org_id, pagination)
    return PaymentListResponse(
        payments=[PaymentResponse.model_validate(p) for p in payments],
        total=total,
        page=page,
        page_size=page_size,
    )


# === Quota Endpoints ===

@router.get(
    "/quota",
    response_model=UsageQuotaResponse,
    summary="Get usage quota",
)
async def get_usage_quota(
    current_user: CurrentUser,
    service: BillingService = Depends(get_billing_service),
):
    """Get usage quota for an organization."""
    org_id = current_user.org_id
    quota = await service.get_usage_quota(org_id)
    if not quota:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Quota not found",
        )
    return UsageQuotaResponse.model_validate(quota)


@router.post(
    "/quota/check",
    response_model=QuotaCheckResponse,
    summary="Check quota",
)
async def check_quota(
    request: QuotaCheckRequest,
    current_user: CurrentUser,
    service: BillingService = Depends(get_billing_service),
):
    """Check if quota is available for an operation."""
    org_id = current_user.org_id
    return await service.check_quota(org_id, request)


# === Pricing Endpoint ===

@router.get(
    "/pricing",
    response_model=PricingResponse,
    summary="Get pricing",
)
async def get_pricing(
    service: BillingService = Depends(get_billing_service),
):
    """Get pricing information for all subscription tiers."""
    return await service.get_pricing()


# === Stripe Webhook Endpoint ===

@router.post(
    "/webhooks/stripe",
    include_in_schema=False,
)
async def stripe_webhook(
    request: Request,
    stripe_signature: str = Header(None, alias="Stripe-Signature"),
    service: BillingService = Depends(get_billing_service),
):
    """
    Handle Stripe webhook events.

    This endpoint receives events from Stripe and updates local state accordingly.
    """
    if not stripe_signature:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing Stripe-Signature header",
        )

    payload = await request.body()

    # Get Stripe client to verify webhook
    from app.identity.billing.dependencies import get_stripe_client
    stripe_client = get_stripe_client()
    if not stripe_client:
        logger.warning("stripe_webhook_ignored", reason="Stripe not configured")
        return {"status": "ignored", "reason": "Stripe not configured"}

    try:
        event = stripe_client.construct_webhook_event(payload, stripe_signature)
    except ValueError as e:
        logger.error("stripe_webhook_invalid", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid webhook signature",
        )

    # Idempotency check — skip already-processed events
    event_id = event.get("id")
    if event_id and event_id in _processed_webhook_events:
        logger.info("stripe_webhook_duplicate_skipped", event_id=event_id)
        return {"status": "duplicate", "event_type": event.get("type")}

    # Create webhook handler
    from app.identity.billing.dependencies import (
        get_subscription_repository,
        get_payment_repository,
        get_invoice_repository,
    )
    from app.platform.database.connection import get_async_db_context

    async with get_async_db_context() as db:
        handler = StripeWebhookHandler(
            subscription_repo=SubscriptionRepository(db),
            payment_repo=PaymentRepository(db),
            invoice_repo=InvoiceRepository(db),
        )

        try:
            await handler.handle_event(event)
            # Mark as processed after successful handling
            if event_id:
                _processed_webhook_events[event_id] = True
            return {"status": "success", "event_type": event.get("type")}
        except Exception as e:
            logger.error(
                "stripe_webhook_handler_failed",
                event_type=event.get("type"),
                error=str(e),
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Webhook processing failed",
            )
