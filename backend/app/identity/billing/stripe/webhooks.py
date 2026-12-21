"""
Stripe webhook handler.

Processes incoming Stripe webhook events and updates local state.
"""

import structlog
from datetime import datetime
from typing import Optional, Dict, Any, Protocol, Set

from app.identity.billing.models import (
    Subscription,
    SubscriptionStatus,
    Payment,
    PaymentStatus,
    Invoice,
    InvoiceStatus,
)
from app.identity.billing.events import (
    SubscriptionCreated,
    SubscriptionTierChanged,
    SubscriptionCanceled,
    SubscriptionReactivated,
    SubscriptionRenewed,
    SubscriptionPastDue,
    PaymentSucceeded,
    PaymentFailed,
    PaymentRefunded,
    InvoiceCreated,
    InvoicePaid,
    InvoicePaymentFailed,
)

logger = structlog.get_logger(__name__)


class ISubscriptionRepository(Protocol):
    """Protocol for subscription repository."""
    async def get_by_stripe_id(self, stripe_subscription_id: str) -> Optional[Subscription]: ...
    async def update(self, subscription: Subscription) -> Subscription: ...


class IPaymentRepository(Protocol):
    """Protocol for payment repository."""
    async def get_by_stripe_payment_intent_id(self, stripe_id: str) -> Optional[Payment]: ...
    async def create(self, payment: Payment) -> Payment: ...
    async def update(self, payment: Payment) -> Payment: ...


class IInvoiceRepository(Protocol):
    """Protocol for invoice repository."""
    async def get_by_stripe_id(self, stripe_invoice_id: str) -> Optional[Invoice]: ...
    async def create(self, invoice: Invoice) -> Invoice: ...
    async def update(self, invoice: Invoice) -> Invoice: ...


class IEventBus(Protocol):
    """Protocol for event bus."""
    async def publish(self, event: Any) -> None: ...


class StripeWebhookHandler:
    """
    Handles Stripe webhook events.

    Processes various Stripe events and updates local database state.
    """

    # Supported event types
    SUPPORTED_EVENTS: Set[str] = {
        # Subscription events
        "customer.subscription.created",
        "customer.subscription.updated",
        "customer.subscription.deleted",
        "customer.subscription.trial_will_end",
        "customer.subscription.paused",
        "customer.subscription.resumed",
        # Invoice events
        "invoice.created",
        "invoice.paid",
        "invoice.payment_failed",
        "invoice.upcoming",
        "invoice.finalized",
        # Payment intent events
        "payment_intent.succeeded",
        "payment_intent.payment_failed",
        # Charge events
        "charge.refunded",
        "charge.dispute.created",
        # Customer events
        "customer.updated",
        "customer.deleted",
        # Payment method events
        "payment_method.attached",
        "payment_method.detached",
        "payment_method.updated",
    }

    def __init__(
        self,
        subscription_repo: ISubscriptionRepository,
        payment_repo: IPaymentRepository,
        invoice_repo: IInvoiceRepository,
        event_bus: Optional[IEventBus] = None,
    ):
        """
        Initialize webhook handler.

        Args:
            subscription_repo: Subscription repository
            payment_repo: Payment repository
            invoice_repo: Invoice repository
            event_bus: Optional event bus for publishing domain events
        """
        self.subscription_repo = subscription_repo
        self.payment_repo = payment_repo
        self.invoice_repo = invoice_repo
        self.event_bus = event_bus

    async def handle_event(self, event: Dict[str, Any]) -> bool:
        """
        Handle a Stripe webhook event.

        Args:
            event: Stripe event object

        Returns:
            True if event was handled successfully
        """
        event_type = event.get("type", "")
        event_id = event.get("id", "")

        logger.info("webhook_event_received", event_type=event_type, event_id=event_id)

        if event_type not in self.SUPPORTED_EVENTS:
            logger.info("webhook_event_ignored", event_type=event_type)
            return True  # Not an error, just not handled

        # Get handler method
        handler_name = f"_handle_{event_type.replace('.', '_')}"
        handler = getattr(self, handler_name, None)

        if not handler:
            logger.warning("webhook_handler_not_found", event_type=event_type)
            return True

        try:
            data_object = event.get("data", {}).get("object", {})
            await handler(data_object, event)
            logger.info("webhook_event_handled", event_type=event_type, event_id=event_id)
            return True
        except Exception as e:
            logger.error(
                "webhook_handler_failed",
                event_type=event_type,
                event_id=event_id,
                error=str(e),
            )
            raise

    # === Subscription Handlers ===

    async def _handle_customer_subscription_created(
        self,
        subscription: Dict[str, Any],
        event: Dict[str, Any],
    ) -> None:
        """Handle subscription.created event."""
        stripe_sub_id = subscription.get("id")
        status = subscription.get("status")
        customer_id = subscription.get("customer")

        logger.info(
            "stripe_subscription_created",
            stripe_sub_id=stripe_sub_id,
            status=status,
            customer_id=customer_id,
        )

        # Emit domain event
        await self._publish_event(SubscriptionCreated(
            metadata={"stripe_subscription_id": stripe_sub_id},
        ))

    async def _handle_customer_subscription_updated(
        self,
        subscription: Dict[str, Any],
        event: Dict[str, Any],
    ) -> None:
        """Handle subscription.updated event."""
        stripe_sub_id = subscription.get("id")
        status = subscription.get("status")
        cancel_at_period_end = subscription.get("cancel_at_period_end", False)

        # Find local subscription
        local_sub = await self.subscription_repo.get_by_stripe_id(stripe_sub_id)
        if not local_sub:
            logger.warning("local_subscription_not_found", stripe_sub_id=stripe_sub_id)
            return

        # Map Stripe status to local status
        status_map = {
            "active": SubscriptionStatus.ACTIVE,
            "trialing": SubscriptionStatus.TRIALING,
            "past_due": SubscriptionStatus.PAST_DUE,
            "canceled": SubscriptionStatus.CANCELED,
            "unpaid": SubscriptionStatus.UNPAID,
            "incomplete": SubscriptionStatus.INCOMPLETE,
            "incomplete_expired": SubscriptionStatus.INCOMPLETE_EXPIRED,
            "paused": SubscriptionStatus.PAUSED,
        }

        old_status = local_sub.status
        new_status = status_map.get(status, SubscriptionStatus.ACTIVE)

        # Update local subscription
        local_sub.status = new_status.value
        local_sub.cancel_at_period_end = cancel_at_period_end

        # Update billing period
        current_period_start = subscription.get("current_period_start")
        current_period_end = subscription.get("current_period_end")
        if current_period_start:
            local_sub.billing_period_start = datetime.fromtimestamp(current_period_start)
        if current_period_end:
            local_sub.billing_period_end = datetime.fromtimestamp(current_period_end)

        await self.subscription_repo.update(local_sub)

        logger.info(
            "subscription_status_updated",
            stripe_sub_id=stripe_sub_id,
            old_status=old_status,
            new_status=new_status.value,
        )

        # Emit appropriate event based on status change
        if new_status == SubscriptionStatus.PAST_DUE:
            await self._publish_event(SubscriptionPastDue(
                org_id=local_sub.org_id,
                subscription_id=local_sub.id,
                tier=local_sub.tier,
            ))
        elif new_status == SubscriptionStatus.CANCELED:
            await self._publish_event(SubscriptionCanceled(
                org_id=local_sub.org_id,
                subscription_id=local_sub.id,
                tier=local_sub.tier,
                immediate=True,
            ))

    async def _handle_customer_subscription_deleted(
        self,
        subscription: Dict[str, Any],
        event: Dict[str, Any],
    ) -> None:
        """Handle subscription.deleted event."""
        stripe_sub_id = subscription.get("id")

        local_sub = await self.subscription_repo.get_by_stripe_id(stripe_sub_id)
        if not local_sub:
            return

        local_sub.status = SubscriptionStatus.CANCELED.value
        local_sub.canceled_at = datetime.utcnow()
        await self.subscription_repo.update(local_sub)

        await self._publish_event(SubscriptionCanceled(
            org_id=local_sub.org_id,
            subscription_id=local_sub.id,
            tier=local_sub.tier,
            immediate=True,
        ))

    async def _handle_customer_subscription_trial_will_end(
        self,
        subscription: Dict[str, Any],
        event: Dict[str, Any],
    ) -> None:
        """Handle subscription.trial_will_end event (3 days before trial ends)."""
        stripe_sub_id = subscription.get("id")
        trial_end = subscription.get("trial_end")

        logger.info(
            "subscription_trial_ending",
            stripe_sub_id=stripe_sub_id,
            trial_end=trial_end,
        )

    # === Invoice Handlers ===

    async def _handle_invoice_created(
        self,
        invoice: Dict[str, Any],
        event: Dict[str, Any],
    ) -> None:
        """Handle invoice.created event."""
        stripe_invoice_id = invoice.get("id")
        subscription_id = invoice.get("subscription")
        amount_due = invoice.get("amount_due", 0)

        logger.info(
            "stripe_invoice_created",
            stripe_invoice_id=stripe_invoice_id,
            amount_due=amount_due,
        )

        await self._publish_event(InvoiceCreated(
            metadata={"stripe_invoice_id": stripe_invoice_id},
            total_cents=amount_due,
        ))

    async def _handle_invoice_paid(
        self,
        invoice: Dict[str, Any],
        event: Dict[str, Any],
    ) -> None:
        """Handle invoice.paid event."""
        stripe_invoice_id = invoice.get("id")
        amount_paid = invoice.get("amount_paid", 0)

        # Find or create local invoice
        local_invoice = await self.invoice_repo.get_by_stripe_id(stripe_invoice_id)
        if local_invoice:
            local_invoice.status = InvoiceStatus.PAID.value
            local_invoice.paid_at = datetime.utcnow()
            local_invoice.amount_paid_cents = amount_paid
            local_invoice.amount_due_cents = 0
            await self.invoice_repo.update(local_invoice)

        await self._publish_event(InvoicePaid(
            metadata={"stripe_invoice_id": stripe_invoice_id},
            total_cents=amount_paid,
        ))

    async def _handle_invoice_payment_failed(
        self,
        invoice: Dict[str, Any],
        event: Dict[str, Any],
    ) -> None:
        """Handle invoice.payment_failed event."""
        stripe_invoice_id = invoice.get("id")
        attempt_count = invoice.get("attempt_count", 1)
        next_attempt = invoice.get("next_payment_attempt")

        logger.warning(
            "invoice_payment_failed",
            stripe_invoice_id=stripe_invoice_id,
            attempt_count=attempt_count,
        )

        await self._publish_event(InvoicePaymentFailed(
            metadata={"stripe_invoice_id": stripe_invoice_id},
            attempt_count=attempt_count,
            next_attempt_at=datetime.fromtimestamp(next_attempt).isoformat() if next_attempt else None,
        ))

    # === Payment Intent Handlers ===

    async def _handle_payment_intent_succeeded(
        self,
        payment_intent: Dict[str, Any],
        event: Dict[str, Any],
    ) -> None:
        """Handle payment_intent.succeeded event."""
        stripe_pi_id = payment_intent.get("id")
        amount = payment_intent.get("amount", 0)
        currency = payment_intent.get("currency", "usd")

        logger.info(
            "payment_intent_succeeded",
            stripe_pi_id=stripe_pi_id,
            amount=amount,
        )

        # Find local payment
        local_payment = await self.payment_repo.get_by_stripe_payment_intent_id(stripe_pi_id)
        if local_payment:
            local_payment.status = PaymentStatus.SUCCEEDED.value
            charge_id = payment_intent.get("latest_charge")
            if charge_id:
                local_payment.stripe_charge_id = charge_id
            await self.payment_repo.update(local_payment)

            await self._publish_event(PaymentSucceeded(
                org_id=local_payment.org_id,
                payment_id=local_payment.id,
                subscription_id=local_payment.subscription_id,
                amount_cents=amount,
                currency=currency,
                stripe_payment_intent_id=stripe_pi_id,
            ))

    async def _handle_payment_intent_payment_failed(
        self,
        payment_intent: Dict[str, Any],
        event: Dict[str, Any],
    ) -> None:
        """Handle payment_intent.payment_failed event."""
        stripe_pi_id = payment_intent.get("id")
        amount = payment_intent.get("amount", 0)
        last_error = payment_intent.get("last_payment_error", {})
        error_code = last_error.get("code", "unknown")
        error_message = last_error.get("message", "Payment failed")

        logger.warning(
            "payment_intent_failed",
            stripe_pi_id=stripe_pi_id,
            error_code=error_code,
            error_message=error_message,
        )

        local_payment = await self.payment_repo.get_by_stripe_payment_intent_id(stripe_pi_id)
        if local_payment:
            local_payment.status = PaymentStatus.FAILED.value
            local_payment.failure_code = error_code
            local_payment.failure_message = error_message
            await self.payment_repo.update(local_payment)

            await self._publish_event(PaymentFailed(
                org_id=local_payment.org_id,
                payment_id=local_payment.id,
                subscription_id=local_payment.subscription_id,
                amount_cents=amount,
                failure_code=error_code,
                failure_reason=error_message,
            ))

    # === Charge Handlers ===

    async def _handle_charge_refunded(
        self,
        charge: Dict[str, Any],
        event: Dict[str, Any],
    ) -> None:
        """Handle charge.refunded event."""
        charge_id = charge.get("id")
        amount_refunded = charge.get("amount_refunded", 0)
        payment_intent_id = charge.get("payment_intent")

        logger.info(
            "charge_refunded",
            charge_id=charge_id,
            amount_refunded=amount_refunded,
        )

        if payment_intent_id:
            local_payment = await self.payment_repo.get_by_stripe_payment_intent_id(payment_intent_id)
            if local_payment:
                local_payment.refunded_amount_cents = amount_refunded
                local_payment.refunded_at = datetime.utcnow()
                if amount_refunded >= local_payment.amount_cents:
                    local_payment.status = PaymentStatus.REFUNDED.value
                else:
                    local_payment.status = PaymentStatus.PARTIALLY_REFUNDED.value
                await self.payment_repo.update(local_payment)

                await self._publish_event(PaymentRefunded(
                    org_id=local_payment.org_id,
                    payment_id=local_payment.id,
                    subscription_id=local_payment.subscription_id,
                    refund_amount_cents=amount_refunded,
                    original_amount_cents=local_payment.amount_cents,
                    is_partial=amount_refunded < local_payment.amount_cents,
                ))

    # === Customer Handlers ===

    async def _handle_customer_updated(
        self,
        customer: Dict[str, Any],
        event: Dict[str, Any],
    ) -> None:
        """Handle customer.updated event."""
        customer_id = customer.get("id")
        logger.info("stripe_customer_updated", customer_id=customer_id)

    async def _handle_customer_deleted(
        self,
        customer: Dict[str, Any],
        event: Dict[str, Any],
    ) -> None:
        """Handle customer.deleted event."""
        customer_id = customer.get("id")
        logger.info("stripe_customer_deleted", customer_id=customer_id)

    # === Payment Method Handlers ===

    async def _handle_payment_method_attached(
        self,
        payment_method: Dict[str, Any],
        event: Dict[str, Any],
    ) -> None:
        """Handle payment_method.attached event."""
        pm_id = payment_method.get("id")
        customer_id = payment_method.get("customer")
        pm_type = payment_method.get("type")
        logger.info(
            "payment_method_attached",
            pm_id=pm_id,
            customer_id=customer_id,
            type=pm_type,
        )

    async def _handle_payment_method_detached(
        self,
        payment_method: Dict[str, Any],
        event: Dict[str, Any],
    ) -> None:
        """Handle payment_method.detached event."""
        pm_id = payment_method.get("id")
        logger.info("payment_method_detached", pm_id=pm_id)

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
