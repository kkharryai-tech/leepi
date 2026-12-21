"""
Stripe client implementation.

Provides actual Stripe API interactions using the Stripe SDK.
"""

import structlog
from typing import Optional, Dict, Any, List

try:
    import stripe
    STRIPE_AVAILABLE = True
except ImportError:
    STRIPE_AVAILABLE = False
    stripe = None

logger = structlog.get_logger(__name__)


class StripeClient:
    """
    Stripe client implementation.

    Wraps the Stripe SDK to provide async-compatible operations.
    """

    def __init__(
        self,
        api_key: str,
        webhook_secret: str,
        api_version: str = "2023-10-16",
    ):
        """
        Initialize Stripe client.

        Args:
            api_key: Stripe secret API key
            webhook_secret: Stripe webhook signing secret
            api_version: Stripe API version
        """
        if not STRIPE_AVAILABLE:
            raise ImportError(
                "Stripe SDK not installed. Run: pip install stripe"
            )

        self.api_key = api_key
        self.webhook_secret = webhook_secret
        self.api_version = api_version

        # Configure Stripe
        stripe.api_key = api_key
        stripe.api_version = api_version

    # === Customer Operations ===

    async def create_customer(
        self,
        email: str,
        name: Optional[str] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Create a new Stripe customer."""
        try:
            customer = stripe.Customer.create(  # type: ignore[arg-type]
                email=email,
                name=name,
                metadata=metadata or {},
            )
            logger.info("stripe_customer_created", customer_id=customer.id, email=email)
            return customer.to_dict()
        except stripe.error.StripeError as e:
            logger.error("stripe_customer_create_failed", email=email, error=str(e))
            raise

    async def get_customer(self, customer_id: str) -> Optional[Dict[str, Any]]:
        """Get a Stripe customer by ID."""
        try:
            customer = stripe.Customer.retrieve(customer_id)
            return customer.to_dict()
        except stripe.error.InvalidRequestError:
            return None
        except stripe.error.StripeError as e:
            logger.error("stripe_customer_get_failed", customer_id=customer_id, error=str(e))
            raise

    async def update_customer(
        self,
        customer_id: str,
        email: Optional[str] = None,
        name: Optional[str] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Update a Stripe customer."""
        try:
            update_params = {}
            if email is not None:
                update_params["email"] = email
            if name is not None:
                update_params["name"] = name
            if metadata is not None:
                update_params["metadata"] = metadata

            customer = stripe.Customer.modify(customer_id, **update_params)  # type: ignore[arg-type]
            logger.info("stripe_customer_updated", customer_id=customer_id)
            return customer.to_dict()
        except stripe.error.StripeError as e:
            logger.error("stripe_customer_update_failed", customer_id=customer_id, error=str(e))
            raise

    async def delete_customer(self, customer_id: str) -> bool:
        """Delete a Stripe customer."""
        try:
            stripe.Customer.delete(customer_id)
            logger.info("stripe_customer_deleted", customer_id=customer_id)
            return True
        except stripe.error.StripeError as e:
            logger.error("stripe_customer_delete_failed", customer_id=customer_id, error=str(e))
            raise

    # === Subscription Operations ===

    async def create_subscription(
        self,
        customer_id: str,
        price_id: str,
        trial_period_days: Optional[int] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Create a new subscription."""
        try:
            params = {
                "customer": customer_id,
                "items": [{"price": price_id}],
                "metadata": metadata or {},
            }
            if trial_period_days:
                params["trial_period_days"] = trial_period_days

            subscription = stripe.Subscription.create(**params)  # type: ignore[arg-type]
            logger.info(
                "stripe_subscription_created",
                subscription_id=subscription.id,
                customer_id=customer_id,
            )
            return subscription.to_dict()
        except stripe.error.StripeError as e:
            logger.error(
                "stripe_subscription_create_failed",
                customer_id=customer_id,
                error=str(e),
            )
            raise

    async def get_subscription(self, subscription_id: str) -> Optional[Dict[str, Any]]:
        """Get a subscription by ID."""
        try:
            subscription = stripe.Subscription.retrieve(subscription_id)
            return subscription.to_dict()
        except stripe.error.InvalidRequestError:
            return None
        except stripe.error.StripeError as e:
            logger.error(
                "stripe_subscription_get_failed",
                subscription_id=subscription_id,
                error=str(e),
            )
            raise

    async def update_subscription(
        self,
        subscription_id: str,
        price_id: Optional[str] = None,
        cancel_at_period_end: Optional[bool] = None,
        metadata: Optional[Dict[str, str]] = None,
        proration_behavior: str = "create_prorations",
    ) -> Dict[str, Any]:
        """Update a subscription."""
        try:
            update_params = {}

            if price_id is not None:
                # Get current subscription to find the item ID
                sub = stripe.Subscription.retrieve(subscription_id)
                item_id = sub["items"]["data"][0]["id"]
                update_params["items"] = [{"id": item_id, "price": price_id}]
                update_params["proration_behavior"] = proration_behavior

            if cancel_at_period_end is not None:
                update_params["cancel_at_period_end"] = cancel_at_period_end

            if metadata is not None:
                update_params["metadata"] = metadata

            subscription = stripe.Subscription.modify(subscription_id, **update_params)  # type: ignore[arg-type]
            logger.info("stripe_subscription_updated", subscription_id=subscription_id)
            return subscription.to_dict()
        except stripe.error.StripeError as e:
            logger.error(
                "stripe_subscription_update_failed",
                subscription_id=subscription_id,
                error=str(e),
            )
            raise

    async def cancel_subscription(
        self,
        subscription_id: str,
        immediately: bool = False,
    ) -> Dict[str, Any]:
        """Cancel a subscription."""
        try:
            if immediately:
                subscription = stripe.Subscription.delete(subscription_id)
            else:
                subscription = stripe.Subscription.modify(
                    subscription_id,
                    cancel_at_period_end=True,
                )
            logger.info(
                "stripe_subscription_canceled",
                subscription_id=subscription_id,
                immediate=immediately,
            )
            return subscription.to_dict()
        except stripe.error.StripeError as e:
            logger.error(
                "stripe_subscription_cancel_failed",
                subscription_id=subscription_id,
                error=str(e),
            )
            raise

    async def reactivate_subscription(
        self,
        subscription_id: str,
    ) -> Dict[str, Any]:
        """Reactivate a canceled subscription."""
        try:
            subscription = stripe.Subscription.modify(
                subscription_id,
                cancel_at_period_end=False,
            )
            logger.info("stripe_subscription_reactivated", subscription_id=subscription_id)
            return subscription.to_dict()
        except stripe.error.StripeError as e:
            logger.error(
                "stripe_subscription_reactivate_failed",
                subscription_id=subscription_id,
                error=str(e),
            )
            raise

    # === Checkout Session Operations ===

    async def create_checkout_session(
        self,
        customer_id: str,
        price_id: str,
        success_url: str,
        cancel_url: str,
        trial_period_days: Optional[int] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Create a Stripe Checkout session."""
        try:
            params = {
                "customer": customer_id,
                "payment_method_types": ["card"],
                "line_items": [{"price": price_id, "quantity": 1}],
                "mode": "subscription",
                "success_url": success_url,
                "cancel_url": cancel_url,
                "metadata": metadata or {},
            }
            if trial_period_days:
                params["subscription_data"] = {
                    "trial_period_days": trial_period_days,
                }

            session = stripe.checkout.Session.create(**params)  # type: ignore[arg-type]
            logger.info(
                "stripe_checkout_session_created",
                session_id=session.id,
                customer_id=customer_id,
            )
            return session.to_dict()
        except stripe.error.StripeError as e:
            logger.error(
                "stripe_checkout_session_create_failed",
                customer_id=customer_id,
                error=str(e),
            )
            raise

    async def get_checkout_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get a checkout session by ID."""
        try:
            session = stripe.checkout.Session.retrieve(session_id)
            return session.to_dict()
        except stripe.error.InvalidRequestError:
            return None
        except stripe.error.StripeError as e:
            logger.error(
                "stripe_checkout_session_get_failed",
                session_id=session_id,
                error=str(e),
            )
            raise

    # === Billing Portal Operations ===

    async def create_billing_portal_session(
        self,
        customer_id: str,
        return_url: str,
    ) -> Dict[str, Any]:
        """Create a Stripe Billing Portal session."""
        try:
            session = stripe.billing_portal.Session.create(
                customer=customer_id,
                return_url=return_url,
            )
            logger.info(
                "stripe_portal_session_created",
                customer_id=customer_id,
            )
            return session.to_dict()
        except stripe.error.StripeError as e:
            logger.error(
                "stripe_portal_session_create_failed",
                customer_id=customer_id,
                error=str(e),
            )
            raise

    # === Payment Method Operations ===

    async def attach_payment_method(
        self,
        customer_id: str,
        payment_method_id: str,
    ) -> Dict[str, Any]:
        """Attach a payment method to a customer."""
        try:
            payment_method = stripe.PaymentMethod.attach(
                payment_method_id,
                customer=customer_id,
            )
            logger.info(
                "stripe_payment_method_attached",
                payment_method_id=payment_method_id,
                customer_id=customer_id,
            )
            return payment_method.to_dict()
        except stripe.error.StripeError as e:
            logger.error(
                "stripe_payment_method_attach_failed",
                payment_method_id=payment_method_id,
                error=str(e),
            )
            raise

    async def detach_payment_method(
        self,
        payment_method_id: str,
    ) -> Dict[str, Any]:
        """Detach a payment method from a customer."""
        try:
            payment_method = stripe.PaymentMethod.detach(payment_method_id)
            logger.info("stripe_payment_method_detached", payment_method_id=payment_method_id)
            return payment_method.to_dict()
        except stripe.error.StripeError as e:
            logger.error(
                "stripe_payment_method_detach_failed",
                payment_method_id=payment_method_id,
                error=str(e),
            )
            raise

    async def get_payment_method(
        self,
        payment_method_id: str,
    ) -> Optional[Dict[str, Any]]:
        """Get a payment method by ID."""
        try:
            payment_method = stripe.PaymentMethod.retrieve(payment_method_id)
            return payment_method.to_dict()
        except stripe.error.InvalidRequestError:
            return None
        except stripe.error.StripeError as e:
            logger.error(
                "stripe_payment_method_get_failed",
                payment_method_id=payment_method_id,
                error=str(e),
            )
            raise

    async def list_payment_methods(
        self,
        customer_id: str,
        type: str = "card",
    ) -> List[Dict[str, Any]]:
        """List payment methods for a customer."""
        try:
            methods = stripe.PaymentMethod.list(
                customer=customer_id,
                type=type,
            )
            return [m.to_dict() for m in methods.data]
        except stripe.error.StripeError as e:
            logger.error(
                "stripe_payment_methods_list_failed",
                customer_id=customer_id,
                error=str(e),
            )
            raise

    async def set_default_payment_method(
        self,
        customer_id: str,
        payment_method_id: str,
    ) -> Dict[str, Any]:
        """Set the default payment method for a customer."""
        try:
            customer = stripe.Customer.modify(
                customer_id,
                invoice_settings={"default_payment_method": payment_method_id},
            )
            logger.info(
                "stripe_default_payment_method_set",
                customer_id=customer_id,
                payment_method_id=payment_method_id,
            )
            return customer.to_dict()
        except stripe.error.StripeError as e:
            logger.error(
                "stripe_default_payment_method_set_failed",
                customer_id=customer_id,
                error=str(e),
            )
            raise

    # === Invoice Operations ===

    async def get_invoice(self, invoice_id: str) -> Optional[Dict[str, Any]]:
        """Get an invoice by ID."""
        try:
            invoice = stripe.Invoice.retrieve(invoice_id)
            return invoice.to_dict()
        except stripe.error.InvalidRequestError:
            return None
        except stripe.error.StripeError as e:
            logger.error("stripe_invoice_get_failed", invoice_id=invoice_id, error=str(e))
            raise

    async def list_invoices(
        self,
        customer_id: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """List invoices for a customer."""
        try:
            invoices = stripe.Invoice.list(
                customer=customer_id,
                limit=limit,
            )
            return [i.to_dict() for i in invoices.data]
        except stripe.error.StripeError as e:
            logger.error(
                "stripe_invoices_list_failed",
                customer_id=customer_id,
                error=str(e),
            )
            raise

    async def get_upcoming_invoice(
        self,
        customer_id: str,
    ) -> Optional[Dict[str, Any]]:
        """Get the upcoming invoice for a customer."""
        try:
            invoice = stripe.Invoice.upcoming(customer=customer_id)  # type: ignore[attr-defined]
            return invoice.to_dict()
        except stripe.error.InvalidRequestError:
            # No upcoming invoice
            return None
        except stripe.error.StripeError as e:
            logger.error(
                "stripe_upcoming_invoice_get_failed",
                customer_id=customer_id,
                error=str(e),
            )
            raise

    # === Webhook Operations ===

    def construct_webhook_event(
        self,
        payload: bytes,
        signature: str,
    ) -> Dict[str, Any]:
        """Construct and verify a webhook event."""
        try:
            event = stripe.Webhook.construct_event(
                payload,
                signature,
                self.webhook_secret,
            )
            return event.to_dict()
        except stripe.error.SignatureVerificationError as e:
            logger.error("stripe_webhook_signature_invalid", error=str(e))
            raise ValueError(f"Invalid webhook signature: {e}")
        except Exception as e:
            logger.error("stripe_webhook_construct_failed", error=str(e))
            raise

    # === Price Operations ===

    async def get_price(self, price_id: str) -> Optional[Dict[str, Any]]:
        """Get a price by ID."""
        try:
            price = stripe.Price.retrieve(price_id)
            return price.to_dict()
        except stripe.error.InvalidRequestError:
            return None
        except stripe.error.StripeError as e:
            logger.error("stripe_price_get_failed", price_id=price_id, error=str(e))
            raise

    async def list_prices(
        self,
        product_id: Optional[str] = None,
        active: bool = True,
    ) -> List[Dict[str, Any]]:
        """List prices."""
        try:
            params = {"active": active}
            if product_id:
                params["product"] = product_id

            prices = stripe.Price.list(**params)  # type: ignore[arg-type]
            return [p.to_dict() for p in prices.data]
        except stripe.error.StripeError as e:
            logger.error("stripe_prices_list_failed", error=str(e))
            raise


class MockStripeClient:
    """
    Mock Stripe client for testing.

    Provides in-memory implementations of Stripe operations.
    """

    def __init__(self):
        self.customers = {}
        self.subscriptions = {}
        self.payment_methods = {}
        self.invoices = {}
        self.checkout_sessions = {}
        self._next_id = 1

    def _generate_id(self, prefix: str) -> str:
        """Generate a mock Stripe ID."""
        id_num = self._next_id
        self._next_id += 1
        return f"{prefix}_{id_num}"

    async def create_customer(
        self,
        email: str,
        name: Optional[str] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        customer_id = self._generate_id("cus")
        customer = {
            "id": customer_id,
            "object": "customer",
            "email": email,
            "name": name,
            "metadata": metadata or {},
            "created": 1234567890,
        }
        self.customers[customer_id] = customer
        return customer

    async def get_customer(self, customer_id: str) -> Optional[Dict[str, Any]]:
        return self.customers.get(customer_id)

    async def update_customer(
        self,
        customer_id: str,
        email: Optional[str] = None,
        name: Optional[str] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        customer = self.customers.get(customer_id)
        if not customer:
            raise ValueError(f"Customer not found: {customer_id}")
        if email:
            customer["email"] = email
        if name:
            customer["name"] = name
        if metadata:
            customer["metadata"] = metadata
        return customer

    async def delete_customer(self, customer_id: str) -> bool:
        if customer_id in self.customers:
            del self.customers[customer_id]
            return True
        return False

    async def create_subscription(
        self,
        customer_id: str,
        price_id: str,
        trial_period_days: Optional[int] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        sub_id = self._generate_id("sub")
        subscription = {
            "id": sub_id,
            "object": "subscription",
            "customer": customer_id,
            "status": "trialing" if trial_period_days else "active",
            "items": {"data": [{"id": self._generate_id("si"), "price": {"id": price_id}}]},
            "metadata": metadata or {},
            "cancel_at_period_end": False,
            "created": 1234567890,
        }
        self.subscriptions[sub_id] = subscription
        return subscription

    async def get_subscription(self, subscription_id: str) -> Optional[Dict[str, Any]]:
        return self.subscriptions.get(subscription_id)

    async def update_subscription(
        self,
        subscription_id: str,
        price_id: Optional[str] = None,
        cancel_at_period_end: Optional[bool] = None,
        metadata: Optional[Dict[str, str]] = None,
        proration_behavior: str = "create_prorations",
    ) -> Dict[str, Any]:
        sub = self.subscriptions.get(subscription_id)
        if not sub:
            raise ValueError(f"Subscription not found: {subscription_id}")
        if price_id:
            sub["items"]["data"][0]["price"]["id"] = price_id
        if cancel_at_period_end is not None:
            sub["cancel_at_period_end"] = cancel_at_period_end
        if metadata:
            sub["metadata"] = metadata
        return sub

    async def cancel_subscription(
        self,
        subscription_id: str,
        immediately: bool = False,
    ) -> Dict[str, Any]:
        sub = self.subscriptions.get(subscription_id)
        if not sub:
            raise ValueError(f"Subscription not found: {subscription_id}")
        if immediately:
            sub["status"] = "canceled"
        else:
            sub["cancel_at_period_end"] = True
        return sub

    async def reactivate_subscription(
        self,
        subscription_id: str,
    ) -> Dict[str, Any]:
        sub = self.subscriptions.get(subscription_id)
        if not sub:
            raise ValueError(f"Subscription not found: {subscription_id}")
        sub["cancel_at_period_end"] = False
        sub["status"] = "active"
        return sub

    async def create_checkout_session(
        self,
        customer_id: str,
        price_id: str,
        success_url: str,
        cancel_url: str,
        trial_period_days: Optional[int] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        session_id = self._generate_id("cs")
        session = {
            "id": session_id,
            "object": "checkout.session",
            "customer": customer_id,
            "url": f"https://checkout.stripe.com/pay/{session_id}",
            "success_url": success_url,
            "cancel_url": cancel_url,
        }
        self.checkout_sessions[session_id] = session
        return session

    async def get_checkout_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        return self.checkout_sessions.get(session_id)

    async def create_billing_portal_session(
        self,
        customer_id: str,
        return_url: str,
    ) -> Dict[str, Any]:
        return {
            "id": self._generate_id("bps"),
            "object": "billing_portal.session",
            "customer": customer_id,
            "url": f"https://billing.stripe.com/session/{customer_id}",
            "return_url": return_url,
        }

    async def attach_payment_method(
        self,
        customer_id: str,
        payment_method_id: str,
    ) -> Dict[str, Any]:
        pm = self.payment_methods.get(payment_method_id, {})
        pm["customer"] = customer_id
        return pm

    async def detach_payment_method(
        self,
        payment_method_id: str,
    ) -> Dict[str, Any]:
        pm = self.payment_methods.get(payment_method_id, {})
        pm["customer"] = None
        return pm

    async def get_payment_method(
        self,
        payment_method_id: str,
    ) -> Optional[Dict[str, Any]]:
        return self.payment_methods.get(payment_method_id)

    async def list_payment_methods(
        self,
        customer_id: str,
        type: str = "card",
    ) -> List[Dict[str, Any]]:
        return [
            pm for pm in self.payment_methods.values()
            if pm.get("customer") == customer_id
        ]

    async def set_default_payment_method(
        self,
        customer_id: str,
        payment_method_id: str,
    ) -> Dict[str, Any]:
        customer = self.customers.get(customer_id, {})
        customer["invoice_settings"] = {"default_payment_method": payment_method_id}
        return customer

    async def get_invoice(self, invoice_id: str) -> Optional[Dict[str, Any]]:
        return self.invoices.get(invoice_id)

    async def list_invoices(
        self,
        customer_id: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        return [
            inv for inv in list(self.invoices.values())[:limit]
            if inv.get("customer") == customer_id
        ]

    async def get_upcoming_invoice(
        self,
        customer_id: str,
    ) -> Optional[Dict[str, Any]]:
        return None

    def construct_webhook_event(
        self,
        payload: bytes,
        signature: str,
    ) -> Dict[str, Any]:
        import json
        return json.loads(payload)

    async def get_price(self, price_id: str) -> Optional[Dict[str, Any]]:
        return {"id": price_id, "object": "price", "unit_amount": 2900}

    async def list_prices(
        self,
        product_id: Optional[str] = None,
        active: bool = True,
    ) -> List[Dict[str, Any]]:
        return []
