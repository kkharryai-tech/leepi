"""
Protocol definition for Stripe client.

Defines the interface for Stripe API interactions.
"""

from typing import Protocol, Optional, Dict, Any, List


class IStripeClient(Protocol):
    """
    Protocol for Stripe client operations.

    This protocol defines the interface for interacting with the Stripe API.
    Implementations can use the actual Stripe SDK or mock clients for testing.
    """

    # === Customer Operations ===

    async def create_customer(
        self,
        email: str,
        name: Optional[str] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Create a new Stripe customer.

        Args:
            email: Customer email
            name: Customer name
            metadata: Additional metadata

        Returns:
            Stripe customer object as dict
        """
        ...

    async def get_customer(self, customer_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a Stripe customer by ID.

        Args:
            customer_id: Stripe customer ID

        Returns:
            Stripe customer object or None
        """
        ...

    async def update_customer(
        self,
        customer_id: str,
        email: Optional[str] = None,
        name: Optional[str] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Update a Stripe customer.

        Args:
            customer_id: Stripe customer ID
            email: New email
            name: New name
            metadata: Updated metadata

        Returns:
            Updated Stripe customer object
        """
        ...

    async def delete_customer(self, customer_id: str) -> bool:
        """
        Delete a Stripe customer.

        Args:
            customer_id: Stripe customer ID

        Returns:
            True if deleted successfully
        """
        ...

    # === Subscription Operations ===

    async def create_subscription(
        self,
        customer_id: str,
        price_id: str,
        trial_period_days: Optional[int] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Create a new subscription.

        Args:
            customer_id: Stripe customer ID
            price_id: Stripe price ID
            trial_period_days: Trial period in days
            metadata: Additional metadata

        Returns:
            Stripe subscription object
        """
        ...

    async def get_subscription(self, subscription_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a subscription by ID.

        Args:
            subscription_id: Stripe subscription ID

        Returns:
            Stripe subscription object or None
        """
        ...

    async def update_subscription(
        self,
        subscription_id: str,
        price_id: Optional[str] = None,
        cancel_at_period_end: Optional[bool] = None,
        metadata: Optional[Dict[str, str]] = None,
        proration_behavior: str = "create_prorations",
    ) -> Dict[str, Any]:
        """
        Update a subscription.

        Args:
            subscription_id: Stripe subscription ID
            price_id: New price ID (for tier change)
            cancel_at_period_end: Whether to cancel at period end
            metadata: Updated metadata
            proration_behavior: How to handle prorations

        Returns:
            Updated Stripe subscription object
        """
        ...

    async def cancel_subscription(
        self,
        subscription_id: str,
        immediately: bool = False,
    ) -> Dict[str, Any]:
        """
        Cancel a subscription.

        Args:
            subscription_id: Stripe subscription ID
            immediately: Cancel immediately vs at period end

        Returns:
            Canceled Stripe subscription object
        """
        ...

    async def reactivate_subscription(
        self,
        subscription_id: str,
    ) -> Dict[str, Any]:
        """
        Reactivate a canceled subscription.

        Args:
            subscription_id: Stripe subscription ID

        Returns:
            Reactivated Stripe subscription object
        """
        ...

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
        """
        Create a Stripe Checkout session.

        Args:
            customer_id: Stripe customer ID
            price_id: Stripe price ID
            success_url: URL to redirect on success
            cancel_url: URL to redirect on cancel
            trial_period_days: Trial period in days
            metadata: Additional metadata

        Returns:
            Stripe checkout session object
        """
        ...

    async def get_checkout_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a checkout session by ID.

        Args:
            session_id: Stripe checkout session ID

        Returns:
            Stripe checkout session object or None
        """
        ...

    # === Billing Portal Operations ===

    async def create_billing_portal_session(
        self,
        customer_id: str,
        return_url: str,
    ) -> Dict[str, Any]:
        """
        Create a Stripe Billing Portal session.

        Args:
            customer_id: Stripe customer ID
            return_url: URL to return to after portal

        Returns:
            Stripe billing portal session object
        """
        ...

    # === Payment Method Operations ===

    async def attach_payment_method(
        self,
        customer_id: str,
        payment_method_id: str,
    ) -> Dict[str, Any]:
        """
        Attach a payment method to a customer.

        Args:
            customer_id: Stripe customer ID
            payment_method_id: Stripe payment method ID

        Returns:
            Stripe payment method object
        """
        ...

    async def detach_payment_method(
        self,
        payment_method_id: str,
    ) -> Dict[str, Any]:
        """
        Detach a payment method from a customer.

        Args:
            payment_method_id: Stripe payment method ID

        Returns:
            Detached Stripe payment method object
        """
        ...

    async def get_payment_method(
        self,
        payment_method_id: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Get a payment method by ID.

        Args:
            payment_method_id: Stripe payment method ID

        Returns:
            Stripe payment method object or None
        """
        ...

    async def list_payment_methods(
        self,
        customer_id: str,
        type: str = "card",
    ) -> List[Dict[str, Any]]:
        """
        List payment methods for a customer.

        Args:
            customer_id: Stripe customer ID
            type: Payment method type (default: "card")

        Returns:
            List of Stripe payment method objects
        """
        ...

    async def set_default_payment_method(
        self,
        customer_id: str,
        payment_method_id: str,
    ) -> Dict[str, Any]:
        """
        Set the default payment method for a customer.

        Args:
            customer_id: Stripe customer ID
            payment_method_id: Stripe payment method ID

        Returns:
            Updated Stripe customer object
        """
        ...

    # === Invoice Operations ===

    async def get_invoice(self, invoice_id: str) -> Optional[Dict[str, Any]]:
        """
        Get an invoice by ID.

        Args:
            invoice_id: Stripe invoice ID

        Returns:
            Stripe invoice object or None
        """
        ...

    async def list_invoices(
        self,
        customer_id: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        List invoices for a customer.

        Args:
            customer_id: Stripe customer ID
            limit: Maximum number of invoices to return

        Returns:
            List of Stripe invoice objects
        """
        ...

    async def get_upcoming_invoice(
        self,
        customer_id: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Get the upcoming invoice for a customer.

        Args:
            customer_id: Stripe customer ID

        Returns:
            Upcoming Stripe invoice object or None
        """
        ...

    # === Webhook Operations ===

    def construct_webhook_event(
        self,
        payload: bytes,
        signature: str,
    ) -> Dict[str, Any]:
        """
        Construct and verify a webhook event.

        Args:
            payload: Raw webhook payload
            signature: Stripe signature header

        Returns:
            Verified Stripe event object

        Raises:
            ValueError: If signature verification fails
        """
        ...

    # === Price Operations ===

    async def get_price(self, price_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a price by ID.

        Args:
            price_id: Stripe price ID

        Returns:
            Stripe price object or None
        """
        ...

    async def list_prices(
        self,
        product_id: Optional[str] = None,
        active: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        List prices.

        Args:
            product_id: Filter by product ID
            active: Filter by active status

        Returns:
            List of Stripe price objects
        """
        ...
