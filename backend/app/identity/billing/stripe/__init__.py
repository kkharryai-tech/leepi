"""
Stripe integration submodule for billing.

Provides Stripe API client, webhook handlers, and price configuration.
"""

from app.identity.billing.stripe.protocol import IStripeClient
from app.identity.billing.stripe.client import StripeClient
from app.identity.billing.stripe.webhooks import StripeWebhookHandler

__all__ = [
    "IStripeClient",
    "StripeClient",
    "StripeWebhookHandler",
]
