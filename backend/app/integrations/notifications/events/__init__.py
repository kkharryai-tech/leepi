"""
Event handlers for notifications module.

Subscribes to domain events and dispatches notifications.
"""

from app.integrations.notifications.events.tenant_handlers import (
    register_tenant_handlers,
    TenantEventHandler,
)
from app.integrations.notifications.events.sharing_handlers import (
    register_sharing_handlers,
    SharingEventHandler,
)

__all__ = [
    "register_tenant_handlers",
    "TenantEventHandler",
    "register_sharing_handlers",
    "SharingEventHandler",
]
