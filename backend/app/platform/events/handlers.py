"""
Event handler registry and management.

Provides utilities for organizing and discovering event handlers.
"""

import logging
from typing import Callable, Dict, List, Type, Set, Any, Optional
from dataclasses import dataclass, field

from app.platform.events.base import DomainEvent
from app.platform.events.bus import EventHandler, event_bus

logger = logging.getLogger(__name__)


@dataclass
class HandlerInfo:
    """Metadata about a registered event handler."""
    handler: EventHandler
    event_type: Type[DomainEvent]
    name: str
    module: str
    description: str = ""
    priority: int = 0
    enabled: bool = True


class HandlerRegistry:
    """
    Registry for event handlers with metadata and management.

    Extends the basic EventBus with:
    - Handler metadata tracking
    - Enable/disable handlers
    - Priority ordering
    - Handler discovery
    """

    def __init__(self):
        self._handlers: Dict[str, HandlerInfo] = {}
        self._event_handlers: Dict[Type[DomainEvent], Set[str]] = {}

    def register(
        self,
        event_type: Type[DomainEvent],
        handler: EventHandler,
        description: str = "",
        priority: int = 0,
        enabled: bool = True,
    ) -> str:
        """
        Register a handler with metadata.

        Args:
            event_type: Event type to handle
            handler: Handler function
            description: Human-readable description
            priority: Execution priority (higher = earlier)
            enabled: Whether handler is active

        Returns:
            Handler ID for later reference
        """
        handler_id = f"{handler.__module__}.{handler.__name__}"

        info = HandlerInfo(
            handler=handler,
            event_type=event_type,
            name=handler.__name__,
            module=handler.__module__,
            description=description or handler.__doc__ or "",
            priority=priority,
            enabled=enabled,
        )

        self._handlers[handler_id] = info

        if event_type not in self._event_handlers:
            self._event_handlers[event_type] = set()
        self._event_handlers[event_type].add(handler_id)

        # Register with the global event bus if enabled
        if enabled:
            event_bus.subscribe(event_type, handler)

        logger.debug(f"Registered handler {handler_id} for {event_type.__name__}")
        return handler_id

    def unregister(self, handler_id: str) -> bool:
        """
        Unregister a handler by ID.

        Args:
            handler_id: The handler's unique identifier

        Returns:
            True if handler was found and removed
        """
        info = self._handlers.pop(handler_id, None)
        if info:
            self._event_handlers.get(info.event_type, set()).discard(handler_id)
            event_bus.unsubscribe(info.event_type, info.handler)
            logger.debug(f"Unregistered handler {handler_id}")
            return True
        return False

    def enable(self, handler_id: str) -> bool:
        """Enable a disabled handler."""
        info = self._handlers.get(handler_id)
        if info and not info.enabled:
            info.enabled = True
            event_bus.subscribe(info.event_type, info.handler)
            logger.debug(f"Enabled handler {handler_id}")
            return True
        return False

    def disable(self, handler_id: str) -> bool:
        """Disable an enabled handler."""
        info = self._handlers.get(handler_id)
        if info and info.enabled:
            info.enabled = False
            event_bus.unsubscribe(info.event_type, info.handler)
            logger.debug(f"Disabled handler {handler_id}")
            return True
        return False

    def get_handler(self, handler_id: str) -> Optional[HandlerInfo]:
        """Get handler info by ID."""
        return self._handlers.get(handler_id)

    def get_handlers_for_event(
        self,
        event_type: Type[DomainEvent],
    ) -> List[HandlerInfo]:
        """Get all handlers for an event type, sorted by priority."""
        handler_ids = self._event_handlers.get(event_type, set())
        handlers = [
            self._handlers[hid]
            for hid in handler_ids
            if hid in self._handlers
        ]
        return sorted(handlers, key=lambda h: -h.priority)

    def get_all_handlers(self) -> List[HandlerInfo]:
        """Get all registered handlers."""
        return list(self._handlers.values())

    def get_event_types(self) -> List[Type[DomainEvent]]:
        """Get all event types with registered handlers."""
        return list(self._event_handlers.keys())

    def clear(self) -> None:
        """Clear all registered handlers."""
        for info in self._handlers.values():
            if info.enabled:
                event_bus.unsubscribe(info.event_type, info.handler)
        self._handlers.clear()
        self._event_handlers.clear()


# Global handler registry instance
handler_registry = HandlerRegistry()


def register_handler(
    event_type: Type[DomainEvent],
    description: str = "",
    priority: int = 0,
    enabled: bool = True,
) -> Callable:
    """
    Decorator to register a handler with the global registry.

    Usage:
        @register_handler(UserRegistered, description="Send welcome email")
        def send_welcome_email(event: UserRegistered):
            ...

        @register_handler(DocumentProcessed, priority=10)
        async def update_index(event: DocumentProcessed):
            ...
    """
    def decorator(func: EventHandler) -> EventHandler:
        handler_registry.register(
            event_type=event_type,
            handler=func,
            description=description,
            priority=priority,
            enabled=enabled,
        )
        return func
    return decorator
