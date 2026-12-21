"""
Domain event bus implementation.

Provides a simple in-process event bus for publishing and subscribing
to domain events. For distributed systems, replace with Redis/RabbitMQ.
"""

import asyncio
import logging
from typing import Callable, Dict, List, Optional, Type, Union, Awaitable
from concurrent.futures import ThreadPoolExecutor

from app.platform.events.base import DomainEvent

logger = logging.getLogger(__name__)

# Type alias for event handlers
EventHandler = Callable[[DomainEvent], Union[None, Awaitable[None]]]


class EventBus:
    """
    Simple in-process event bus.

    Supports both sync and async handlers. For production distributed
    systems, consider replacing with Redis Pub/Sub or RabbitMQ.

    Usage:
        # Subscribe to events
        @subscribe_to(UserRegistered)
        def handle_registration(event: UserRegistered):
            send_welcome_email(event.email)

        # Publish events
        publish_event(UserRegistered(email="user@example.com"))
    """

    def __init__(self):
        self._handlers: Dict[Type[DomainEvent], List[EventHandler]] = {}
        self._executor = ThreadPoolExecutor(max_workers=4)
        self._async_mode = False

    def subscribe(
        self,
        event_type: Type[DomainEvent],
        handler: EventHandler,
    ) -> None:
        """
        Subscribe a handler to an event type.

        Args:
            event_type: The type of event to subscribe to
            handler: Function to call when event is published
        """
        if event_type not in self._handlers:
            self._handlers[event_type] = []

        if handler not in self._handlers[event_type]:
            self._handlers[event_type].append(handler)
            logger.debug(
                f"Subscribed {handler.__name__} to {event_type.__name__}"
            )

    def unsubscribe(
        self,
        event_type: Type[DomainEvent],
        handler: EventHandler,
    ) -> None:
        """
        Unsubscribe a handler from an event type.

        Args:
            event_type: The type of event to unsubscribe from
            handler: The handler function to remove
        """
        if event_type in self._handlers:
            try:
                self._handlers[event_type].remove(handler)
                logger.debug(
                    f"Unsubscribed {handler.__name__} from {event_type.__name__}"
                )
            except ValueError:
                pass  # Handler wasn't subscribed

    def publish(self, event: DomainEvent) -> None:
        """
        Publish an event to all subscribed handlers (synchronous).

        Args:
            event: The domain event to publish
        """
        event_type = type(event)
        handlers = self._handlers.get(event_type, [])

        logger.debug(
            f"Publishing {event_type.__name__} to {len(handlers)} handlers"
        )

        for handler in handlers:
            try:
                if asyncio.iscoroutinefunction(handler):
                    # Run async handler in event loop if available
                    try:
                        loop = asyncio.get_running_loop()
                        loop.create_task(handler(event))
                    except RuntimeError:
                        # No running loop, run synchronously
                        asyncio.run(handler(event))
                else:
                    handler(event)
            except Exception as e:
                logger.exception(
                    f"Error in handler {handler.__name__} for {event_type.__name__}: {e}"
                )

    async def publish_async(self, event: DomainEvent) -> None:
        """
        Publish an event to all subscribed handlers (asynchronous).

        Args:
            event: The domain event to publish
        """
        event_type = type(event)
        handlers = self._handlers.get(event_type, [])

        logger.info(
            f"Publishing {event_type.__name__} to {len(handlers)} handlers (async)"
        )

        tasks = []
        for handler in handlers:
            try:
                if asyncio.iscoroutinefunction(handler):
                    tasks.append(handler(event))
                else:
                    # Run sync handler in thread pool
                    loop = asyncio.get_running_loop()
                    tasks.append(
                        loop.run_in_executor(self._executor, handler, event)
                    )
            except Exception as e:
                logger.exception(
                    f"Error scheduling handler {handler.__name__}: {e}"
                )

        # Wait for all handlers to complete
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for handler, result in zip(handlers, results):
                if isinstance(result, Exception):
                    logger.exception(
                        f"Error in handler {handler.__name__}: {result}"
                    )

    def get_handlers(
        self,
        event_type: Type[DomainEvent],
    ) -> List[EventHandler]:
        """Get all handlers for an event type."""
        return self._handlers.get(event_type, []).copy()

    def clear_handlers(self, event_type: Optional[Type[DomainEvent]] = None) -> None:
        """
        Clear handlers for an event type or all handlers.

        Args:
            event_type: Specific event type to clear, or None for all
        """
        if event_type:
            self._handlers.pop(event_type, None)
        else:
            self._handlers.clear()


# Global event bus instance
event_bus = EventBus()


def get_event_bus() -> EventBus:
    """
    Get the global event bus instance.

    Returns:
        The global EventBus instance
    """
    return event_bus


def publish_event(event: DomainEvent) -> None:
    """
    Convenience function to publish events to the global bus.

    Args:
        event: The domain event to publish
    """
    event_bus.publish(event)


async def publish_event_async(event: DomainEvent) -> None:
    """
    Convenience function to publish events asynchronously.

    Args:
        event: The domain event to publish
    """
    await event_bus.publish_async(event)


def subscribe_to(event_type: Type[DomainEvent]) -> Callable:
    """
    Decorator to subscribe a function to an event type.

    Usage:
        @subscribe_to(UserRegistered)
        def handle_registration(event: UserRegistered):
            logger.debug(f"welcome_event email={event.email}")

        @subscribe_to(DocumentProcessed)
        async def handle_processing(event: DocumentProcessed):
            await update_search_index(event.document_id)
    """
    def decorator(func: EventHandler) -> EventHandler:
        event_bus.subscribe(event_type, func)
        return func
    return decorator
