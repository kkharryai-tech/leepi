"""
Tests for events module.
"""

import pytest


class TestDomainEvent:
    """Tests for DomainEvent base class."""

    def test_event_creation(self):
        """Test creating a domain event."""
        from app.platform.events.base import DomainEvent

        event = DomainEvent(org_id="org123", user_id="user456")

        assert event.event_id is not None
        assert event.timestamp is not None
        assert event.org_id == "org123"
        assert event.user_id == "user456"

    def test_event_type_property(self):
        """Test event_type property."""
        from app.platform.events.base import UserRegistered

        event = UserRegistered(email="test@example.com")

        assert event.event_type == "UserRegistered"

    def test_event_to_dict(self):
        """Test converting event to dictionary."""
        from app.platform.events.base import DocumentUploaded

        event = DocumentUploaded(
            document_id="doc123",
            filename="test.pdf",
            file_type="application/pdf",
            file_size=1024,
            org_id="org123",
        )

        data = event.to_dict()

        assert data["event_type"] == "DocumentUploaded"
        assert data["document_id"] == "doc123"
        assert data["filename"] == "test.pdf"
        assert data["org_id"] == "org123"


class TestEventBus:
    """Tests for EventBus."""

    def test_subscribe_and_publish(self):
        """Test subscribing to and publishing events."""
        from app.platform.events.bus import EventBus
        from app.platform.events.base import DomainEvent

        bus = EventBus()
        called_with = []

        def handler(event):
            called_with.append(event)

        bus.subscribe(DomainEvent, handler)
        event = DomainEvent()
        bus.publish(event)

        assert len(called_with) == 1
        assert called_with[0] is event

    def test_multiple_handlers(self):
        """Test multiple handlers for same event."""
        from app.platform.events.bus import EventBus
        from app.platform.events.base import DomainEvent

        bus = EventBus()
        called1 = []
        called2 = []

        def handler1(event):
            called1.append(event)

        def handler2(event):
            called2.append(event)

        bus.subscribe(DomainEvent, handler1)
        bus.subscribe(DomainEvent, handler2)

        event = DomainEvent()
        bus.publish(event)

        assert len(called1) == 1
        assert len(called2) == 1

    def test_unsubscribe(self):
        """Test unsubscribing from events."""
        from app.platform.events.bus import EventBus
        from app.platform.events.base import DomainEvent

        bus = EventBus()
        called = []

        def handler(event):
            called.append(event)

        bus.subscribe(DomainEvent, handler)
        bus.unsubscribe(DomainEvent, handler)

        event = DomainEvent()
        bus.publish(event)

        assert len(called) == 0

    def test_clear_handlers(self):
        """Test clearing all handlers."""
        from app.platform.events.bus import EventBus
        from app.platform.events.base import DomainEvent

        bus = EventBus()
        called = []

        def handler(event):
            called.append(event)

        bus.subscribe(DomainEvent, handler)
        bus.clear_handlers()

        event = DomainEvent()
        bus.publish(event)

        assert len(called) == 0

    def test_subscribe_to_decorator(self):
        """Test subscribe_to decorator."""
        from app.platform.events.bus import EventBus, subscribe_to
        from app.platform.events.base import UserRegistered

        # Note: This uses the global event bus
        # In tests, we should be careful about side effects

        called = []

        @subscribe_to(UserRegistered)
        def test_handler(event):
            called.append(event)

        from app.platform.events.bus import publish_event

        event = UserRegistered(email="test@example.com")
        publish_event(event)

        assert len(called) > 0
        assert called[-1].email == "test@example.com"

    def test_get_handlers(self):
        """Test getting handlers for event type."""
        from app.platform.events.bus import EventBus
        from app.platform.events.base import DomainEvent

        bus = EventBus()

        def handler1(event):
            pass

        def handler2(event):
            pass

        bus.subscribe(DomainEvent, handler1)
        bus.subscribe(DomainEvent, handler2)

        handlers = bus.get_handlers(DomainEvent)

        assert len(handlers) == 2
        assert handler1 in handlers
        assert handler2 in handlers

    def test_clear_handlers_for_specific_type(self):
        """Test clearing handlers for specific event type."""
        from app.platform.events.bus import EventBus
        from app.platform.events.base import DomainEvent, UserRegistered

        bus = EventBus()

        def handler1(event):
            pass

        def handler2(event):
            pass

        bus.subscribe(DomainEvent, handler1)
        bus.subscribe(UserRegistered, handler2)

        bus.clear_handlers(DomainEvent)

        assert len(bus.get_handlers(DomainEvent)) == 0
        assert len(bus.get_handlers(UserRegistered)) == 1


class TestHandlerRegistry:
    """Tests for HandlerRegistry."""

    def test_register_handler(self):
        """Test registering a handler."""
        from app.platform.events.handlers import HandlerRegistry
        from app.platform.events.base import DomainEvent

        registry = HandlerRegistry()

        def test_handler(event):
            pass

        handler_id = registry.register(
            event_type=DomainEvent,
            handler=test_handler,
            description="Test handler",
        )

        assert handler_id is not None

        info = registry.get_handler(handler_id)
        assert info is not None
        assert info.description == "Test handler"

    def test_enable_disable_handler(self):
        """Test enabling and disabling handlers."""
        from app.platform.events.handlers import HandlerRegistry
        from app.platform.events.base import DomainEvent

        registry = HandlerRegistry()

        def test_handler(event):
            pass

        handler_id = registry.register(
            event_type=DomainEvent,
            handler=test_handler,
            enabled=True,
        )

        assert registry.disable(handler_id) is True

        info = registry.get_handler(handler_id)
        assert info.enabled is False

        assert registry.enable(handler_id) is True

        info = registry.get_handler(handler_id)
        assert info.enabled is True
