"""
Tests for chat domain events.

Tests event creation, serialization, and payload extraction.
TDD: These tests should FAIL until events.py is implemented.
"""

import pytest
from datetime import datetime
from uuid import uuid4


class TestSessionCreated:
    """Tests for SessionCreated event."""

    def test_event_creation(self, org_id, user_id, session_id):
        """Test creating SessionCreated event."""
        from app.business.chat.events import SessionCreated
        
        event = SessionCreated(
            org_id=org_id,
            user_id=user_id,
            session_id=session_id,
            title="Test Session",
            document_ids=["doc-1", "doc-2"],
        )
        
        assert event.session_id == session_id
        assert event.title == "Test Session"
        assert event.org_id == org_id

    def test_event_name(self, org_id, user_id, session_id):
        """Test event name property."""
        from app.business.chat.events import SessionCreated
        
        event = SessionCreated(
            org_id=org_id,
            user_id=user_id,
            session_id=session_id,
        )
        
        assert event.event_name == "chat.session.created"

    def test_payload_extraction(self, org_id, user_id, session_id):
        """Test payload extraction."""
        from app.business.chat.events import SessionCreated
        
        event = SessionCreated(
            org_id=org_id,
            user_id=user_id,
            session_id=session_id,
            title="Test",
            document_ids=["doc-1"],
        )
        
        payload = event._get_payload()
        
        assert "session_id" in payload
        assert "title" in payload
        assert "document_ids" in payload


class TestSessionArchived:
    """Tests for SessionArchived event."""

    def test_event_creation(self, org_id, user_id, session_id):
        """Test creating SessionArchived event."""
        from app.business.chat.events import SessionArchived
        
        event = SessionArchived(
            org_id=org_id,
            user_id=user_id,
            session_id=session_id,
            message_count=15,
        )
        
        assert event.session_id == session_id
        assert event.message_count == 15
        assert event.event_name == "chat.session.archived"


class TestSessionDeleted:
    """Tests for SessionDeleted event."""

    def test_event_creation(self, org_id, user_id, session_id):
        """Test creating SessionDeleted event."""
        from app.business.chat.events import SessionDeleted
        
        event = SessionDeleted(
            org_id=org_id,
            user_id=user_id,
            session_id=session_id,
            message_count=20,
            total_tokens_used=5000,
        )
        
        assert event.session_id == session_id
        assert event.total_tokens_used == 5000
        assert event.event_name == "chat.session.deleted"


class TestMessageSent:
    """Tests for MessageSent event."""

    def test_user_message_event(self, org_id, user_id, session_id, message_id):
        """Test MessageSent event for user message."""
        from app.business.chat.events import MessageSent
        
        event = MessageSent(
            org_id=org_id,
            user_id=user_id,
            session_id=session_id,
            message_id=message_id,
            role="user",
            content_length=50,
            tokens_used=15,
        )
        
        assert event.message_id == message_id
        assert event.role == "user"
        assert event.event_name == "chat.message.sent"

    def test_assistant_message_event(self, org_id, user_id, session_id, message_id):
        """Test MessageSent event for assistant message."""
        from app.business.chat.events import MessageSent
        
        event = MessageSent(
            org_id=org_id,
            user_id=user_id,
            session_id=session_id,
            message_id=message_id,
            role="assistant",
            content_length=500,
            tokens_used=150,
            has_citations=True,
            confidence_score=0.92,
        )
        
        assert event.role == "assistant"
        assert event.has_citations is True
        assert event.confidence_score == 0.92


class TestMessageStreamed:
    """Tests for MessageStreamed event."""

    def test_event_creation(self, org_id, user_id, session_id, message_id):
        """Test MessageStreamed event."""
        from app.business.chat.events import MessageStreamed
        
        event = MessageStreamed(
            org_id=org_id,
            user_id=user_id,
            session_id=session_id,
            message_id=message_id,
            total_chunks=25,
            total_tokens=150,
            duration_ms=2500,
        )
        
        assert event.total_chunks == 25
        assert event.duration_ms == 2500
        assert event.event_name == "chat.message.streamed"


class TestFeedbackReceived:
    """Tests for FeedbackReceived event."""

    def test_event_creation(self, org_id, user_id, message_id):
        """Test FeedbackReceived event."""
        from app.business.chat.events import FeedbackReceived
        
        event = FeedbackReceived(
            org_id=org_id,
            user_id=user_id,
            message_id=message_id,
            rating=5,
            has_text=True,
        )
        
        assert event.rating == 5
        assert event.has_text is True
        assert event.event_name == "chat.feedback.received"


class TestUserConnected:
    """Tests for UserConnected event."""

    def test_event_creation(self, org_id, user_id, connection_id):
        """Test UserConnected event."""
        from app.business.chat.events import UserConnected
        
        event = UserConnected(
            org_id=org_id,
            user_id=user_id,
            connection_id=connection_id,
            client_info={"browser": "Chrome"},
        )
        
        assert event.connection_id == connection_id
        assert event.client_info["browser"] == "Chrome"
        assert event.event_name == "chat.user.connected"


class TestUserDisconnected:
    """Tests for UserDisconnected event."""

    def test_event_creation(self, org_id, user_id, connection_id):
        """Test UserDisconnected event."""
        from app.business.chat.events import UserDisconnected
        
        event = UserDisconnected(
            org_id=org_id,
            user_id=user_id,
            connection_id=connection_id,
            session_duration_ms=3600000,
            messages_sent=25,
        )
        
        assert event.session_duration_ms == 3600000
        assert event.messages_sent == 25
        assert event.event_name == "chat.user.disconnected"


class TestEventSerialization:
    """Tests for event serialization."""

    def test_to_dict(self, org_id, user_id, session_id):
        """Test event to_dict method."""
        from app.business.chat.events import SessionCreated
        
        event = SessionCreated(
            org_id=org_id,
            user_id=user_id,
            session_id=session_id,
            title="Test",
        )
        
        data = event.to_dict()
        
        assert "event_id" in data
        assert "event_name" in data
        assert "timestamp" in data
        assert "org_id" in data
        assert "payload" in data
        assert data["payload"]["session_id"] == session_id

    def test_event_id_is_unique(self, org_id, user_id, session_id):
        """Test that each event has a unique ID."""
        from app.business.chat.events import SessionCreated
        
        event1 = SessionCreated(org_id=org_id, user_id=user_id, session_id=session_id)
        event2 = SessionCreated(org_id=org_id, user_id=user_id, session_id=session_id)
        
        assert event1.event_id != event2.event_id
