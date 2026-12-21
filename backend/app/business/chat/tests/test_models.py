"""
Tests for chat models.

Tests model creation, relationships, and methods.
TDD: These tests should FAIL until models.py is implemented.
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4


class TestSessionStatus:
    """Tests for SessionStatus constants."""

    def test_status_values(self):
        """Test status constant values."""
        from app.business.chat.models import SessionStatus
        
        assert SessionStatus.ACTIVE == "active"
        assert SessionStatus.ARCHIVED == "archived"
        assert SessionStatus.DELETED == "deleted"


class TestMessageRole:
    """Tests for MessageRole constants."""

    def test_role_values(self):
        """Test role constant values."""
        from app.business.chat.models import MessageRole
        
        assert MessageRole.USER == "user"
        assert MessageRole.ASSISTANT == "assistant"
        assert MessageRole.SYSTEM == "system"


class TestMessageStatus:
    """Tests for MessageStatus constants."""

    def test_status_values(self):
        """Test message status constant values."""
        from app.business.chat.models import MessageStatus
        
        assert MessageStatus.SENT == "sent"
        assert MessageStatus.DELIVERED == "delivered"
        assert MessageStatus.READ == "read"
        assert MessageStatus.FAILED == "failed"


class TestConnectionStatus:
    """Tests for ConnectionStatus constants."""

    def test_status_values(self):
        """Test connection status constant values."""
        from app.business.chat.models import ConnectionStatus
        
        assert ConnectionStatus.CONNECTED == "connected"
        assert ConnectionStatus.IDLE == "idle"
        assert ConnectionStatus.DISCONNECTED == "disconnected"


class TestChatSession:
    """Tests for ChatSession model."""

    def test_session_creation(self, org_id, user_id):
        """Test creating a session with required fields."""
        from app.business.chat.models import ChatSession, SessionStatus
        
        session = ChatSession(
            org_id=org_id,
            created_by_id=user_id,
            title="Test Session",
            document_ids=["doc-1", "doc-2"],
            collection_ids=[],
            status=SessionStatus.ACTIVE,
            message_count=0,  # Explicit since SQLAlchemy defaults apply at flush
            total_tokens_used=0,
            is_pinned=False,
            settings_json={},
        )
        
        assert session.title == "Test Session"
        assert session.document_ids == ["doc-1", "doc-2"]
        assert session.status == SessionStatus.ACTIVE
        assert session.org_id == org_id
        assert session.created_by_id == user_id
        assert session.message_count == 0
        assert session.is_pinned is False

    def test_session_without_title(self, org_id, user_id):
        """Test creating a session without a title."""
        from app.business.chat.models import ChatSession, SessionStatus
        
        session = ChatSession(
            org_id=org_id,
            created_by_id=user_id,
            document_ids=[],
            status=SessionStatus.ACTIVE,
        )
        
        assert session.title is None

    def test_session_default_status(self, sample_session):
        """Test that default status is ACTIVE."""
        from app.business.chat.models import SessionStatus
        
        assert sample_session.status == SessionStatus.ACTIVE

    def test_is_active_property(self, sample_session):
        """Test is_active property."""
        from app.business.chat.models import SessionStatus
        
        assert sample_session.is_active is True
        
        sample_session.status = SessionStatus.ARCHIVED
        assert sample_session.is_active is False

    def test_is_archived_property(self, sample_session):
        """Test is_archived property."""
        from app.business.chat.models import SessionStatus
        
        assert sample_session.is_archived is False
        
        sample_session.status = SessionStatus.ARCHIVED
        assert sample_session.is_archived is True

    def test_archive_session(self, sample_session):
        """Test archive method."""
        from app.business.chat.models import SessionStatus
        
        sample_session.archive()
        
        assert sample_session.status == SessionStatus.ARCHIVED

    def test_increment_message_count(self, sample_session):
        """Test incrementing message count."""
        assert sample_session.message_count == 0
        
        sample_session.increment_message_count(tokens=100)
        
        assert sample_session.message_count == 1
        assert sample_session.total_tokens_used == 100
        assert sample_session.last_message_at is not None

    def test_update_context_summary(self, sample_session):
        """Test updating context summary."""
        assert sample_session.context_summary is None
        
        sample_session.update_context_summary("This is a summary of the conversation...")
        
        assert sample_session.context_summary == "This is a summary of the conversation..."

    def test_session_with_settings(self, org_id, user_id):
        """Test session with custom settings."""
        from app.business.chat.models import ChatSession, SessionStatus
        
        session = ChatSession(
            org_id=org_id,
            created_by_id=user_id,
            status=SessionStatus.ACTIVE,
            settings_json={
                "temperature": 0.7,
                "max_tokens": 2000,
                "include_citations": True,
            },
        )
        
        assert session.settings_json["temperature"] == 0.7
        assert session.settings_json["max_tokens"] == 2000

    def test_session_with_expiry(self, org_id, user_id):
        """Test session with expiration date."""
        from app.business.chat.models import ChatSession, SessionStatus
        
        expires = datetime.utcnow() + timedelta(days=7)
        session = ChatSession(
            org_id=org_id,
            created_by_id=user_id,
            status=SessionStatus.ACTIVE,
            expires_at=expires,
        )
        
        assert session.expires_at == expires
        assert session.is_expired is False

    def test_session_is_expired_property(self, org_id, user_id):
        """Test is_expired property for expired session."""
        from app.business.chat.models import ChatSession, SessionStatus
        
        # Expired session
        expired = datetime.utcnow() - timedelta(days=1)
        session = ChatSession(
            org_id=org_id,
            created_by_id=user_id,
            status=SessionStatus.ACTIVE,
            expires_at=expired,
        )
        
        assert session.is_expired is True


class TestChatMessage:
    """Tests for ChatMessage model."""

    def test_message_creation(self, org_id, session_id):
        """Test creating a message with required fields."""
        from app.business.chat.models import ChatMessage, MessageRole, MessageStatus
        
        message = ChatMessage(
            org_id=org_id,
            session_id=session_id,
            role=MessageRole.USER,
            content="Hello, what can you help me with?",
            status=MessageStatus.SENT,
        )
        
        assert message.role == MessageRole.USER
        assert message.content == "Hello, what can you help me with?"
        assert message.status == MessageStatus.SENT
        assert message.session_id == session_id

    def test_user_message(self, sample_user_message):
        """Test user message properties."""
        from app.business.chat.models import MessageRole
        
        assert sample_user_message.role == MessageRole.USER
        assert sample_user_message.is_user_message is True
        assert sample_user_message.is_assistant_message is False

    def test_assistant_message(self, sample_assistant_message):
        """Test assistant message properties."""
        from app.business.chat.models import MessageRole
        
        assert sample_assistant_message.role == MessageRole.ASSISTANT
        assert sample_assistant_message.is_assistant_message is True
        assert sample_assistant_message.is_user_message is False

    def test_message_with_citations(self, sample_assistant_message):
        """Test message with citations."""
        assert len(sample_assistant_message.citations) == 1
        assert sample_assistant_message.citations[0]["document_id"] == "doc-1"
        assert sample_assistant_message.has_citations is True

    def test_message_without_citations(self, org_id, sample_session):
        """Test message without citations."""
        from app.business.chat.models import ChatMessage, MessageRole, MessageStatus
        
        message = ChatMessage(
            org_id=org_id,
            session_id=sample_session.id,
            role=MessageRole.USER,
            content="Test",
            citations=[],  # Explicit
            attachments=[],
            status=MessageStatus.SENT,
        )
        
        assert message.citations == []
        assert message.has_citations is False

    def test_message_with_confidence(self, sample_assistant_message):
        """Test message with confidence score."""
        assert sample_assistant_message.confidence_score == 0.92

    def test_message_with_reasoning(self, sample_assistant_message):
        """Test message with reasoning."""
        assert sample_assistant_message.reasoning is not None
        assert "analyzed" in sample_assistant_message.reasoning.lower()

    def test_message_with_suggested_questions(self, sample_assistant_message):
        """Test message with suggested questions."""
        assert len(sample_assistant_message.suggested_questions) == 2
        assert "expenses" in sample_assistant_message.suggested_questions[0].lower()

    def test_message_with_attachments(self, org_id, session_id):
        """Test message with attachments."""
        from app.business.chat.models import ChatMessage, MessageRole, MessageStatus
        
        message = ChatMessage(
            org_id=org_id,
            session_id=session_id,
            role=MessageRole.USER,
            content="Here is the file",
            attachments=[
                {"type": "file", "url": "/uploads/doc.pdf", "name": "doc.pdf"}
            ],
            status=MessageStatus.SENT,
        )
        
        assert len(message.attachments) == 1
        assert message.attachments[0]["type"] == "file"
        assert message.has_attachments is True

    def test_message_failed_status(self, org_id, session_id):
        """Test message with failed status."""
        from app.business.chat.models import ChatMessage, MessageRole, MessageStatus
        
        message = ChatMessage(
            org_id=org_id,
            session_id=session_id,
            role=MessageRole.ASSISTANT,
            content="",
            status=MessageStatus.FAILED,
            error_message="LLM service unavailable",
        )
        
        assert message.status == MessageStatus.FAILED
        assert message.error_message == "LLM service unavailable"
        assert message.is_failed is True

    def test_submit_feedback(self, sample_assistant_message):
        """Test submitting feedback on a message."""
        assert sample_assistant_message.feedback_rating is None

        sample_assistant_message.submit_feedback(rating=1, text="Great answer!")

        assert sample_assistant_message.feedback_rating == 1
        assert sample_assistant_message.feedback_text == "Great answer!"

    def test_message_token_count(self, sample_assistant_message):
        """Test message token count."""
        assert sample_assistant_message.tokens_used == 150


class TestActiveConnection:
    """Tests for ActiveConnection model."""

    def test_connection_creation(self, user_id, org_id):
        """Test creating a connection with required fields."""
        from app.business.chat.models import ActiveConnection, ConnectionStatus
        from datetime import datetime
        
        conn = ActiveConnection(
            user_id=user_id,
            org_id=org_id,
            connection_id=str(uuid4()),
            status=ConnectionStatus.CONNECTED,
            is_typing=False,  # Explicit since SQLAlchemy defaults apply at flush
            client_info={},
            last_ping_at=datetime.utcnow(),
        )
        
        assert conn.user_id == user_id
        assert conn.org_id == org_id
        assert conn.status == ConnectionStatus.CONNECTED
        assert conn.is_typing is False

    def test_connection_with_session(self, sample_active_connection):
        """Test connection with session subscription."""
        assert sample_active_connection.session_id is not None
        assert sample_active_connection.is_subscribed_to_session is True

    def test_connection_client_info(self, sample_active_connection):
        """Test connection client info."""
        assert sample_active_connection.client_info["browser"] == "Chrome"
        assert sample_active_connection.client_info["platform"] == "macOS"

    def test_update_last_ping(self, sample_active_connection):
        """Test updating last ping time."""
        old_ping = sample_active_connection.last_ping_at
        
        sample_active_connection.update_last_ping()
        
        assert sample_active_connection.last_ping_at >= old_ping

    def test_set_typing(self, sample_active_connection):
        """Test setting typing indicator."""
        assert sample_active_connection.is_typing is False
        
        sample_active_connection.set_typing(True)
        
        assert sample_active_connection.is_typing is True
        assert sample_active_connection.typing_started_at is not None

    def test_clear_typing(self, sample_active_connection):
        """Test clearing typing indicator."""
        sample_active_connection.set_typing(True)
        sample_active_connection.set_typing(False)
        
        assert sample_active_connection.is_typing is False
        assert sample_active_connection.typing_started_at is None

    def test_disconnect(self, sample_active_connection):
        """Test disconnecting connection."""
        from app.business.chat.models import ConnectionStatus
        
        sample_active_connection.disconnect()
        
        assert sample_active_connection.status == ConnectionStatus.DISCONNECTED

    def test_mark_idle(self, sample_active_connection):
        """Test marking connection as idle."""
        from app.business.chat.models import ConnectionStatus
        
        sample_active_connection.mark_idle()
        
        assert sample_active_connection.status == ConnectionStatus.IDLE

    def test_is_stale(self, user_id, org_id):
        """Test checking if connection is stale."""
        from app.business.chat.models import ActiveConnection, ConnectionStatus
        
        # Create stale connection
        conn = ActiveConnection(
            user_id=user_id,
            org_id=org_id,
            connection_id=str(uuid4()),
            status=ConnectionStatus.CONNECTED,
            last_ping_at=datetime.utcnow() - timedelta(minutes=5),
        )
        
        # Connection is stale after 2 minutes without ping
        assert conn.is_stale(timeout_seconds=120) is True
