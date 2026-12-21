"""
Tests for chat schemas.

Tests Pydantic schema validation and serialization.
TDD: These tests should FAIL until schemas.py is implemented.
"""

import pytest
from datetime import datetime
from uuid import uuid4


class TestSessionSettings:
    """Tests for SessionSettings schema."""

    def test_default_settings(self):
        """Test default session settings."""
        from app.business.chat.schemas import SessionSettings
        
        settings = SessionSettings()
        
        assert settings.model is None
        assert settings.temperature is None
        assert settings.max_tokens is None
        assert settings.include_citations is True
        assert settings.include_reasoning is False

    def test_custom_settings(self):
        """Test custom session settings."""
        from app.business.chat.schemas import SessionSettings
        
        settings = SessionSettings(
            model="gpt-4",
            temperature=0.7,
            max_tokens=2000,
            include_citations=True,
            include_reasoning=True,
        )
        
        assert settings.model == "gpt-4"
        assert settings.temperature == 0.7
        assert settings.max_tokens == 2000

    def test_temperature_validation(self):
        """Test temperature must be between 0 and 2."""
        from app.business.chat.schemas import SessionSettings
        from pydantic import ValidationError
        
        # Valid temperature
        settings = SessionSettings(temperature=1.5)
        assert settings.temperature == 1.5
        
        # Invalid temperatures
        with pytest.raises(ValidationError):
            SessionSettings(temperature=-0.1)
        
        with pytest.raises(ValidationError):
            SessionSettings(temperature=2.1)

    def test_max_tokens_validation(self):
        """Test max_tokens must be within range."""
        from app.business.chat.schemas import SessionSettings
        from pydantic import ValidationError
        
        # Valid max_tokens
        settings = SessionSettings(max_tokens=1000)
        assert settings.max_tokens == 1000
        
        # Invalid max_tokens
        with pytest.raises(ValidationError):
            SessionSettings(max_tokens=50)  # Too low
        
        with pytest.raises(ValidationError):
            SessionSettings(max_tokens=5000)  # Too high


class TestCreateSessionRequest:
    """Tests for CreateSessionRequest schema."""

    def test_minimal_request(self):
        """Test creating session with minimal fields."""
        from app.business.chat.schemas import CreateSessionRequest
        
        request = CreateSessionRequest()
        
        assert request.title is None
        assert request.document_ids == []
        assert request.collection_ids == []
        assert request.settings is None
        assert request.metadata is None

    def test_full_request(self):
        """Test creating session with all fields."""
        from app.business.chat.schemas import CreateSessionRequest, SessionSettings
        
        request = CreateSessionRequest(
            title="Q4 Analysis Discussion",
            document_ids=["doc_abc123", "doc_def456"],
            collection_ids=["col_xyz"],
            settings=SessionSettings(temperature=0.7),
            metadata={"project": "quarterly-review"},
        )
        
        assert request.title == "Q4 Analysis Discussion"
        assert len(request.document_ids) == 2
        assert request.settings.temperature == 0.7
        assert request.metadata["project"] == "quarterly-review"

    def test_title_max_length(self):
        """Test title max length validation."""
        from app.business.chat.schemas import CreateSessionRequest
        from pydantic import ValidationError
        
        # Valid title
        request = CreateSessionRequest(title="A" * 500)
        assert len(request.title) == 500
        
        # Too long
        with pytest.raises(ValidationError):
            CreateSessionRequest(title="A" * 501)


class TestSendMessageRequest:
    """Tests for SendMessageRequest schema."""

    def test_basic_message(self):
        """Test sending a basic message."""
        from app.business.chat.schemas import SendMessageRequest
        
        request = SendMessageRequest(content="What were the Q4 revenue figures?")
        
        assert request.content == "What were the Q4 revenue figures?"
        assert request.stream is True  # Default
        assert request.attachments == []

    def test_message_with_attachments(self):
        """Test message with attachments."""
        from app.business.chat.schemas import SendMessageRequest, Attachment
        
        request = SendMessageRequest(
            content="Here is the file",
            attachments=[
                Attachment(type="file", url="/uploads/doc.pdf", name="doc.pdf")
            ],
            stream=False,
        )
        
        assert len(request.attachments) == 1
        assert request.attachments[0].type == "file"
        assert request.stream is False

    def test_content_min_length(self):
        """Test content min length validation."""
        from app.business.chat.schemas import SendMessageRequest
        from pydantic import ValidationError
        
        # Empty content
        with pytest.raises(ValidationError):
            SendMessageRequest(content="")

    def test_content_max_length(self):
        """Test content max length validation."""
        from app.business.chat.schemas import SendMessageRequest
        from pydantic import ValidationError
        
        # Valid content
        request = SendMessageRequest(content="A" * 10000)
        assert len(request.content) == 10000
        
        # Too long
        with pytest.raises(ValidationError):
            SendMessageRequest(content="A" * 10001)


class TestAttachment:
    """Tests for Attachment schema."""

    def test_valid_attachment_types(self):
        """Test valid attachment types."""
        from app.business.chat.schemas import Attachment
        
        for type_name in ["image", "file", "link"]:
            attachment = Attachment(type=type_name, url="/path", name="test")
            assert attachment.type == type_name

    def test_invalid_attachment_type(self):
        """Test invalid attachment type."""
        from app.business.chat.schemas import Attachment
        from pydantic import ValidationError
        
        with pytest.raises(ValidationError):
            Attachment(type="video", url="/path", name="test")


class TestUpdateSessionRequest:
    """Tests for UpdateSessionRequest schema."""

    def test_partial_update(self):
        """Test updating session with partial fields."""
        from app.business.chat.schemas import UpdateSessionRequest
        
        request = UpdateSessionRequest(title="New Title")
        
        assert request.title == "New Title"
        assert request.document_ids is None
        assert request.is_pinned is None

    def test_pin_session(self):
        """Test pinning a session."""
        from app.business.chat.schemas import UpdateSessionRequest
        
        request = UpdateSessionRequest(is_pinned=True)
        
        assert request.is_pinned is True


class TestMessageFeedbackRequest:
    """Tests for binary feedback schema (1=up, -1=down, 0=retract)."""

    def test_accepts_positive_feedback(self):
        """Test thumbs up (rating=1)."""
        from app.business.chat.schemas import MessageFeedbackRequest

        req = MessageFeedbackRequest(rating=1)
        assert req.rating == 1

    def test_accepts_negative_feedback(self):
        """Test thumbs down (rating=-1)."""
        from app.business.chat.schemas import MessageFeedbackRequest

        req = MessageFeedbackRequest(rating=-1)
        assert req.rating == -1

    def test_accepts_retract(self):
        """Test retract/toggle-off (rating=0)."""
        from app.business.chat.schemas import MessageFeedbackRequest

        req = MessageFeedbackRequest(rating=0)
        assert req.rating == 0

    def test_rejects_old_scale_value_5(self):
        """Test that old 1-5 scale values are rejected."""
        from app.business.chat.schemas import MessageFeedbackRequest
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            MessageFeedbackRequest(rating=5)

    def test_rejects_old_scale_value_2(self):
        """Test that old 1-5 scale intermediate values are rejected."""
        from app.business.chat.schemas import MessageFeedbackRequest
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            MessageFeedbackRequest(rating=2)

    def test_rejects_out_of_range_negative(self):
        """Test that values below -1 are rejected."""
        from app.business.chat.schemas import MessageFeedbackRequest
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            MessageFeedbackRequest(rating=-2)

    def test_accepts_optional_text(self):
        """Test feedback with optional text comment."""
        from app.business.chat.schemas import MessageFeedbackRequest

        req = MessageFeedbackRequest(rating=1, text="Good answer")
        assert req.text == "Good answer"

    def test_rejects_text_over_1000_chars(self):
        """Test feedback text max length enforcement."""
        from app.business.chat.schemas import MessageFeedbackRequest
        from pydantic import ValidationError

        # Valid at boundary
        req = MessageFeedbackRequest(rating=1, text="A" * 1000)
        assert len(req.text) == 1000

        # Exceeds limit
        with pytest.raises(ValidationError):
            MessageFeedbackRequest(rating=1, text="A" * 1001)


class TestExportSessionRequest:
    """Tests for ExportSessionRequest schema."""

    def test_default_format(self):
        """Test default export format."""
        from app.business.chat.schemas import ExportSessionRequest
        
        request = ExportSessionRequest()
        
        assert request.format == "json"
        assert request.include_metadata is False

    def test_valid_formats(self):
        """Test valid export formats."""
        from app.business.chat.schemas import ExportSessionRequest
        
        for fmt in ["json", "markdown", "pdf"]:
            request = ExportSessionRequest(format=fmt)
            assert request.format == fmt

    def test_invalid_format(self):
        """Test invalid export format."""
        from app.business.chat.schemas import ExportSessionRequest
        from pydantic import ValidationError
        
        with pytest.raises(ValidationError):
            ExportSessionRequest(format="csv")


class TestSessionResponse:
    """Tests for SessionResponse schema."""

    def test_from_model(self, org_id, user_id):
        """Test creating response from model."""
        from app.business.chat.schemas import SessionResponse
        from app.business.chat.models import ChatSession, SessionStatus
        
        session = ChatSession(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            title="Test Session",
            document_ids=["doc-1"],
            collection_ids=[],
            status=SessionStatus.ACTIVE,
            message_count=5,
            total_tokens_used=1000,
            is_pinned=True,
            settings_json={},
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        
        response = SessionResponse.model_validate(session)
        
        assert response.title == "Test Session"
        assert response.message_count == 5
        assert response.is_pinned is True


class TestMessageResponse:
    """Tests for MessageResponse schema."""

    def test_from_model(self, org_id, session_id):
        """Test creating response from model."""
        from app.business.chat.schemas import MessageResponse
        from app.business.chat.models import ChatMessage, MessageRole, MessageStatus
        
        message = ChatMessage(
            id=str(uuid4()),
            org_id=org_id,
            session_id=session_id,
            role=MessageRole.ASSISTANT,
            content="The answer is...",
            citations=[{"document_id": "doc-1", "text": "excerpt"}],
            confidence_score=0.95,
            status=MessageStatus.SENT,
            tokens_used=100,
            created_at=datetime.utcnow(),
            attachments=[],
            suggested_questions=[],
        )
        
        response = MessageResponse.model_validate(message)
        
        assert response.role == "assistant"
        assert response.content == "The answer is..."
        assert response.confidence_score == 0.95


class TestSessionListResponse:
    """Tests for SessionListResponse schema."""

    def test_pagination(self):
        """Test list response with pagination."""
        from app.business.chat.schemas import SessionListResponse, SessionSummary
        
        response = SessionListResponse(
            items=[
                SessionSummary(
                    id="sess-1",
                    title="Session 1",
                    message_count=5,
                    is_pinned=False,
                    document_count=2,
                    created_at=datetime.utcnow(),
                )
            ],
            total=10,
            page=1,
            page_size=20,
        )
        
        assert len(response.items) == 1
        assert response.total == 10
        assert response.page == 1


class TestWSMessage:
    """Tests for WebSocket message schemas."""

    def test_ws_message(self):
        """Test WebSocket message envelope."""
        from app.business.chat.schemas import WSMessage
        
        msg = WSMessage(
            type="message",
            payload={"session_id": "sess-1", "content": "Hello"},
        )
        
        assert msg.type == "message"
        assert msg.payload["content"] == "Hello"
        assert msg.timestamp is not None

    def test_valid_message_types(self):
        """Test valid WebSocket message types."""
        from app.business.chat.schemas import WSMessage
        
        for msg_type in ["message", "typing", "ping", "subscribe", "unsubscribe"]:
            msg = WSMessage(type=msg_type, payload={})
            assert msg.type == msg_type

    def test_invalid_message_type(self):
        """Test invalid WebSocket message type."""
        from app.business.chat.schemas import WSMessage
        from pydantic import ValidationError
        
        with pytest.raises(ValidationError):
            WSMessage(type="invalid", payload={})


class TestWSMessageChunk:
    """Tests for WSMessageChunk schema."""

    def test_chunk(self):
        """Test streaming message chunk."""
        from app.business.chat.schemas import WSMessageChunk
        
        chunk = WSMessageChunk(
            session_id="sess-1",
            message_id="msg-1",
            chunk="Hello",
            chunk_index=0,
            is_final=False,
        )
        
        assert chunk.chunk == "Hello"
        assert chunk.is_final is False


class TestWSResponse:
    """Tests for WSResponse schema."""

    def test_response(self):
        """Test WebSocket response."""
        from app.business.chat.schemas import WSResponse
        
        response = WSResponse(
            type="message_complete",
            payload={"message_id": "msg-1"},
        )
        
        assert response.type == "message_complete"


class TestChatStatsResponse:
    """Tests for ChatStatsResponse schema."""

    def test_stats(self):
        """Test chat statistics response."""
        from app.business.chat.schemas import ChatStatsResponse
        
        stats = ChatStatsResponse(
            total_sessions=100,
            active_sessions=50,
            total_messages=1000,
            messages_today=25,
            total_tokens_used=150000,
            avg_messages_per_session=10.0,
            avg_response_time_ms=250.5,
        )
        
        assert stats.total_sessions == 100
        assert stats.avg_response_time_ms == 250.5
