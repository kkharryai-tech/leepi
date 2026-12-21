"""Tests for ChatSessionShare model, repository, and schemas.

Covers:
- Model creation and defaults
- Repository CRUD operations (create, get_by_token, get_by_session,
  increment_access_count, revoke)
- Schema validation (CreateChatShareRequest, ChatShareResponse,
  SharedChatMessage, SharedChatSessionResponse)
- Edge cases: expired share, revoked share, snapshot semantics
"""

import pytest
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

from app.business.chat.models import ChatSessionShare
from app.business.chat.schemas import (
    CreateChatShareRequest,
    ChatShareResponse,
    SharedChatMessage,
    SharedChatSessionResponse,
)


# =============================================================================
# Model Tests
# =============================================================================


class TestChatSessionShareModel:
    """Tests for ChatSessionShare SQLAlchemy model."""

    def test_create_with_defaults(self):
        """Model initializes with correct defaults."""
        share = ChatSessionShare(
            share_token="test_token_abc",
            session_id="sess-001",
            org_id="org-001",
            created_by_id="user-001",
        )
        assert share.share_token == "test_token_abc"
        assert share.session_id == "sess-001"
        assert share.org_id == "org-001"
        assert share.access_count == 0
        assert share.is_active is True
        assert share.is_deleted is False
        assert share.expires_at is None
        assert share.shared_at is not None

    def test_create_with_expiry(self):
        """Model accepts optional expires_at."""
        expiry = datetime.utcnow() + timedelta(hours=24)
        share = ChatSessionShare(
            share_token="token_exp",
            session_id="sess-002",
            org_id="org-001",
            expires_at=expiry,
        )
        assert share.expires_at == expiry

    def test_shared_at_defaults_to_now(self):
        """shared_at is set to current time by default."""
        before = datetime.utcnow()
        share = ChatSessionShare(
            share_token="token_time",
            session_id="sess-003",
            org_id="org-001",
        )
        after = datetime.utcnow()
        assert before <= share.shared_at <= after

    def test_tablename(self):
        """Model has correct table name."""
        assert ChatSessionShare.__tablename__ == "chat_session_shares"


# =============================================================================
# Repository Tests
# =============================================================================


class TestChatSessionShareRepository:
    """Tests for ChatSessionShareRepository async operations."""

    @pytest.fixture
    def mock_db(self):
        """Create mock AsyncSession."""
        db = AsyncMock()
        db.execute = AsyncMock()
        db.flush = AsyncMock()
        db.refresh = AsyncMock()
        db.add = MagicMock()
        return db

    @pytest.fixture
    def repo(self, mock_db):
        """Create repository with mock db."""
        from app.business.chat.repository import ChatSessionShareRepository
        return ChatSessionShareRepository(mock_db)

    @pytest.mark.asyncio
    async def test_create(self, repo, mock_db):
        """create() adds, flushes, and refreshes."""
        share = ChatSessionShare(
            share_token="create_token",
            session_id="sess-001",
            org_id="org-001",
        )
        await repo.create(share)

        mock_db.add.assert_called_once_with(share)
        mock_db.flush.assert_awaited_once()
        mock_db.refresh.assert_awaited_once_with(share)

    @pytest.mark.asyncio
    async def test_get_by_token_found(self, repo, mock_db):
        """get_by_token() returns share when found."""
        mock_share = MagicMock()
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_share
        mock_db.execute.return_value = mock_result

        result = await repo.get_by_token("found_token")
        assert result == mock_share

    @pytest.mark.asyncio
    async def test_get_by_token_not_found(self, repo, mock_db):
        """get_by_token() returns None when not found."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_db.execute.return_value = mock_result

        result = await repo.get_by_token("missing_token")
        assert result is None

    @pytest.mark.asyncio
    async def test_get_by_session(self, repo, mock_db):
        """get_by_session() returns share for session+org."""
        mock_share = MagicMock()
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_share
        mock_db.execute.return_value = mock_result

        result = await repo.get_by_session("sess-001", "org-001")
        assert result == mock_share

    @pytest.mark.asyncio
    async def test_increment_access_count(self, repo, mock_db):
        """increment_access_count() calls UPDATE with atomic increment."""
        await repo.increment_access_count("share-001")
        mock_db.execute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_revoke_found(self, repo, mock_db):
        """revoke() returns True when share exists."""
        mock_result = MagicMock()
        mock_result.rowcount = 1
        mock_db.execute.return_value = mock_result

        result = await repo.revoke("sess-001", "org-001")
        assert result is True

    @pytest.mark.asyncio
    async def test_revoke_not_found(self, repo, mock_db):
        """revoke() returns False when no active share."""
        mock_result = MagicMock()
        mock_result.rowcount = 0
        mock_db.execute.return_value = mock_result

        result = await repo.revoke("sess-999", "org-001")
        assert result is False


# =============================================================================
# Schema Tests
# =============================================================================


class TestCreateChatShareRequest:
    """Tests for CreateChatShareRequest validation."""

    def test_default_no_expiry(self):
        """Default has no expiry."""
        req = CreateChatShareRequest()
        assert req.expires_in_hours is None

    def test_valid_expiry(self):
        """Accepts valid expiry hours."""
        req = CreateChatShareRequest(expires_in_hours=24)
        assert req.expires_in_hours == 24

    def test_min_expiry(self):
        """Accepts minimum 1 hour."""
        req = CreateChatShareRequest(expires_in_hours=1)
        assert req.expires_in_hours == 1

    def test_max_expiry(self):
        """Accepts maximum 720 hours (30 days)."""
        req = CreateChatShareRequest(expires_in_hours=720)
        assert req.expires_in_hours == 720

    def test_invalid_zero_expiry(self):
        """Rejects 0 hours."""
        with pytest.raises(Exception):
            CreateChatShareRequest(expires_in_hours=0)

    def test_invalid_negative_expiry(self):
        """Rejects negative hours."""
        with pytest.raises(Exception):
            CreateChatShareRequest(expires_in_hours=-1)


class TestChatShareResponse:
    """Tests for ChatShareResponse schema."""

    def test_full_response(self):
        """Creates response with all fields."""
        resp = ChatShareResponse(
            share_token="tok123",
            share_url="https://leepi.ai/share/chat/tok123",
            expires_at=None,
            access_count=5,
            created_at=datetime(2026, 2, 21, 12, 0),
        )
        assert resp.share_token == "tok123"
        assert resp.access_count == 5
        assert resp.expires_at is None


class TestSharedChatMessage:
    """Tests for SharedChatMessage public schema."""

    def test_minimal_message(self):
        """Creates message with role and content only."""
        msg = SharedChatMessage(role="user", content="Hello!")
        assert msg.role == "user"
        assert msg.content == "Hello!"
        assert msg.citations == []
        assert msg.suggested_questions == []

    def test_assistant_message_with_citations(self):
        """Creates assistant message with citations."""
        msg = SharedChatMessage(
            role="assistant",
            content="The answer is...",
            citations=[{"document_title": "Doc A", "text": "excerpt"}],
            suggested_questions=["What else?"],
        )
        assert len(msg.citations) == 1
        assert len(msg.suggested_questions) == 1

    def test_no_private_fields(self):
        """SharedChatMessage has no private fields."""
        msg = SharedChatMessage(role="user", content="test")
        # These fields should NOT exist on the public schema
        assert not hasattr(msg, "feedback_rating")
        assert not hasattr(msg, "tokens_used")
        assert not hasattr(msg, "metadata_json")
        assert not hasattr(msg, "rag_query_id")
        assert not hasattr(msg, "attachments")


class TestSharedChatSessionResponse:
    """Tests for SharedChatSessionResponse public schema."""

    def test_full_response(self):
        """Creates shared session response with messages."""
        resp = SharedChatSessionResponse(
            title="Test Chat",
            messages=[
                SharedChatMessage(role="user", content="Hi"),
                SharedChatMessage(role="assistant", content="Hello!"),
            ],
            message_count=2,
            created_at=datetime(2026, 2, 21),
            share_token="tok_abc",
        )
        assert resp.title == "Test Chat"
        assert len(resp.messages) == 2
        assert resp.message_count == 2

    def test_no_private_fields(self):
        """Response has no org_id, user_id, or document_ids."""
        resp = SharedChatSessionResponse(
            title="Test",
            messages=[],
            message_count=0,
            share_token="tok",
        )
        assert not hasattr(resp, "org_id")
        assert not hasattr(resp, "user_id")
        assert not hasattr(resp, "document_ids")
        assert not hasattr(resp, "settings_json")
