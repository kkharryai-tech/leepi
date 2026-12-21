"""
Tests for usage collector.

TDD: These tests are written FIRST, before implementation.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from datetime import datetime, timedelta
from uuid import uuid4

from app.observability.analytics.collectors.usage import UsageCollector
from app.observability.analytics.models import UsageEvent, EventType


class TestUsageCollector:
    """Test UsageCollector implementation."""

    @pytest.fixture
    def mock_event_repo(self):
        """Create a mock usage event repository."""
        return AsyncMock()

    @pytest.fixture
    def collector(self, mock_event_repo):
        """Create a UsageCollector with mocked dependencies."""
        return UsageCollector(event_repo=mock_event_repo)

    @pytest.mark.asyncio
    async def test_track_document_uploaded(self, collector, mock_event_repo, org_id, user_id):
        """Test tracking document upload event."""
        mock_event_repo.create.return_value = MagicMock(spec=UsageEvent)

        result = await collector.track_document_uploaded(
            org_id=org_id,
            user_id=user_id,
            document_id=str(uuid4()),
            filename="test.pdf",
            file_size=1024,
            file_type="pdf",
        )

        mock_event_repo.create.assert_called_once()
        call_args = mock_event_repo.create.call_args[0][0]
        assert call_args.event_type == EventType.DOCUMENT_UPLOADED
        assert call_args.storage_bytes == 1024
        assert call_args.metadata_json["filename"] == "test.pdf"

    @pytest.mark.asyncio
    async def test_track_document_processed(self, collector, mock_event_repo, org_id, user_id):
        """Test tracking document processed event."""
        mock_event_repo.create.return_value = MagicMock(spec=UsageEvent)

        result = await collector.track_document_processed(
            org_id=org_id,
            user_id=user_id,
            document_id=str(uuid4()),
            chunk_count=10,
            processing_time_ms=5000,
        )

        mock_event_repo.create.assert_called_once()
        call_args = mock_event_repo.create.call_args[0][0]
        assert call_args.event_type == EventType.DOCUMENT_PROCESSED
        assert call_args.duration_ms == 5000
        assert call_args.metadata_json["chunk_count"] == 10

    @pytest.mark.asyncio
    async def test_track_query_executed(self, collector, mock_event_repo, org_id, user_id):
        """Test tracking query execution event."""
        mock_event_repo.create.return_value = MagicMock(spec=UsageEvent)

        result = await collector.track_query_executed(
            org_id=org_id,
            user_id=user_id,
            query_id=str(uuid4()),
            tokens_used=1000,
            latency_ms=250,
            model="gpt-4",
            chunks_used=5,
        )

        mock_event_repo.create.assert_called_once()
        call_args = mock_event_repo.create.call_args[0][0]
        assert call_args.event_type == EventType.QUERY_EXECUTED
        assert call_args.tokens_used == 1000
        assert call_args.duration_ms == 250
        assert call_args.metadata_json["model"] == "gpt-4"

    @pytest.mark.asyncio
    async def test_track_chat_message(self, collector, mock_event_repo, org_id, user_id):
        """Test tracking chat message event."""
        mock_event_repo.create.return_value = MagicMock(spec=UsageEvent)

        result = await collector.track_chat_message(
            org_id=org_id,
            user_id=user_id,
            session_id=str(uuid4()),
            role="user",
            tokens_used=100,
        )

        mock_event_repo.create.assert_called_once()
        call_args = mock_event_repo.create.call_args[0][0]
        assert call_args.event_type == EventType.CHAT_MESSAGE
        assert call_args.metadata_json["role"] == "user"

    @pytest.mark.asyncio
    async def test_track_search_executed(self, collector, mock_event_repo, org_id, user_id):
        """Test tracking search execution event."""
        mock_event_repo.create.return_value = MagicMock(spec=UsageEvent)

        result = await collector.track_search_executed(
            org_id=org_id,
            user_id=user_id,
            search_id=str(uuid4()),
            result_count=15,
            latency_ms=80,
            search_type="hybrid",
        )

        mock_event_repo.create.assert_called_once()
        call_args = mock_event_repo.create.call_args[0][0]
        assert call_args.event_type == EventType.SEARCH_EXECUTED
        assert call_args.duration_ms == 80
        assert call_args.metadata_json["result_count"] == 15

    @pytest.mark.asyncio
    async def test_track_feedback_submitted(self, collector, mock_event_repo, org_id, user_id):
        """Test tracking feedback submission event."""
        mock_event_repo.create.return_value = MagicMock(spec=UsageEvent)

        result = await collector.track_feedback_submitted(
            org_id=org_id,
            user_id=user_id,
            message_id=str(uuid4()),
            rating=5,
            has_comment=True,
        )

        mock_event_repo.create.assert_called_once()
        call_args = mock_event_repo.create.call_args[0][0]
        assert call_args.event_type == EventType.FEEDBACK_SUBMITTED
        assert call_args.metadata_json["rating"] == 5

    @pytest.mark.asyncio
    async def test_track_generic_event(self, collector, mock_event_repo, org_id, user_id):
        """Test tracking a generic event."""
        mock_event_repo.create.return_value = MagicMock(spec=UsageEvent)

        result = await collector.track_event(
            org_id=org_id,
            user_id=user_id,
            event_type="custom_event",
            resource_type="custom",
            resource_id=str(uuid4()),
            tokens_used=500,
            storage_bytes=2048,
            duration_ms=150,
            metadata={"custom_field": "value"},
        )

        mock_event_repo.create.assert_called_once()
        call_args = mock_event_repo.create.call_args[0][0]
        assert call_args.event_type == "custom_event"
        assert call_args.tokens_used == 500
        assert call_args.metadata_json["custom_field"] == "value"

    @pytest.mark.asyncio
    async def test_get_usage_summary(self, collector, mock_event_repo, org_id):
        """Test getting usage summary for a time range."""
        events = [
            MagicMock(event_type=EventType.DOCUMENT_UPLOADED, storage_bytes=1024, tokens_used=0),
            MagicMock(event_type=EventType.DOCUMENT_UPLOADED, storage_bytes=2048, tokens_used=0),
            MagicMock(event_type=EventType.QUERY_EXECUTED, storage_bytes=0, tokens_used=1000),
            MagicMock(event_type=EventType.QUERY_EXECUTED, storage_bytes=0, tokens_used=1500),
            MagicMock(event_type=EventType.CHAT_MESSAGE, storage_bytes=0, tokens_used=200),
        ]
        mock_event_repo.get_events.return_value = events

        now = datetime.utcnow()
        result = await collector.get_usage_summary(
            org_id=org_id,
            start=now - timedelta(days=7),
            end=now,
        )

        assert result["document_uploads"] == 2
        assert result["queries_executed"] == 2
        assert result["chat_messages"] == 1
        assert result["total_storage_bytes"] == 3072
        assert result["total_tokens_used"] == 2700
