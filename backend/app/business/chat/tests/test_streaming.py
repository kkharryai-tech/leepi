"""
Tests for streaming submodule.
"""

import pytest
from datetime import datetime
from unittest.mock import AsyncMock


class TestStreamBuffer:
    """Tests for StreamBuffer."""

    def test_add_flushes_on_size(self):
        """Test buffer flushes when size reached."""
        from app.business.chat.streaming.handler import StreamBuffer
        
        buffer = StreamBuffer(min_chunk_size=5, max_delay_ms=1000)
        
        # Small tokens shouldn't flush
        result = buffer.add("Hi")
        assert result is None
        
        # Adding more should flush when size >= 5
        result = buffer.add("there")
        assert result == "Hithere"

    def test_flush_remaining(self):
        """Test flushing remaining content."""
        from app.business.chat.streaming.handler import StreamBuffer
        
        buffer = StreamBuffer(min_chunk_size=10)
        buffer.add("Hi")
        
        result = buffer.flush()
        assert result == "Hi"
        
        # Second flush should be empty
        result = buffer.flush()
        assert result is None


class TestStreamHandler:
    """Tests for StreamHandler."""

    @pytest.mark.asyncio
    async def test_process_stream(self):
        """Test processing a stream."""
        from app.business.chat.streaming.handler import StreamHandler
        
        handler = StreamHandler(buffer_size=1)  # Flush immediately
        
        chunks_received = []
        async def on_chunk(chunk, index):
            chunks_received.append(chunk)
        
        async def mock_stream():
            yield "Hello"
            yield " World"
        
        result = await handler.process_stream(mock_stream(), on_chunk)
        
        assert result == "Hello World"
        assert len(chunks_received) >= 2

    @pytest.mark.asyncio
    async def test_on_complete_callback(self):
        """Test completion callback."""
        from app.business.chat.streaming.handler import StreamHandler
        
        handler = StreamHandler()
        
        complete_called = []
        async def on_complete(tokens, duration_ms):
            complete_called.append({"tokens": tokens, "duration_ms": duration_ms})
        
        async def mock_stream():
            yield "Test"
        
        await handler.process_stream(
            mock_stream(),
            on_chunk=AsyncMock(),
            on_complete=on_complete,
        )
        
        assert len(complete_called) == 1
        assert complete_called[0]["tokens"] == 1


class TestSSEFormatter:
    """Tests for SSEFormatter."""

    def test_format_event(self):
        """Test event formatting."""
        from app.business.chat.streaming.handler import SSEFormatter
        
        result = SSEFormatter.format_event("test", {"key": "value"})
        
        assert "event: test" in result
        assert 'data: {"key": "value"}' in result

    def test_format_token(self):
        """Test token formatting."""
        from app.business.chat.streaming.handler import SSEFormatter
        
        result = SSEFormatter.format_token("Hello")
        
        assert "event: token" in result
        assert '"content": "Hello"' in result

    def test_format_done(self):
        """Test done formatting."""
        from app.business.chat.streaming.handler import SSEFormatter
        
        result = SSEFormatter.format_done({"tokens": 100})
        
        assert "event: done" in result
        assert '"usage"' in result
