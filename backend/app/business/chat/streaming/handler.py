"""
Streaming handler for LLM responses.
"""

from typing import AsyncIterator, Optional, Dict, Any, Callable
from datetime import datetime
import asyncio
import logging

logger = logging.getLogger(__name__)


class StreamBuffer:
    """
    Buffers streaming tokens for efficient WebSocket delivery.
    """
    
    def __init__(self, min_chunk_size: int = 5, max_delay_ms: int = 50):
        """
        Initialize buffer.
        
        Args:
            min_chunk_size: Minimum characters before sending
            max_delay_ms: Maximum delay before flushing
        """
        self.min_chunk_size = min_chunk_size
        self.max_delay_ms = max_delay_ms
        self._buffer = ""
        self._last_flush = datetime.utcnow()
    
    def add(self, token: str) -> Optional[str]:
        """
        Add token to buffer.
        
        Returns chunk to send if buffer should flush, otherwise None.
        """
        self._buffer += token
        
        elapsed_ms = (datetime.utcnow() - self._last_flush).total_seconds() * 1000
        
        if len(self._buffer) >= self.min_chunk_size or elapsed_ms >= self.max_delay_ms:
            chunk = self._buffer
            self._buffer = ""
            self._last_flush = datetime.utcnow()
            return chunk
        
        return None
    
    def flush(self) -> Optional[str]:
        """Flush any remaining content."""
        if self._buffer:
            chunk = self._buffer
            self._buffer = ""
            return chunk
        return None


class StreamHandler:
    """
    Handles streaming LLM responses to clients.
    
    Supports:
    - Token buffering for efficiency
    - Error handling and recovery
    - Progress tracking
    """
    
    def __init__(self, buffer_size: int = 5):
        """Initialize stream handler."""
        self.buffer = StreamBuffer(min_chunk_size=buffer_size)
        self.total_tokens = 0
        self.start_time: Optional[datetime] = None
    
    async def process_stream(
        self,
        source_stream: AsyncIterator[str],
        on_chunk: Callable[[str, int], Any],
        on_complete: Optional[Callable[[int, int], Any]] = None,
    ) -> str:
        """
        Process a streaming LLM response.
        
        Args:
            source_stream: Async iterator of tokens
            on_chunk: Callback for each buffered chunk (chunk, index)
            on_complete: Optional callback on completion (tokens, duration_ms)
            
        Returns:
            Complete response text
        """
        self.start_time = datetime.utcnow()
        complete_text = ""
        chunk_index = 0
        
        try:
            async for token in source_stream:
                complete_text += token
                self.total_tokens += 1
                
                chunk = self.buffer.add(token)
                if chunk:
                    chunk_index += 1
                    await on_chunk(chunk, chunk_index)
            
            # Flush remaining
            final_chunk = self.buffer.flush()
            if final_chunk:
                chunk_index += 1
                await on_chunk(final_chunk, chunk_index)
            
        except Exception as e:
            logger.exception("Stream processing error")
            raise
        
        if on_complete:
            duration_ms = int((datetime.utcnow() - self.start_time).total_seconds() * 1000)
            await on_complete(self.total_tokens, duration_ms)
        
        return complete_text


class SSEFormatter:
    """
    Formats events for Server-Sent Events (SSE).
    """
    
    @staticmethod
    def format_event(
        event_type: str,
        data: Dict[str, Any],
        event_id: Optional[str] = None,
    ) -> str:
        """
        Format an SSE event.
        
        Args:
            event_type: Event type name
            data: Event data (will be JSON encoded)
            event_id: Optional event ID
            
        Returns:
            Formatted SSE string
        """
        import json
        
        lines = []
        if event_id:
            lines.append(f"id: {event_id}")
        lines.append(f"event: {event_type}")
        lines.append(f"data: {json.dumps(data)}")
        lines.append("")  # Empty line to end event
        
        return "\n".join(lines)
    
    @staticmethod
    def format_token(content: str) -> str:
        """Format a token event."""
        return SSEFormatter.format_event("token", {"content": content})
    
    @staticmethod
    def format_done(usage: Dict[str, int]) -> str:
        """Format completion event."""
        return SSEFormatter.format_event("done", {"usage": usage})
    
    @staticmethod
    def format_error(message: str) -> str:
        """Format error event."""
        return SSEFormatter.format_event("error", {"message": message})
