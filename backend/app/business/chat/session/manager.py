"""
Session manager for context and lifecycle management.
"""

from typing import Optional, List, Dict, Any
from datetime import datetime
import logging

from app.business.chat.models import ChatSession, SessionStatus
from app.business.chat.repository import IChatSessionRepository

logger = logging.getLogger(__name__)


class SessionManager:
    """
    Manages session lifecycle and context.
    
    Handles:
    - Context window management (token limits)
    - Session summarization for long conversations
    - Retention policy enforcement
    """
    
    def __init__(
        self,
        session_repo: IChatSessionRepository,
        max_context_tokens: int = 4000,
    ):
        """Initialize session manager."""
        self.session_repo = session_repo
        self.max_context_tokens = max_context_tokens
    
    async def get_or_create_session(
        self,
        org_id: str,
        user_id: str,
        session_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
    ) -> ChatSession:
        """Get existing session or create new one."""
        if session_id:
            session = await self.session_repo.get_by_id(session_id, org_id)
            if session:
                return session
        
        # Create new session
        from uuid import uuid4
        session = ChatSession(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            document_ids=document_ids or [],
            collection_ids=[],
            status=SessionStatus.ACTIVE,
            message_count=0,
            total_tokens_used=0,
            is_pinned=False,
            settings_json={},
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        
        return await self.session_repo.create(session)
    
    def needs_summarization(self, session: ChatSession) -> bool:
        """Check if session needs context summarization."""
        return session.total_tokens_used > self.max_context_tokens * 0.8
    
    async def cleanup_expired_sessions(
        self,
        org_id: str,
        retention_days: int = 90,
    ) -> int:
        """Clean up expired sessions based on retention policy."""
        # Implementation would query and archive/delete old sessions
        return 0


class ContextWindow:
    """
    Manages conversation context within token limits.
    """
    
    def __init__(self, max_tokens: int = 4000):
        """Initialize context window."""
        self.max_tokens = max_tokens
        self.messages: List[Dict[str, Any]] = []
        self.total_tokens = 0
    
    def add_message(self, role: str, content: str, tokens: int) -> None:
        """Add message to context window."""
        self.messages.append({
            "role": role,
            "content": content,
            "tokens": tokens,
        })
        self.total_tokens += tokens
        
        # Trim oldest messages if over limit
        while self.total_tokens > self.max_tokens and len(self.messages) > 2:
            removed = self.messages.pop(0)
            self.total_tokens -= removed["tokens"]
    
    def get_context(self) -> List[Dict[str, str]]:
        """Get current context as list of messages."""
        return [
            {"role": m["role"], "content": m["content"]}
            for m in self.messages
        ]
    
    def clear(self) -> None:
        """Clear context window."""
        self.messages.clear()
        self.total_tokens = 0


class SessionSummarizer:
    """
    Summarizes long conversations to fit context window.
    """
    
    def __init__(self, llm_service=None):
        """Initialize summarizer."""
        self.llm_service = llm_service
    
    async def summarize(self, messages: List[Dict[str, str]]) -> str:
        """
        Create a summary of conversation history.
        
        Args:
            messages: List of message dicts with role and content
            
        Returns:
            Summary string
        """
        if not messages:
            return ""
        
        # Simple summarization (would use LLM in production)
        topics = []
        for msg in messages:
            if msg["role"] == "user" and len(msg["content"]) > 20:
                topics.append(msg["content"][:50])
        
        return f"Previous conversation covered: {', '.join(topics[:5])}"
