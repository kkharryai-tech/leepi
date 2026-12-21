"""
History manager for message history and export.
"""

from typing import List, Dict, Any, Optional
from datetime import datetime
import json
import logging

from app.business.chat.models import ChatSession, ChatMessage, MessageRole
from app.business.chat.repository import IChatSessionRepository, IChatMessageRepository

logger = logging.getLogger(__name__)


class HistoryManager:
    """
    Manages chat history operations.
    
    Handles:
    - Message retrieval with pagination
    - History search
    - Context building for RAG
    """
    
    def __init__(
        self,
        session_repo: IChatSessionRepository,
        message_repo: IChatMessageRepository,
    ):
        """Initialize history manager."""
        self.session_repo = session_repo
        self.message_repo = message_repo
    
    async def get_recent_context(
        self,
        session_id: str,
        org_id: str,
        max_messages: int = 10,
        max_tokens: int = 2000,
    ) -> List[Dict[str, str]]:
        """
        Get recent messages for context.
        
        Returns messages in OpenAI format: [{"role": "...", "content": "..."}]
        """
        messages = await self.message_repo.get_recent(
            session_id=session_id,
            org_id=org_id,
            limit=max_messages,
        )
        
        # Convert to context format
        context = []
        total_tokens = 0
        
        for msg in reversed(messages):  # Oldest first
            msg_tokens = msg.tokens_used or len(msg.content.split())
            if total_tokens + msg_tokens > max_tokens:
                break
            
            context.append({
                "role": msg.role,
                "content": msg.content,
            })
            total_tokens += msg_tokens
        
        return context


class ExportManager:
    """
    Handles session export in various formats.
    """
    
    def __init__(
        self,
        session_repo: IChatSessionRepository,
        message_repo: IChatMessageRepository,
    ):
        """Initialize export manager."""
        self.session_repo = session_repo
        self.message_repo = message_repo
    
    async def export_json(
        self,
        session_id: str,
        org_id: str,
        include_metadata: bool = False,
    ) -> str:
        """Export session as JSON."""
        session = await self.session_repo.get_by_id(session_id, org_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")
        
        messages = await self.message_repo.list_by_session(
            session_id=session_id,
            org_id=org_id,
            page=1,
            page_size=10000,
        )
        
        export_data = {
            "session": {
                "id": session.id,
                "title": session.title,
                "created_at": session.created_at.isoformat() if session.created_at else None,
                "message_count": len(messages),
            },
            "messages": [
                {
                    "role": m.role,
                    "content": m.content,
                    "timestamp": m.created_at.isoformat() if m.created_at else None,
                }
                for m in messages
            ],
        }
        
        if include_metadata:
            export_data["metadata"] = {
                "document_ids": session.document_ids,
                "total_tokens": session.total_tokens_used,
                "exported_at": datetime.utcnow().isoformat(),
            }
        
        return json.dumps(export_data, indent=2)
    
    async def export_markdown(
        self,
        session_id: str,
        org_id: str,
    ) -> str:
        """Export session as Markdown."""
        session = await self.session_repo.get_by_id(session_id, org_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")
        
        messages = await self.message_repo.list_by_session(
            session_id=session_id,
            org_id=org_id,
            page=1,
            page_size=10000,
        )
        
        lines = [
            f"# {session.title or 'Chat Session'}",
            "",
            f"*Created: {session.created_at.strftime('%Y-%m-%d %H:%M') if session.created_at else 'Unknown'}*",
            "",
            "---",
            "",
        ]
        
        for msg in messages:
            if msg.role == MessageRole.USER:
                lines.append(f"**You:** {msg.content}")
            else:
                lines.append(f"**Assistant:** {msg.content}")
            lines.append("")
        
        return "\n".join(lines)
