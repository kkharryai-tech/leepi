"""
Pydantic schemas for the chat module.

Schemas for API requests, responses, and WebSocket messages.
Aligned with APP_VISION.md Session/History endpoints (lines 4562-4654).
"""

from datetime import datetime
from typing import Optional, List, Dict, Any, Literal
from pydantic import BaseModel, Field, field_validator, ConfigDict


# =============================================================================
# Settings Schemas
# =============================================================================

class SessionSettings(BaseModel):
    """Per-session settings for chat behavior."""
    
    model: Optional[str] = Field(None, description="LLM model override")
    temperature: Optional[float] = Field(None, ge=0, le=2, description="LLM temperature")
    max_tokens: Optional[int] = Field(None, ge=100, le=4000, description="Max response tokens")
    include_citations: bool = Field(True, description="Include source citations")
    include_reasoning: bool = Field(False, description="Include chain-of-thought reasoning")
    web_search_enabled: bool = Field(False, description="Enable web search augmentation")


# =============================================================================
# Request Schemas
# =============================================================================

class Attachment(BaseModel):
    """Message attachment (file, image, or link)."""
    
    type: Literal["image", "file", "link"] = Field(..., description="Attachment type")
    url: str = Field(..., description="URL or path to attachment")
    name: str = Field(..., description="Display name")
    size_bytes: Optional[int] = Field(None, description="File size in bytes")
    mime_type: Optional[str] = Field(None, description="MIME type")


class CreateSessionRequest(BaseModel):
    """Request to create a new chat session."""
    
    title: Optional[str] = Field(None, max_length=500, description="Session title")
    document_ids: List[str] = Field(default_factory=list, description="Document IDs to scope")
    collection_ids: List[str] = Field(default_factory=list, description="Collection IDs to scope")
    settings: Optional[SessionSettings] = Field(None, description="Session settings")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Custom metadata")


class SendMessageRequest(BaseModel):
    """Request to send a message in a session."""
    
    content: str = Field(..., min_length=1, max_length=10000, description="Message content")
    stream: bool = Field(True, description="Enable streaming response")
    attachments: List[Attachment] = Field(default_factory=list, description="Attachments")
    models: Optional[List[str]] = Field(None, description="Specific models to use for comparison")
    document_ids: List[str] = Field(default_factory=list, description="Document IDs to scope")
    enable_reasoning: bool = Field(False, description="Enable chain-of-thought reasoning")
    web_search_enabled: Optional[bool] = Field(None, description="Enable web search (overrides session setting)")


class UpdateSessionRequest(BaseModel):
    """Request to update a session."""
    
    title: Optional[str] = Field(None, max_length=500, description="New title")
    document_ids: Optional[List[str]] = Field(None, description="New document scope")
    collection_ids: Optional[List[str]] = Field(None, description="New collection scope")
    is_pinned: Optional[bool] = Field(None, description="Pin/unpin session")
    settings: Optional[SessionSettings] = Field(None, description="Updated settings")


class MessageFeedbackRequest(BaseModel):
    """Request to submit feedback on a message."""

    rating: int = Field(..., ge=-1, le=1, description="Feedback: 1=positive, -1=negative, 0=retracted")
    text: Optional[str] = Field(None, max_length=1000, description="Feedback text")


class ExportSessionRequest(BaseModel):
    """Request to export a session."""
    
    format: Literal["json", "markdown", "pdf"] = Field("json", description="Export format")
    include_metadata: bool = Field(False, description="Include metadata in export")


# =============================================================================
# Response Schemas
# =============================================================================

class SessionSummary(BaseModel):
    """Lightweight session summary for lists."""
    
    id: str
    title: Optional[str] = None
    message_count: int = 0
    is_pinned: bool = False
    document_count: int = 0
    last_message_at: Optional[datetime] = None
    created_at: datetime
    
    model_config = ConfigDict(from_attributes=True)


class SessionResponse(BaseModel):
    """Full session response."""
    
    id: str
    title: Optional[str] = None
    document_ids: List[str] = Field(default_factory=list)
    collection_ids: List[str] = Field(default_factory=list)
    status: str = "active"
    message_count: int = 0
    total_tokens_used: int = 0
    is_pinned: bool = False
    expires_at: Optional[datetime] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    
    model_config = ConfigDict(from_attributes=True)


class Citation(BaseModel):
    """Source citation in a message.

    Matches the shape of RAG Citation dicts stored in ChatMessage.citations JSON column.
    """

    index: int = Field(..., ge=1, description="Citation number [1], [2], etc.")
    chunk_id: str = Field(..., description="ID of the cited chunk")
    document_id: str = Field(..., description="ID of the source document")
    document_title: str = Field(..., description="Title of the source document")
    text: str = Field(..., description="Cited text snippet")
    page_number: Optional[int] = Field(None, ge=1, description="Page number if applicable")
    relevance_score: float = Field(..., ge=0, le=1, description="Relevance score")
    highlight_color: str = Field("#3B82F6", description="Color for UI highlighting")


class MessageResponse(BaseModel):
    """Message response."""
    
    id: str
    session_id: str
    role: str
    content: str
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    confidence_score: Optional[float] = None
    reasoning: Optional[str] = None
    suggested_questions: List[str] = Field(default_factory=list)
    attachments: List[Dict[str, Any]] = Field(default_factory=list)
    status: str = "sent"
    tokens_used: int = 0
    feedback_rating: Optional[int] = None
    created_at: Optional[datetime] = None
    metadata_json: Optional[Dict[str, Any]] = Field(None, description="Response metadata (latency, model, strategy)")
    structured_sections: Optional[List[Dict[str, Any]]] = Field(None, description="SmartCard structured sections")

    model_config = ConfigDict(from_attributes=True)


class SessionListResponse(BaseModel):
    """Paginated list of sessions."""
    
    items: List[SessionSummary]
    total: int
    page: int
    page_size: int
    
    @property
    def has_next(self) -> bool:
        """Check if there is a next page."""
        return self.page * self.page_size < self.total
    
    @property
    def has_prev(self) -> bool:
        """Check if there is a previous page."""
        return self.page > 1


class MessageListResponse(BaseModel):
    """Paginated list of messages."""
    
    items: List[MessageResponse]
    total: int
    page: int
    page_size: int


class SessionExportResponse(BaseModel):
    """Session export response."""
    
    session_id: str
    format: str
    content: Optional[str] = None
    download_url: Optional[str] = None
    expires_at: Optional[datetime] = None


class ChatStatsResponse(BaseModel):
    """Chat statistics response."""

    total_sessions: int = 0
    active_sessions: int = 0
    total_messages: int = 0
    messages_today: int = 0
    total_tokens_used: int = 0
    avg_messages_per_session: float = 0.0
    avg_response_time_ms: float = 0.0


class ChatConfigResponse(BaseModel):
    """Public chat configuration exposed to the frontend."""

    confidence_no_results_threshold: float = Field(
        description="Below this score → NoResultsCard"
    )
    confidence_low_threshold: float = Field(
        description="Below this score → low-confidence badge"
    )


# =============================================================================
# WebSocket Schemas
# =============================================================================

class WSMessage(BaseModel):
    """WebSocket message envelope."""
    
    type: Literal["message", "typing", "ping", "subscribe", "unsubscribe"]
    payload: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class WSMessageChunk(BaseModel):
    """Streaming message chunk for WebSocket."""
    
    session_id: str
    message_id: str
    model_id: Optional[str] = None
    chunk: str
    chunk_index: int
    is_final: bool = False


class WSTypingIndicator(BaseModel):
    """Typing indicator for WebSocket."""
    
    session_id: str
    user_id: str
    is_typing: bool


class WSResponse(BaseModel):
    """WebSocket response envelope."""
    
    type: str
    payload: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    error: Optional[str] = None


class WSError(BaseModel):
    """WebSocket error response."""

    type: str = "error"
    code: str
    message: str
    details: Optional[Dict[str, Any]] = None


# =============================================================================
# Chat Session Sharing Schemas
# =============================================================================


class CreateChatShareRequest(BaseModel):
    """Request to create a shareable link for a chat session."""

    expires_in_hours: Optional[int] = Field(
        None, ge=1, le=720, description="Hours until link expires (None = never)"
    )


class ChatShareResponse(BaseModel):
    """Response after creating or fetching a chat share."""

    share_token: str
    share_url: str
    expires_at: Optional[datetime] = None
    access_count: int = 0
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class SharedChatMessage(BaseModel):
    """Public-safe chat message for shared sessions.

    Excludes: feedback_rating, tokens_used, metadata_json, rag_query_id,
    attachments, org_id — no private data leaked.
    """

    role: str
    content: str
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    suggested_questions: List[str] = Field(default_factory=list)
    created_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class SharedChatSessionResponse(BaseModel):
    """Public response for a shared chat session.

    No org_id, user_id, document_ids, or settings leaked.
    Only messages up to shared_at are included (snapshot semantics).
    """

    title: Optional[str] = None
    messages: List[SharedChatMessage] = Field(default_factory=list)
    message_count: int = 0
    created_at: Optional[datetime] = None
    share_token: str

    model_config = ConfigDict(from_attributes=True)
