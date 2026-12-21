"""
Pydantic schemas for the research module.

Request and response schemas for all research endpoints.
"""

from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, ConfigDict


# =============================================================================
# Session Schemas
# =============================================================================

class CreateResearchSessionRequest(BaseModel):
    """Request schema for creating a research session."""

    title: Optional[str] = Field(None, max_length=500, description="Session title")
    description: Optional[str] = Field(None, description="Session description")
    document_ids: List[str] = Field(default_factory=list, max_length=100, description="Document IDs to scope session")
    collection_ids: List[str] = Field(default_factory=list, max_length=50, description="Collection IDs to scope session")
    web_search_enabled: bool = Field(True, description="Enable web search")
    web_search_weight: float = Field(0.3, ge=0.0, le=1.0, description="Web search weight (0.0-1.0)")


class UpdateResearchSessionRequest(BaseModel):
    """Request schema for updating a research session."""

    title: Optional[str] = Field(None, max_length=500)
    description: Optional[str] = Field(None)
    status: Optional[str] = Field(None, pattern="^(active|completed|archived)$")
    web_search_enabled: Optional[bool] = None
    web_search_weight: Optional[float] = Field(None, ge=0.0, le=1.0)


class ResearchSessionResponse(BaseModel):
    """Response schema for research session."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    org_id: str
    created_by_id: Optional[str]
    title: Optional[str]
    description: Optional[str]
    document_ids: List[str]
    collection_ids: List[str]
    web_search_enabled: bool
    web_search_weight: float
    status: str
    message_count: int
    total_tokens_used: int
    report_requested: bool
    report_generated_at: Optional[datetime]
    report_file_path: Optional[str]
    created_at: datetime
    updated_at: Optional[datetime]


class ResearchSessionListResponse(BaseModel):
    """Response schema for listing research sessions."""

    sessions: List[ResearchSessionResponse]
    total: int
    page: int
    page_size: int


# =============================================================================
# Query Schemas
# =============================================================================

class ExecuteResearchQueryRequest(BaseModel):
    """Request schema for executing a research query."""

    query: str = Field(..., min_length=1, max_length=2000, description="Research query")
    web_search_enabled: bool = Field(True, description="Enable web search for this query")


class SourceAttribution(BaseModel):
    """Schema for source attribution (document or web)."""

    type: str = Field(..., pattern="^(document|web)$", description="Source type")
    title: str = Field(..., description="Source title")
    url: Optional[str] = Field(None, description="Source URL (for web results)")
    snippet: Optional[str] = Field(None, max_length=500, description="Text snippet")
    document_id: Optional[str] = Field(None, description="Document ID (for document sources)")
    page_number: Optional[int] = Field(None, description="Page number (for document sources)")
    relevance_score: Optional[float] = Field(None, ge=0.0, le=1.0)


class ResearchResponse(BaseModel):
    """Response schema for research query."""

    message_id: str
    query: str
    response: str
    sources: List[SourceAttribution]
    confidence_score: Optional[float] = Field(None, ge=0.0, le=1.0)
    tokens_used: int
    latency_ms: int
    has_web_results: bool
    web_results_count: int = 0


# =============================================================================
# Message Schemas
# =============================================================================

class ResearchMessageResponse(BaseModel):
    """Response schema for research message."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    session_id: str
    role: str
    query: Optional[str]
    response: Optional[str]
    sources: List[Dict[str, Any]]
    rag_citations: List[Dict[str, Any]]
    confidence_score: Optional[float]
    web_results: List[Dict[str, Any]]
    web_query_used: Optional[str]
    chart_requested: bool
    chart_spec: Optional[Dict[str, Any]]
    chart_image_path: Optional[str]
    tokens_used: int
    latency_ms: Optional[int]
    created_at: datetime


class ResearchMessageListResponse(BaseModel):
    """Response schema for listing research messages."""

    messages: List[ResearchMessageResponse]
    total: int
    page: int
    page_size: int


# =============================================================================
# Chart Schemas
# =============================================================================

class ChartSpecRequest(BaseModel):
    """Request schema for requesting a chart."""

    message_id: str = Field(..., description="Message ID to attach chart to")
    chart_type: str = Field(..., pattern="^(bar|line|pie|scatter)$", description="Chart type")
    title: str = Field(..., max_length=200, description="Chart title")
    x_field: Optional[str] = Field(None, description="X-axis field name")
    y_field: Optional[str] = Field(None, description="Y-axis field name")
    data: List[Dict[str, Any]] = Field(..., min_length=1, description="Chart data")


class ChartResponse(BaseModel):
    """Response schema for chart generation."""

    chart_id: str
    message_id: str
    chart_type: str
    chart_image_path: str
    file_size_bytes: int
    generation_time_ms: int


# =============================================================================
# Report Schemas
# =============================================================================

class GenerateReportRequest(BaseModel):
    """Request schema for generating a report."""

    include_charts: bool = Field(True, description="Include charts in report")
    summary_prompt: Optional[str] = Field(None, max_length=5000, description="Executive summary or custom summary prompt")
    title: Optional[str] = Field(None, max_length=500, description="Custom report title")


class AutoGenerateReportRequest(BaseModel):
    """Request to auto-generate a report from selected documents."""

    document_ids: List[str] = Field(..., min_length=1, max_length=100)
    title: Optional[str] = Field(None, max_length=500)
    focus_areas: Optional[List[str]] = Field(None, max_length=5,
        description="Optional focus areas to guide LLM query generation")
    include_charts: bool = Field(True)
    web_search_enabled: bool = Field(False)

    # Configurable query counts
    num_template_queries: int = Field(2, ge=0, le=5)
    num_llm_queries: int = Field(3, ge=0, le=10)
    include_closing_query: bool = Field(True)
    custom_queries: Optional[List[str]] = Field(None, max_length=10)


class ReportLimitsResponse(BaseModel):
    """Response schema for tier-based report generation limits."""

    tier: str
    max_template_queries: int
    max_llm_queries: int
    max_custom_queries: int
    web_search_allowed: bool


class ReportResponse(BaseModel):
    """Response schema for generated report."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    session_id: str
    title: Optional[str]
    format: str
    summary: Optional[str]
    total_messages: int
    total_charts: int
    file_path: str
    file_size_bytes: Optional[int]
    generation_time_ms: Optional[int]
    created_at: datetime


# =============================================================================
# Vector DB Persistence Schemas
# =============================================================================

class SaveQAPairsRequest(BaseModel):
    """Request schema for saving Q&A pairs to vector DB."""

    session_id: str = Field(..., description="Session ID to extract Q&A from")


class SavedQAPair(BaseModel):
    """Schema for a saved Q&A pair."""

    query: str
    response: str
    sources: List[SourceAttribution]
    vector_id: str
    embedding_model: str


class SaveQAPairsResponse(BaseModel):
    """Response schema for saved Q&A pairs."""

    session_id: str
    pairs_saved: int
    qa_pairs: List[SavedQAPair]
    total_tokens_embedded: int
    storage_time_ms: int


# =============================================================================
# Statistics Schemas
# =============================================================================

class ResearchStatsResponse(BaseModel):
    """Response schema for research statistics."""

    total_sessions: int
    active_sessions: int
    completed_sessions: int
    total_messages: int
    total_queries: int
    total_tokens_used: int
    web_searches_count: int
    reports_generated: int
    avg_messages_per_session: float
    avg_tokens_per_query: float
