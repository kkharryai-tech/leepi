"""
Pydantic schemas for the logging module.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ClientLogReport(BaseModel):
    """Schema for frontend log reports."""
    level: str = Field(..., description="Log level: debug, info, warn, error")
    message: str = Field(..., description="Log message")
    log_type: Optional[str] = Field(None, description="Type: react_error, api_error, js_error")
    stack: Optional[str] = Field(None, description="Stack trace if available")
    url: Optional[str] = Field(None, description="Page URL where error occurred")
    user_agent: Optional[str] = Field(None, alias="userAgent")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)

    class Config:
        populate_by_name = True


class LogRecordResponse(BaseModel):
    """Response schema for a single log record."""
    id: str
    org_id: Optional[str]
    user_id: Optional[str]
    source: str
    level: str
    log_type: Optional[str]
    message: str
    stack_trace: Optional[str]
    metadata: Dict[str, Any]
    correlation_id: Optional[str]
    logged_at: datetime


class LogSummaryResponse(BaseModel):
    """Response schema for log summary."""
    period_hours: int
    total_count: int
    by_source: Dict[str, int]
    by_level: Dict[str, int]
    by_type: Dict[str, int]
    error_rate_per_hour: float


class LogTimelinePoint(BaseModel):
    """Single point in timeline chart."""
    timestamp: datetime
    count: int
    errors: int
    warnings: int


class LogTimelineResponse(BaseModel):
    """Response schema for log timeline."""
    period_hours: int
    bucket_hours: int
    data: List[LogTimelinePoint]


class LogListResponse(BaseModel):
    """Response schema for log list."""
    logs: List[LogRecordResponse]
    total: int
    page: int
    page_size: int
