"""
Pydantic schemas for the audit module.

Provides request/response validation for audit operations.
"""

from datetime import datetime
from typing import Optional, Dict, Any, List
from enum import Enum
from pydantic import BaseModel, Field


class ExportFormat(str, Enum):
    """Supported export formats."""
    CSV = "csv"
    JSON = "json"


class AuditLogCreate(BaseModel):
    """Schema for creating an audit log entry."""

    action: str = Field(
        min_length=1,
        max_length=100,
        description="Action performed (e.g., 'document.created')",
    )
    resource_type: str = Field(
        min_length=1,
        max_length=50,
        description="Type of resource (e.g., 'document')",
    )
    resource_id: Optional[str] = Field(
        default=None,
        max_length=36,
        description="ID of the affected resource",
    )
    old_values: Optional[Dict[str, Any]] = Field(
        default=None,
        description="State before the action (for updates)",
    )
    new_values: Optional[Dict[str, Any]] = Field(
        default=None,
        description="State after the action",
    )
    extra_data: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional context",
    )


class AuditLogResponse(BaseModel):
    """Response schema for an audit log entry."""

    id: str
    org_id: str
    user_id: Optional[str] = None
    action: str
    resource_type: str
    resource_id: Optional[str] = None
    old_values: Optional[Dict[str, Any]] = None
    new_values: Optional[Dict[str, Any]] = None
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None
    request_id: Optional[str] = None
    endpoint: Optional[str] = None
    method: Optional[str] = None
    status_code: Optional[str] = None
    timestamp: datetime
    extra_data: Optional[Dict[str, Any]] = None

    class Config:
        from_attributes = True


class AuditLogListResponse(BaseModel):
    """Response schema for list of audit logs."""

    id: str
    user_id: Optional[str] = None
    action: str
    resource_type: str
    resource_id: Optional[str] = None
    ip_address: Optional[str] = None
    timestamp: datetime

    class Config:
        from_attributes = True


class AuditLogFilters(BaseModel):
    """Schema for audit log filtering options."""

    user_id: Optional[str] = Field(
        default=None,
        description="Filter by user ID",
    )
    action: Optional[str] = Field(
        default=None,
        description="Filter by action (supports prefix match with *)",
    )
    resource_type: Optional[str] = Field(
        default=None,
        description="Filter by resource type",
    )
    resource_id: Optional[str] = Field(
        default=None,
        description="Filter by resource ID",
    )
    start_date: Optional[datetime] = Field(
        default=None,
        description="Filter logs after this date",
    )
    end_date: Optional[datetime] = Field(
        default=None,
        description="Filter logs before this date",
    )
    ip_address: Optional[str] = Field(
        default=None,
        description="Filter by IP address",
    )
    request_id: Optional[str] = Field(
        default=None,
        description="Filter by request ID (correlation)",
    )

    class Config:
        extra = "forbid"


class AuditLogStats(BaseModel):
    """Schema for audit log statistics."""

    total_logs: int = Field(description="Total number of logs")
    logs_by_action: Dict[str, int] = Field(
        default_factory=dict,
        description="Count by action",
    )
    logs_by_resource_type: Dict[str, int] = Field(
        default_factory=dict,
        description="Count by resource type",
    )
    logs_by_user: Dict[str, int] = Field(
        default_factory=dict,
        description="Count by user ID",
    )
    logs_over_time: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Log counts over time",
    )
    date_range: Dict[str, Optional[str]] = Field(
        default_factory=dict,
        description="Date range of logs",
    )


class AuditLogExport(BaseModel):
    """Schema for audit log export request."""

    format: ExportFormat = Field(
        default=ExportFormat.CSV,
        description="Export format",
    )
    filters: Optional[AuditLogFilters] = Field(
        default=None,
        description="Filters to apply",
    )
    include_sensitive: bool = Field(
        default=False,
        description="Include old/new values (sensitive data)",
    )


class AuditLogExportResponse(BaseModel):
    """Response schema for export request."""

    filename: str = Field(description="Name of exported file")
    format: ExportFormat = Field(description="Export format")
    total_records: int = Field(description="Number of records exported")
    size_bytes: int = Field(description="File size in bytes")


class AuditContext(BaseModel):
    """Context information for audit logging."""

    user_id: Optional[str] = None
    org_id: Optional[str] = None
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None
    request_id: Optional[str] = None
    endpoint: Optional[str] = None
    method: Optional[str] = None
