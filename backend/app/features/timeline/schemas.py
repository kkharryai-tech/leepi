"""
Pydantic schemas for the timeline module.

Includes request and response schemas for:
- Document versions
- Snapshots
- Timeline entries
- Version comparison
"""

from datetime import datetime
from typing import Optional, List, Dict, Any
from enum import Enum

from pydantic import BaseModel, Field, ConfigDict, field_validator


# =============================================================================
# Enums
# =============================================================================


class VersionTypeEnum(str, Enum):
    """Version type enumeration."""
    AUTO = "auto"
    MANUAL = "manual"
    RESTORE = "restore"
    IMPORT = "import"


class SnapshotTypeEnum(str, Enum):
    """Snapshot type enumeration."""
    MANUAL = "manual"
    AUTO = "auto"
    MILESTONE = "milestone"


class TimelineEntryTypeEnum(str, Enum):
    """Timeline entry type enumeration."""
    CREATED = "created"
    UPDATED = "updated"
    SNAPSHOT = "snapshot"
    RESTORED = "restored"
    DELETED = "deleted"
    REPROCESSED = "reprocessed"
    TAGGED = "tagged"
    MOVED = "moved"


# =============================================================================
# Request Schemas
# =============================================================================


class CreateSnapshotRequest(BaseModel):
    """Request to create a manual snapshot."""
    name: str = Field(
        ...,
        min_length=1,
        max_length=255,
        description="Name for the snapshot",
    )
    description: Optional[str] = Field(
        None,
        max_length=1000,
        description="Optional description of the snapshot",
    )
    is_protected: bool = Field(
        False,
        description="Whether to protect from retention policies",
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        """Validate snapshot name."""
        v = v.strip()
        if not v:
            raise ValueError("Snapshot name cannot be empty")
        return v


class RestoreVersionRequest(BaseModel):
    """Request to restore a previous version."""
    version_id: str = Field(
        ...,
        description="ID of the version to restore",
    )
    reason: Optional[str] = Field(
        None,
        max_length=500,
        description="Reason for restoring this version",
    )
    create_snapshot: bool = Field(
        True,
        description="Whether to create a snapshot of current state before restore",
    )


class CompareVersionsRequest(BaseModel):
    """Request to compare two versions."""
    version_a_id: str = Field(
        ...,
        description="ID of the first version to compare",
    )
    version_b_id: str = Field(
        ...,
        description="ID of the second version to compare",
    )


class UpdateSnapshotRequest(BaseModel):
    """Request to update a snapshot."""
    name: Optional[str] = Field(
        None,
        min_length=1,
        max_length=255,
        description="New name for the snapshot",
    )
    description: Optional[str] = Field(
        None,
        max_length=1000,
        description="New description for the snapshot",
    )
    is_protected: Optional[bool] = Field(
        None,
        description="Whether to protect from retention policies",
    )


# =============================================================================
# Response Schemas
# =============================================================================


class DocumentVersionResponse(BaseModel):
    """Response schema for a document version."""
    id: str
    document_id: str
    version_number: int
    version_type: VersionTypeEnum
    content_hash: str
    title: Optional[str] = None
    file_size: Optional[int] = None
    word_count: Optional[int] = None
    page_count: Optional[int] = None
    change_summary: Optional[str] = None
    is_current: bool
    created_by_id: Optional[str] = None
    created_at: datetime
    metadata: Dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(from_attributes=True)

    @classmethod
    def from_orm_with_metadata(cls, obj: Any) -> "DocumentVersionResponse":
        """Create response from ORM object with metadata mapping."""
        return cls(
            id=obj.id,
            document_id=obj.document_id,
            version_number=obj.version_number,
            version_type=VersionTypeEnum(obj.version_type),
            content_hash=obj.content_hash,
            title=obj.title,
            file_size=obj.file_size,
            word_count=obj.word_count,
            page_count=obj.page_count,
            change_summary=obj.change_summary,
            is_current=obj.is_current,
            created_by_id=obj.created_by_id,
            created_at=obj.created_at,
            metadata=obj.metadata_json or {},
        )


class DocumentVersionDetailResponse(DocumentVersionResponse):
    """Detailed version response including content."""
    content: Optional[str] = None


class DocumentSnapshotResponse(BaseModel):
    """Response schema for a document snapshot."""
    id: str
    document_id: str
    version_id: Optional[str] = None
    version_number: Optional[int] = None
    name: str
    description: Optional[str] = None
    snapshot_type: SnapshotTypeEnum
    is_protected: bool
    created_by_id: Optional[str] = None
    created_at: datetime
    metadata: Dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(from_attributes=True)

    @classmethod
    def from_orm_with_version(cls, obj: Any) -> "DocumentSnapshotResponse":
        """Create response from ORM object with version info."""
        return cls(
            id=obj.id,
            document_id=obj.document_id,
            version_id=obj.version_id,
            version_number=obj.version.version_number if obj.version else None,
            name=obj.name,
            description=obj.description,
            snapshot_type=SnapshotTypeEnum(obj.snapshot_type),
            is_protected=obj.is_protected,
            created_by_id=obj.created_by_id,
            created_at=obj.created_at,
            metadata=obj.metadata_json or {},
        )


class TimelineEntryResponse(BaseModel):
    """Response schema for a timeline entry."""
    id: str
    document_id: str
    entry_type: TimelineEntryTypeEnum
    description: str
    version_id: Optional[str] = None
    version_number: Optional[int] = None
    snapshot_id: Optional[str] = None
    snapshot_name: Optional[str] = None
    user_name: Optional[str] = None
    user_avatar: Optional[str] = None
    created_by_id: Optional[str] = None
    created_at: datetime
    metadata: Dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(from_attributes=True)

    @classmethod
    def from_orm_with_relations(cls, obj: Any) -> "TimelineEntryResponse":
        """Create response from ORM object with relations."""
        return cls(
            id=obj.id,
            document_id=obj.document_id,
            entry_type=TimelineEntryTypeEnum(obj.entry_type),
            description=obj.description,
            version_id=obj.version_id,
            version_number=obj.version.version_number if obj.version else None,
            snapshot_id=obj.snapshot_id,
            snapshot_name=None,  # Would need eager loading
            user_name=obj.user_name,
            user_avatar=obj.user_avatar,
            created_by_id=obj.created_by_id,
            created_at=obj.created_at,
            metadata=obj.metadata_json or {},
        )


class TimelineResponse(BaseModel):
    """Paginated timeline response."""
    items: List[TimelineEntryResponse]
    total: int
    page: int
    page_size: int
    has_more: bool


class VersionListResponse(BaseModel):
    """Paginated version list response."""
    items: List[DocumentVersionResponse]
    total: int
    page: int
    page_size: int
    has_more: bool


class SnapshotListResponse(BaseModel):
    """Paginated snapshot list response."""
    items: List[DocumentSnapshotResponse]
    total: int
    page: int
    page_size: int
    has_more: bool


class VersionComparisonResponse(BaseModel):
    """Response for version comparison."""
    version_a: DocumentVersionResponse
    version_b: DocumentVersionResponse
    changes: Dict[str, Any] = Field(
        default_factory=dict,
        description="Detected changes between versions",
    )
    diff_summary: str = Field(
        default="",
        description="Human-readable summary of differences",
    )
    additions: int = Field(default=0, description="Number of additions")
    deletions: int = Field(default=0, description="Number of deletions")
    modifications: int = Field(default=0, description="Number of modifications")


class TimelineStatsResponse(BaseModel):
    """Response for timeline statistics."""
    document_id: str
    total_versions: int
    total_snapshots: int
    total_timeline_entries: int
    current_version_number: int
    oldest_version_date: Optional[datetime] = None
    latest_version_date: Optional[datetime] = None
    protected_snapshots_count: int
    average_changes_per_day: float


class RestoreResultResponse(BaseModel):
    """Response for a restore operation."""
    success: bool
    new_version: DocumentVersionResponse
    pre_restore_snapshot: Optional[DocumentSnapshotResponse] = None
    restored_from_version: DocumentVersionResponse
    message: str
