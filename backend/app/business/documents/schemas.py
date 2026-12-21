"""
Pydantic schemas for the documents module.

Request and response schemas for document API endpoints.
"""

from datetime import datetime
from typing import Optional, List, Dict, Any
from enum import Enum

from pydantic import BaseModel, Field, field_validator, ConfigDict


# ============================================================================
# Enums
# ============================================================================


class DocumentStatusEnum(str, Enum):
    """Document processing status."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class ChunkingStrategyEnum(str, Enum):
    """Chunking strategy options."""
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"


class SortByEnum(str, Enum):
    """Sort field options for document listing."""
    CREATED_AT = "created_at"
    UPDATED_AT = "updated_at"
    TITLE = "title"
    FILE_SIZE = "file_size"


class SortOrderEnum(str, Enum):
    """Sort order options."""
    ASC = "asc"
    DESC = "desc"


# ============================================================================
# Request Schemas
# ============================================================================


class DocumentUploadRequest(BaseModel):
    """Metadata for document upload (file sent separately as multipart)."""

    title: Optional[str] = Field(
        None,
        max_length=500,
        description="Display title for the document. Defaults to filename if not provided.",
    )
    collection_id: Optional[str] = Field(
        None,
        description="ID of collection to add document to.",
    )
    tags: List[str] = Field(
        default_factory=list,
        max_length=20,
        description="List of tag names to apply to the document.",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata to store with the document.",
    )

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, v: List[str]) -> List[str]:
        """Validate tag names."""
        if v:
            for tag in v:
                if not tag or len(tag) > 100:
                    raise ValueError("Tag names must be 1-100 characters")
        return v


class DocumentUpdateRequest(BaseModel):
    """Request to update document metadata."""

    title: Optional[str] = Field(
        None,
        max_length=500,
        description="New title for the document.",
    )
    collection_id: Optional[str] = Field(
        None,
        description="ID of collection to move document to. Use empty string to remove from collection.",
    )
    tags: Optional[List[str]] = Field(
        None,
        description="New list of tags. Replaces existing tags.",
    )
    metadata: Optional[Dict[str, Any]] = Field(
        None,
        description="Additional metadata. Merged with existing metadata.",
    )


class DocumentListRequest(BaseModel):
    """Query parameters for listing documents."""

    page: int = Field(1, ge=1, description="Page number (1-indexed)")
    page_size: int = Field(20, ge=1, le=100, description="Items per page")
    status: Optional[DocumentStatusEnum] = Field(
        None,
        description="Filter by processing status",
    )
    file_type: Optional[str] = Field(
        None,
        max_length=50,
        description="Filter by file type (e.g., 'pdf', 'docx')",
    )
    collection_id: Optional[str] = Field(
        None,
        description="Filter by collection ID",
    )
    tag: Optional[str] = Field(
        None,
        max_length=100,
        description="Filter by tag name",
    )
    search: Optional[str] = Field(
        None,
        max_length=255,
        description="Search in document titles",
    )
    sort_by: SortByEnum = Field(
        SortByEnum.CREATED_AT,
        description="Field to sort by",
    )
    sort_order: SortOrderEnum = Field(
        SortOrderEnum.DESC,
        description="Sort order",
    )
    exclude_user_id: Optional[str] = Field(
        None,
        description="Exclude docs created by this user_id (for 'what did others upload?' queries)",
    )


class ChunkingConfigRequest(BaseModel):
    """Configuration for document chunking."""

    strategy: ChunkingStrategyEnum = Field(
        default=ChunkingStrategyEnum.RECURSIVE,
        description="Chunking strategy to use",
    )
    chunk_size: int = Field(
        default=1000,
        ge=100,
        le=4000,
        description="Target chunk size in characters",
    )
    chunk_overlap: int = Field(
        default=200,
        ge=0,
        le=500,
        description="Overlap between consecutive chunks",
    )

    @field_validator("chunk_overlap")
    @classmethod
    def validate_overlap(cls, v: int, info) -> int:
        """Ensure overlap is less than chunk size."""
        chunk_size = info.data.get("chunk_size", 1000)
        if v >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        return v


class ReprocessRequest(BaseModel):
    """Request to reprocess a document."""

    chunking_config: Optional[ChunkingConfigRequest] = Field(
        None,
        description="New chunking configuration. Uses previous config if not provided.",
    )
    force: bool = Field(
        False,
        description="Reprocess even if already completed successfully.",
    )


class BulkDeleteRequest(BaseModel):
    """Request to delete multiple documents."""

    document_ids: List[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of document IDs to delete (max 100)",
    )


class BulkMoveRequest(BaseModel):
    """Request to move multiple documents to a folder."""

    document_ids: List[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of document IDs to move (max 100)",
    )
    folder_id: Optional[str] = Field(
        None,
        description="Target folder ID (null to move to root)",
    )


class CollectionCreateRequest(BaseModel):
    """Request to create a document collection/folder."""

    name: str = Field(
        ...,
        min_length=1,
        max_length=255,
        description="Collection name (unique per organization)",
    )
    description: Optional[str] = Field(
        None,
        max_length=1000,
        description="Collection description",
    )
    color: Optional[str] = Field(
        None,
        pattern=r"^#[0-9A-Fa-f]{6}$",
        description="Hex color code (e.g., #FF5733)",
    )
    icon: Optional[str] = Field(
        None,
        max_length=50,
        description="Icon identifier",
    )
    parent_id: Optional[str] = Field(
        None,
        description="Parent folder ID for nested folder creation",
    )


class CollectionUpdateRequest(BaseModel):
    """Request to update a collection."""

    name: Optional[str] = Field(
        None,
        min_length=1,
        max_length=255,
        description="New collection name",
    )
    description: Optional[str] = Field(
        None,
        max_length=1000,
        description="New description",
    )
    color: Optional[str] = Field(
        None,
        pattern=r"^#[0-9A-Fa-f]{6}$",
        description="New hex color code",
    )
    icon: Optional[str] = Field(
        None,
        max_length=50,
        description="New icon identifier",
    )


class CollectionDocumentsRequest(BaseModel):
    """Request to add/remove documents from a collection."""

    document_ids: List[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of document IDs",
    )


class TagCreateRequest(BaseModel):
    """Request to create a document tag."""

    name: str = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Tag name (unique per organization)",
    )
    color: Optional[str] = Field(
        None,
        pattern=r"^#[0-9A-Fa-f]{6}$",
        description="Hex color code",
    )


# ============================================================================
# Response Schemas
# ============================================================================


class TagResponse(BaseModel):
    """Response for a document tag."""

    id: str
    name: str
    color: Optional[str] = None
    document_count: int = 0
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class CollectionSummary(BaseModel):
    """Summary of a collection for inclusion in document responses."""

    id: str
    name: str
    color: Optional[str] = None
    icon: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)


class CollectionResponse(BaseModel):
    """Full response for a document collection."""

    id: str
    name: str
    description: Optional[str] = None
    color: Optional[str] = None
    icon: Optional[str] = None
    is_default: bool = False
    document_count: int = 0
    parent_id: Optional[str] = None
    path: str = ""
    depth: int = 0
    created_at: datetime
    updated_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class DocumentChunkResponse(BaseModel):
    """Response for a document chunk."""

    id: str
    document_id: str
    org_id: str
    content: str
    chunk_index: int
    start_page: Optional[int] = None
    end_page: Optional[int] = None
    start_char: Optional[int] = None
    end_char: Optional[int] = None
    chunk_type: str
    chunking_strategy: str
    token_count: int
    has_embedding: bool = False
    metadata_json: Dict[str, Any] = Field(
        default_factory=dict,
        description="Enrichment metadata (entities, keywords, patterns)",
    )

    model_config = ConfigDict(from_attributes=True)


class DocumentResponse(BaseModel):
    """Full response for a document."""

    id: str
    title: str
    filename: str
    file_type: str
    file_size: int
    mime_type: str
    status: DocumentStatusEnum
    processing_error: Optional[str] = None
    page_count: Optional[int] = None
    word_count: Optional[int] = None
    chunk_count: int = 0
    language: Optional[str] = None
    source_type: str = "file"
    source_url: Optional[str] = None
    auto_summary: Optional[str] = None
    detected_vertical: Optional[str] = None
    document_type: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    collection: Optional[CollectionSummary] = None
    collections: List[CollectionSummary] = Field(default_factory=list)
    tags: List[TagResponse] = Field(default_factory=list)
    created_at: datetime
    updated_at: Optional[datetime] = None
    created_by_id: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)


class DocumentListResponse(BaseModel):
    """Paginated response for document listing."""

    items: List[DocumentResponse]
    total: int
    page: int
    page_size: int
    total_pages: int
    has_next: bool
    has_prev: bool


class ChunkListResponse(BaseModel):
    """Paginated response for chunk listing."""

    items: List[DocumentChunkResponse]
    total: int
    page: int
    page_size: int
    total_pages: int
    has_next: bool
    has_prev: bool


class ProcessingStatusResponse(BaseModel):
    """Response for document processing status."""

    document_id: str
    status: DocumentStatusEnum
    progress_percent: int = 0
    current_step: str = ""
    error: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    processing_time_ms: Optional[int] = None


class DocumentStatsResponse(BaseModel):
    """Response for document statistics."""

    total_documents: int
    total_chunks: int
    total_size_bytes: int
    by_status: Dict[str, int]
    by_file_type: Dict[str, int]
    processing_queue_size: int
    avg_chunks_per_document: float = 0.0
    avg_processing_time_ms: Optional[float] = None


class UploadResponse(BaseModel):
    """Response after successful document upload."""

    id: str
    title: str
    filename: str
    file_type: str
    file_size: int
    status: DocumentStatusEnum
    created_at: datetime
    message: str = "Document uploaded successfully"


class IngestURLRequest(BaseModel):
    """Request to ingest a URL or YouTube link as a document."""

    url: str = Field(..., min_length=1, max_length=2000, description="URL to ingest")
    title: Optional[str] = Field(None, max_length=500, description="Display title")
    collection_id: Optional[str] = Field(None, description="Folder to place document in")
    tags: List[str] = Field(default_factory=list, description="Tags to apply")


class IngestURLResponse(BaseModel):
    """Response after URL ingestion initiated."""

    id: str
    title: str
    source_type: str
    source_url: str
    file_size: int
    status: DocumentStatusEnum
    created_at: datetime
    message: str = "URL ingestion started"


class BulkDeleteResponse(BaseModel):
    """Response for bulk delete operation."""

    deleted_count: int
    message: str


class BulkMoveResponse(BaseModel):
    """Response for bulk move operation."""

    moved_count: int
    message: str


class CollectionListResponse(BaseModel):
    """Paginated response for collection listing."""

    items: List[CollectionResponse]
    total: int
    page: int
    page_size: int


class TagListResponse(BaseModel):
    """Response for tag listing."""

    items: List[TagResponse]
    total: int


class MessageResponse(BaseModel):
    """Generic message response."""

    message: str
    success: bool = True


class NextTierInfo(BaseModel):
    """Info about the next available subscription tier."""

    name: str
    max_files_per_upload: int
    max_upload_size_bytes: int
    max_documents: int
    price_monthly_dollars: float


class UploadLimitsResponse(BaseModel):
    """Current upload limits based on subscription tier."""

    tier: str
    is_enterprise: bool = False
    max_files_per_upload: int
    max_upload_size_bytes: int
    max_documents: int
    current_document_count: int
    documents_remaining: int
    next_tier: Optional[NextTierInfo] = None
