"""
Pydantic schemas for the Diff module.

Provides request/response validation and serialization for:
- Text diff operations
- Semantic diff operations
- Structured diff operations
- Document and version comparisons
"""

from datetime import datetime
from typing import Optional, List, Dict, Any
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class DiffType(str, Enum):
    """Types of diff operations."""

    TEXT = "text"  # Line/character diff
    SEMANTIC = "semantic"  # Embedding-based semantic diff
    STRUCTURED = "structured"  # JSON/XML structured diff


class DiffFormat(str, Enum):
    """Output formats for diff results."""

    UNIFIED = "unified"  # Unified diff format
    SIDE_BY_SIDE = "side_by_side"  # Side-by-side comparison
    HTML = "html"  # HTML with syntax highlighting
    JSON = "json"  # JSON structured output


class SourceType(str, Enum):
    """Types of diff sources."""

    RAW = "raw"  # Raw text input
    DOCUMENT = "document"  # Document IDs
    VERSION = "version"  # Document versions


# ============================================================================
# Diff Options
# ============================================================================


class DiffOptions(BaseModel):
    """Options for diff operations."""

    ignore_whitespace: bool = Field(
        default=False,
        description="Ignore whitespace changes",
    )
    ignore_case: bool = Field(
        default=False,
        description="Ignore case differences",
    )
    context_lines: int = Field(
        default=3,
        ge=0,
        le=50,
        description="Number of context lines around changes",
    )
    output_format: DiffFormat = Field(
        default=DiffFormat.UNIFIED,
        description="Output format for diff",
    )
    character_level: bool = Field(
        default=False,
        description="Show character-level changes within lines",
    )
    normalize_line_endings: bool = Field(
        default=True,
        description="Normalize different line endings",
    )


# ============================================================================
# Diff Change Types
# ============================================================================


class DiffChange(BaseModel):
    """Represents a single change in a diff."""

    change_type: str = Field(
        ...,
        description="Type of change: addition, deletion, modification",
    )
    line_number: int = Field(
        ...,
        ge=1,
        description="Line number of the change",
    )
    content: Optional[str] = Field(
        None,
        description="Content of the change (for additions/deletions)",
    )
    original_content: Optional[str] = Field(
        None,
        description="Original content (for modifications)",
    )
    modified_content: Optional[str] = Field(
        None,
        description="Modified content (for modifications)",
    )
    # Character-level changes
    character_changes: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Character-level changes within the line",
    )


class SemanticChange(BaseModel):
    """Represents a semantic change between texts."""

    section_index: int = Field(
        ...,
        ge=0,
        description="Index of the changed section",
    )
    original_text: str = Field(
        ...,
        description="Original text content",
    )
    modified_text: str = Field(
        ...,
        description="Modified text content",
    )
    similarity_score: float = Field(
        ...,
        ge=0,
        le=1,
        description="Similarity score between sections",
    )
    change_description: Optional[str] = Field(
        None,
        description="Human-readable description of the change",
    )


class StructuredChange(BaseModel):
    """Represents a change in structured content (JSON/XML)."""

    path: str = Field(
        ...,
        description="JSON path or XPath to the changed element",
    )
    change_type: str = Field(
        ...,
        description="Type: added, removed, modified",
    )
    old_value: Optional[Any] = Field(
        None,
        description="Previous value",
    )
    new_value: Optional[Any] = Field(
        None,
        description="New value",
    )


# ============================================================================
# Statistics
# ============================================================================


class DiffStatistics(BaseModel):
    """Statistics for a diff operation."""

    additions: int = Field(default=0, ge=0, description="Number of additions")
    deletions: int = Field(default=0, ge=0, description="Number of deletions")
    modifications: int = Field(default=0, ge=0, description="Number of modifications")
    total_changes: int = Field(default=0, ge=0, description="Total number of changes")
    lines_unchanged: int = Field(default=0, ge=0, description="Number of unchanged lines")
    similarity_percentage: float = Field(
        default=0.0,
        ge=0,
        le=100,
        description="Percentage similarity",
    )


# ============================================================================
# Text Diff Request/Response
# ============================================================================


class TextDiffRequest(BaseModel):
    """Request for text diff operation."""

    original: str = Field(
        ...,
        description="Original text content",
    )
    modified: str = Field(
        ...,
        description="Modified text content",
    )
    options: Optional[DiffOptions] = Field(
        default=None,
        description="Diff options",
    )

    model_config = {"json_schema_extra": {
        "examples": [
            {
                "original": "Hello World\nLine 2",
                "modified": "Hello Universe\nLine 2\nLine 3",
            }
        ]
    }}


class TextDiffResponse(BaseModel):
    """Response for text diff operation."""

    diff_id: str = Field(..., description="Unique diff ID")
    diff_type: DiffType = Field(..., description="Type of diff")
    diff_output: str = Field(..., description="Formatted diff output")
    changes: Optional[List[DiffChange]] = Field(
        default=None,
        description="List of individual changes",
    )
    statistics: DiffStatistics = Field(..., description="Diff statistics")
    created_at: Optional[datetime] = Field(default=None, description="Creation timestamp")

    model_config = {"from_attributes": True}


# ============================================================================
# Semantic Diff Request/Response
# ============================================================================


class SemanticDiffRequest(BaseModel):
    """Request for semantic diff operation."""

    original: str = Field(
        ...,
        min_length=1,
        description="Original text content",
    )
    modified: str = Field(
        ...,
        min_length=1,
        description="Modified text content",
    )
    similarity_threshold: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Threshold for semantic similarity (0-1)",
    )
    chunk_by_paragraph: bool = Field(
        default=True,
        description="Split text by paragraphs for comparison",
    )


class SemanticDiffResponse(BaseModel):
    """Response for semantic diff operation."""

    diff_id: str = Field(..., description="Unique diff ID")
    diff_type: DiffType = Field(..., description="Type of diff")
    similarity_score: float = Field(
        ...,
        ge=0,
        le=1,
        description="Overall similarity score",
    )
    semantic_changes: List[SemanticChange] = Field(
        default_factory=list,
        description="List of semantic changes",
    )
    statistics: Optional[DiffStatistics] = Field(
        default=None,
        description="Diff statistics",
    )
    created_at: Optional[datetime] = Field(default=None, description="Creation timestamp")

    model_config = {"from_attributes": True}


# ============================================================================
# Structured Diff Request/Response
# ============================================================================


class StructuredDiffRequest(BaseModel):
    """Request for structured diff operation."""

    original: str = Field(
        ...,
        description="Original JSON/XML content",
    )
    modified: str = Field(
        ...,
        description="Modified JSON/XML content",
    )
    content_type: str = Field(
        "json",
        pattern="^(json|xml)$",
        description="Content type: json or xml",
    )


class StructuredDiffResponse(BaseModel):
    """Response for structured diff operation."""

    diff_id: str = Field(..., description="Unique diff ID")
    diff_type: DiffType = Field(..., description="Type of diff")
    changes: List[StructuredChange] = Field(
        default_factory=list,
        description="List of structural changes",
    )
    statistics: DiffStatistics = Field(..., description="Diff statistics")
    created_at: Optional[datetime] = Field(None, description="Creation timestamp")

    model_config = {"from_attributes": True}


# ============================================================================
# Document Diff Request/Response
# ============================================================================


class DocumentDiffRequest(BaseModel):
    """Request to diff two documents."""

    original_document_id: str = Field(
        ...,
        description="ID of the original document",
    )
    modified_document_id: str = Field(
        ...,
        description="ID of the modified document",
    )
    diff_type: DiffType = Field(
        default=DiffType.TEXT,
        description="Type of diff to perform",
    )
    options: Optional[DiffOptions] = Field(
        default=None,
        description="Diff options (for text diff)",
    )


class DocumentDiffResponse(BaseModel):
    """Response for document diff operation."""

    diff_id: str = Field(..., description="Unique diff ID")
    original_document_id: str = Field(..., description="Original document ID")
    modified_document_id: str = Field(..., description="Modified document ID")
    diff_type: DiffType = Field(..., description="Type of diff")
    diff_output: Optional[str] = Field(default=None, description="Formatted diff output")
    similarity_score: Optional[float] = Field(
        default=None,
        ge=0,
        le=1,
        description="Similarity score",
    )
    statistics: DiffStatistics = Field(..., description="Diff statistics")
    created_at: Optional[datetime] = Field(default=None, description="Creation timestamp")

    model_config = {"from_attributes": True}


# ============================================================================
# Version Diff Request/Response
# ============================================================================


class VersionDiffRequest(BaseModel):
    """Request to diff two versions of a document."""

    document_id: str = Field(
        ...,
        description="ID of the document",
    )
    version_1: int = Field(
        ...,
        ge=1,
        description="First version number",
    )
    version_2: int = Field(
        ...,
        ge=1,
        description="Second version number",
    )
    diff_type: DiffType = Field(
        default=DiffType.TEXT,
        description="Type of diff to perform",
    )
    options: Optional[DiffOptions] = Field(
        default=None,
        description="Diff options (for text diff)",
    )


class VersionDiffResponse(BaseModel):
    """Response for version diff operation."""

    diff_id: str = Field(..., description="Unique diff ID")
    document_id: str = Field(..., description="Document ID")
    version_1: int = Field(..., description="First version")
    version_2: int = Field(..., description="Second version")
    diff_type: DiffType = Field(..., description="Type of diff")
    diff_output: Optional[str] = Field(default=None, description="Formatted diff output")
    statistics: DiffStatistics = Field(..., description="Diff statistics")
    created_at: Optional[datetime] = Field(default=None, description="Creation timestamp")

    model_config = {"from_attributes": True}


# ============================================================================
# History Schemas
# ============================================================================


class DiffHistoryItem(BaseModel):
    """Item in diff history listing."""

    id: str = Field(..., description="Diff ID")
    diff_type: DiffType = Field(..., description="Type of diff")
    source_type: str = Field(..., description="Source type: raw, document, version")
    original_document_id: Optional[str] = Field(
        default=None,
        description="Original document ID",
    )
    modified_document_id: Optional[str] = Field(
        default=None,
        description="Modified document ID",
    )
    additions: int = Field(default=0, description="Number of additions")
    deletions: int = Field(default=0, description="Number of deletions")
    similarity_score: Optional[float] = Field(
        default=None,
        description="Similarity score",
    )
    created_at: datetime = Field(..., description="Creation timestamp")

    model_config = {"from_attributes": True}


class DiffHistoryResponse(BaseModel):
    """Paginated diff history response."""

    items: List[DiffHistoryItem] = Field(..., description="History items")
    total: int = Field(..., ge=0, description="Total count")
    page: int = Field(..., ge=1, description="Current page")
    page_size: int = Field(..., ge=1, description="Page size")
