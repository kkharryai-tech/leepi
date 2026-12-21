"""
Pydantic schemas for the Document Intelligence module.

Provides request/response validation and serialization for:
- Entity extraction operations
- Document classification
- Form field extraction
"""

from datetime import datetime
from typing import Optional, List, Dict, Any, Literal
from enum import Enum

from pydantic import BaseModel, Field, field_validator, ConfigDict

from app.features.intelligence.models import EntityType, DocumentCategory


class ExportFormat(str, Enum):
    """Export formats for intelligence data."""

    JSON = "json"
    CSV = "csv"


class ExportRequest(BaseModel):
    """Request for exporting intelligence data."""

    format: ExportFormat = Field(
        default=ExportFormat.JSON,
        description="Export format (json or csv)",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"format": "json"},
                {"format": "csv"},
            ]
        }
    )


# ============================================================================
# Entity Extraction Schemas
# ============================================================================


class EntityExtractionRequest(BaseModel):
    """Request for entity extraction operation."""

    document_id: str = Field(
        ...,
        description="ID of the document to extract entities from",
    )
    entity_types: Optional[List[EntityType]] = Field(
        default=None,
        description="Specific entity types to extract (None = all types)",
    )
    confidence_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum confidence threshold for entities",
    )
    extractor: Literal["llm", "regex", "spacy", "auto"] = Field(
        default="auto",
        description="Extractor to use: llm, regex, spacy, or auto",
    )
    include_context: bool = Field(
        default=True,
        description="Include surrounding text context for entities",
    )
    context_window: int = Field(
        default=50,
        ge=0,
        le=200,
        description="Characters of context around each entity",
    )
    force_refresh: bool = Field(
        default=False,
        description="Force re-extraction even if cached results exist",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "document_id": "123e4567-e89b-12d3-a456-426614174000",
                    "entity_types": ["person", "organization"],
                    "confidence_threshold": 0.7,
                    "extractor": "auto",
                }
            ]
        }
    )


class EntityResponse(BaseModel):
    """Response for a single extracted entity."""

    id: str = Field(..., description="Entity ID")
    entity_type: EntityType = Field(..., description="Type of entity")
    value: str = Field(..., description="Extracted entity value")
    normalized_value: Optional[str] = Field(
        default=None,
        description="Normalized/standardized value",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score",
    )
    start_position: Optional[int] = Field(
        default=None,
        description="Start character position in source text",
    )
    end_position: Optional[int] = Field(
        default=None,
        description="End character position in source text",
    )
    context: Optional[str] = Field(
        default=None,
        description="Surrounding text context",
    )

    model_config = ConfigDict(from_attributes=True)


class EntityExtractionResponse(BaseModel):
    """Response for entity extraction operation."""

    document_id: str = Field(..., description="Document ID")
    entities: List[EntityResponse] = Field(
        default_factory=list,
        description="Extracted entities",
    )
    total_count: int = Field(..., ge=0, description="Total entity count")
    extraction_time_ms: int = Field(
        ...,
        ge=0,
        description="Extraction time in milliseconds",
    )
    extractor_used: str = Field(..., description="Extractor that was used")

    model_config = ConfigDict(from_attributes=True)


class EntityFilters(BaseModel):
    """Filters for entity queries."""

    entity_types: Optional[List[EntityType]] = Field(
        default=None,
        description="Filter by entity types",
    )
    min_confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Minimum confidence threshold",
    )
    search_query: Optional[str] = Field(
        default=None,
        description="Search entities by value",
    )
    page: int = Field(default=1, ge=1, description="Page number")
    page_size: int = Field(default=20, ge=1, le=100, description="Items per page")


class EntityUpdate(BaseModel):
    """Request to update an entity (user correction)."""

    value: Optional[str] = Field(default=None, description="Corrected value")
    normalized_value: Optional[str] = Field(
        default=None,
        description="Corrected normalized value",
    )
    entity_type: Optional[EntityType] = Field(
        default=None,
        description="Corrected entity type",
    )


class EntityStatistics(BaseModel):
    """Statistics for extracted entities."""

    total_entities: int = Field(..., ge=0, description="Total entity count")
    by_type: Dict[str, int] = Field(
        default_factory=dict,
        description="Count by entity type",
    )
    documents_with_entities: int = Field(
        ...,
        ge=0,
        description="Documents with extracted entities",
    )


# ============================================================================
# Classification Schemas
# ============================================================================


class ClassificationRequest(BaseModel):
    """Request for document classification."""

    document_id: str = Field(
        ...,
        description="ID of the document to classify",
    )
    classifier: Literal["llm", "embedding", "auto"] = Field(
        default="auto",
        description="Classifier to use",
    )
    force_refresh: bool = Field(
        default=False,
        description="Force re-classification even if cached results exist",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "document_id": "123e4567-e89b-12d3-a456-426614174000",
                    "classifier": "auto",
                }
            ]
        }
    )


class CategoryScore(BaseModel):
    """Score for a document category."""

    category: str = Field(..., description="Document category")
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score for this category",
    )


class ClassificationResponse(BaseModel):
    """Response for document classification."""

    document_id: str = Field(..., description="Document ID")
    primary_category: str = Field(
        ...,
        description="Primary classification category",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence in primary category",
    )
    all_categories: List[CategoryScore] = Field(
        default_factory=list,
        description="All category scores sorted by confidence",
    )
    reasoning: Optional[str] = Field(
        default=None,
        description="Explanation for classification",
    )
    classifier_used: str = Field(..., description="Classifier that was used")

    model_config = ConfigDict(from_attributes=True)


class ClassificationHistoryItem(BaseModel):
    """Item in classification history."""

    id: str = Field(..., description="Classification ID")
    category: str = Field(..., description="Category")
    confidence: float = Field(..., description="Confidence")
    is_manual_override: bool = Field(..., description="Was manually overridden")
    classifier_type: str = Field(..., description="Classifier used")
    created_at: datetime = Field(..., description="When classified")

    model_config = ConfigDict(from_attributes=True)


class ManualClassificationRequest(BaseModel):
    """Request to manually override classification."""

    category: str = Field(
        ...,
        description="New category to assign",
    )
    reasoning: Optional[str] = Field(
        default=None,
        description="Reason for override",
    )


# ============================================================================
# Form Recognition Schemas
# ============================================================================


class FormExtractionRequest(BaseModel):
    """Request for form field extraction."""

    document_id: str = Field(
        ...,
        description="ID of the document to extract form fields from",
    )
    template_id: Optional[str] = Field(
        default=None,
        description="Template ID to use for extraction",
    )
    parser: Literal["llm", "template", "auto"] = Field(
        default="auto",
        description="Parser to use",
    )
    force_refresh: bool = Field(
        default=False,
        description="Force re-extraction even if cached results exist",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "document_id": "123e4567-e89b-12d3-a456-426614174000",
                    "parser": "auto",
                }
            ]
        }
    )


class BoundingBox(BaseModel):
    """Bounding box for form field location in PDFs."""

    x: float = Field(..., ge=0, description="X coordinate")
    y: float = Field(..., ge=0, description="Y coordinate")
    width: float = Field(..., ge=0, description="Width")
    height: float = Field(..., ge=0, description="Height")
    page: int = Field(..., ge=1, description="Page number")


class FormFieldResponse(BaseModel):
    """Response for a single form field."""

    id: str = Field(..., description="Field ID")
    field_name: str = Field(..., description="Field name/label")
    field_value: str = Field(..., description="Extracted value")
    field_type: str = Field(..., description="Field type")
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score",
    )
    bounding_box: Optional[BoundingBox] = Field(
        default=None,
        description="Location in document (for PDFs)",
    )
    is_verified: bool = Field(
        default=False,
        description="Whether field has been verified",
    )

    model_config = ConfigDict(from_attributes=True)


class FormExtractionResponse(BaseModel):
    """Response for form extraction operation."""

    document_id: str = Field(..., description="Document ID")
    fields: List[FormFieldResponse] = Field(
        default_factory=list,
        description="Extracted form fields",
    )
    template_matched: Optional[str] = Field(
        default=None,
        description="Name of matched template",
    )
    extraction_time_ms: int = Field(
        ...,
        ge=0,
        description="Extraction time in milliseconds",
    )

    model_config = ConfigDict(from_attributes=True)


class FormFieldUpdate(BaseModel):
    """Request to update a form field."""

    field_value: Optional[str] = Field(
        default=None,
        description="Corrected field value",
    )
    field_name: Optional[str] = Field(
        default=None,
        description="Corrected field name",
    )
    is_verified: Optional[bool] = Field(
        default=None,
        description="Mark as verified",
    )


class ExpectedField(BaseModel):
    """Expected field definition in a template."""

    name: str = Field(..., description="Field name")
    field_type: str = Field(..., description="Expected field type")
    required: bool = Field(default=False, description="Whether field is required")
    validation: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Validation rules",
    )


class FormTemplateRequest(BaseModel):
    """Request to create a form template."""

    name: str = Field(..., min_length=1, max_length=255, description="Template name")
    description: Optional[str] = Field(default=None, description="Template description")
    expected_fields: List[ExpectedField] = Field(
        default_factory=list,
        description="Expected fields configuration",
    )
    category: Optional[str] = Field(
        default=None,
        description="Associated document category",
    )
    sample_document_id: Optional[str] = Field(
        default=None,
        description="Sample document ID",
    )


class FormTemplateUpdate(BaseModel):
    """Request to update a form template."""

    name: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=255,
        description="Template name",
    )
    description: Optional[str] = Field(default=None, description="Template description")
    expected_fields: Optional[List[ExpectedField]] = Field(
        default=None,
        description="Expected fields configuration",
    )
    category: Optional[str] = Field(
        default=None,
        description="Associated document category",
    )


class FormTemplateResponse(BaseModel):
    """Response for a form template."""

    id: str = Field(..., description="Template ID")
    name: str = Field(..., description="Template name")
    description: Optional[str] = Field(default=None, description="Template description")
    expected_fields: List[ExpectedField] = Field(
        default_factory=list,
        description="Expected fields",
    )
    category: Optional[str] = Field(
        default=None,
        description="Associated category",
    )
    sample_document_id: Optional[str] = Field(
        default=None,
        description="Sample document ID",
    )
    created_at: datetime = Field(..., description="Creation timestamp")
    updated_at: Optional[datetime] = Field(default=None, description="Update timestamp")

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# Paginated Response
# ============================================================================


class PaginatedEntityResponse(BaseModel):
    """Paginated list of entities."""

    items: List[EntityResponse] = Field(
        default_factory=list,
        description="Entity items",
    )
    total: int = Field(..., ge=0, description="Total count")
    page: int = Field(..., ge=1, description="Current page")
    page_size: int = Field(..., ge=1, description="Page size")


class PaginatedFormFieldResponse(BaseModel):
    """Paginated list of form fields."""

    items: List[FormFieldResponse] = Field(
        default_factory=list,
        description="Form field items",
    )
    total: int = Field(..., ge=0, description="Total count")
    page: int = Field(..., ge=1, description="Current page")
    page_size: int = Field(..., ge=1, description="Page size")


class PaginatedTemplateResponse(BaseModel):
    """Paginated list of templates."""

    items: List[FormTemplateResponse] = Field(
        default_factory=list,
        description="Template items",
    )
    total: int = Field(..., ge=0, description="Total count")
    page: int = Field(..., ge=1, description="Current page")
    page_size: int = Field(..., ge=1, description="Page size")
