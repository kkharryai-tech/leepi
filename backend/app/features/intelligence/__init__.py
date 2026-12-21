"""
Document Intelligence module for Leepi.ai.

Provides advanced document intelligence capabilities:
- Entity Extraction (NER): Extract people, organizations, dates, amounts, locations
- Document Classification: Auto-categorize documents by type
- Form Recognition: Extract key-value pairs from forms
"""

from app.features.intelligence.models import (
    EntityType,
    ExtractedEntity,
    DocumentCategory,
    DocumentClassification,
    FormField,
    FormTemplate,
)
from app.features.intelligence.schemas import (
    ExportFormat,
    ExportRequest,
    EntityExtractionRequest,
    EntityExtractionResponse,
    EntityResponse,
    EntityFilters,
    EntityUpdate,
    EntityStatistics,
    PaginatedEntityResponse,
    ClassificationRequest,
    ClassificationResponse,
    CategoryScore,
    ManualClassificationRequest,
    FormExtractionRequest,
    FormExtractionResponse,
    FormFieldResponse,
    FormFieldUpdate,
    FormTemplateRequest,
    FormTemplateResponse,
    FormTemplateUpdate,
)
from app.features.intelligence.service import (
    IIntelligenceService,
    IntelligenceService,
)
from app.features.intelligence.events import (
    EntitiesExtracted,
    EntityUpdated,
    EntityDeleted,
    ExtractionFailed,
    DocumentClassified,
    ClassificationOverridden,
    FormFieldsExtracted,
    FormFieldUpdated,
    FormFieldVerified,
    FormTemplateCreated,
    FormTemplateUpdated,
)

__all__ = [
    # Models
    "EntityType",
    "ExtractedEntity",
    "DocumentCategory",
    "DocumentClassification",
    "FormField",
    "FormTemplate",
    # Schemas
    "ExportFormat",
    "ExportRequest",
    "EntityExtractionRequest",
    "EntityExtractionResponse",
    "EntityResponse",
    "EntityFilters",
    "EntityUpdate",
    "EntityStatistics",
    "PaginatedEntityResponse",
    "ClassificationRequest",
    "ClassificationResponse",
    "CategoryScore",
    "ManualClassificationRequest",
    "FormExtractionRequest",
    "FormExtractionResponse",
    "FormFieldResponse",
    "FormFieldUpdate",
    "FormTemplateRequest",
    "FormTemplateResponse",
    "FormTemplateUpdate",
    # Service
    "IIntelligenceService",
    "IntelligenceService",
    # Events
    "EntitiesExtracted",
    "EntityUpdated",
    "EntityDeleted",
    "ExtractionFailed",
    "DocumentClassified",
    "ClassificationOverridden",
    "FormFieldsExtracted",
    "FormFieldUpdated",
    "FormFieldVerified",
    "FormTemplateCreated",
    "FormTemplateUpdated",
]
