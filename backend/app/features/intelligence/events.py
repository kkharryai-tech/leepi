"""
Domain events for the Document Intelligence module.

Events are emitted during intelligence operations for:
- Cross-module communication
- Analytics tracking
- Audit logging
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any

from app.platform.events import DomainEvent


# ============================================================================
# Entity Extraction Events
# ============================================================================


@dataclass
class EntitiesExtracted(DomainEvent):
    """
    Emitted when entities are extracted from a document.

    Used for:
    - Analytics tracking
    - Audit logging
    - Quota tracking
    """

    document_id: str = ""
    entity_count: int = 0
    entity_types: List[str] = field(default_factory=list)
    extractor_used: str = ""
    extraction_time_ms: int = 0

    @property
    def event_type(self) -> str:
        return "intelligence.entities_extracted"


@dataclass
class EntityUpdated(DomainEvent):
    """
    Emitted when an entity is updated (user correction).

    Used for:
    - Audit logging
    - Training data collection
    """

    entity_id: str = ""
    document_id: str = ""
    old_value: str = ""
    new_value: str = ""
    entity_type: str = ""

    @property
    def event_type(self) -> str:
        return "intelligence.entity_updated"


@dataclass
class EntityDeleted(DomainEvent):
    """
    Emitted when an entity is deleted.

    Used for:
    - Audit logging
    """

    entity_id: str = ""
    document_id: str = ""
    entity_type: str = ""
    value: str = ""

    @property
    def event_type(self) -> str:
        return "intelligence.entity_deleted"


@dataclass
class ExtractionFailed(DomainEvent):
    """
    Emitted when entity extraction fails.

    Used for:
    - Error tracking
    - Alerting
    """

    document_id: str = ""
    error: str = ""
    extractor: str = ""

    @property
    def event_type(self) -> str:
        return "intelligence.extraction_failed"


# ============================================================================
# Classification Events
# ============================================================================


@dataclass
class DocumentClassified(DomainEvent):
    """
    Emitted when a document is classified.

    Used for:
    - Analytics tracking
    - Search indexing
    """

    document_id: str = ""
    category: str = ""
    confidence: float = 0.0
    classifier_used: str = ""

    @property
    def event_type(self) -> str:
        return "intelligence.document_classified"


@dataclass
class ClassificationOverridden(DomainEvent):
    """
    Emitted when a classification is manually overridden.

    Used for:
    - Audit logging
    - Training data collection
    """

    document_id: str = ""
    old_category: str = ""
    new_category: str = ""
    reasoning: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "intelligence.classification_overridden"


@dataclass
class ClassificationFailed(DomainEvent):
    """
    Emitted when document classification fails.

    Used for:
    - Error tracking
    - Alerting
    """

    document_id: str = ""
    error: str = ""
    classifier: str = ""

    @property
    def event_type(self) -> str:
        return "intelligence.classification_failed"


# ============================================================================
# Form Recognition Events
# ============================================================================


@dataclass
class FormFieldsExtracted(DomainEvent):
    """
    Emitted when form fields are extracted from a document.

    Used for:
    - Analytics tracking
    - Audit logging
    """

    document_id: str = ""
    field_count: int = 0
    template_used: Optional[str] = None
    extraction_time_ms: int = 0

    @property
    def event_type(self) -> str:
        return "intelligence.form_fields_extracted"


@dataclass
class FormFieldUpdated(DomainEvent):
    """
    Emitted when a form field is updated.

    Used for:
    - Audit logging
    - Training data collection
    """

    field_id: str = ""
    document_id: str = ""
    field_name: str = ""
    old_value: str = ""
    new_value: str = ""

    @property
    def event_type(self) -> str:
        return "intelligence.form_field_updated"


@dataclass
class FormFieldVerified(DomainEvent):
    """
    Emitted when a form field is marked as verified.

    Used for:
    - Training data collection
    - Quality tracking
    """

    field_id: str = ""
    document_id: str = ""
    field_name: str = ""
    field_value: str = ""

    @property
    def event_type(self) -> str:
        return "intelligence.form_field_verified"


@dataclass
class FormExtractionFailed(DomainEvent):
    """
    Emitted when form extraction fails.

    Used for:
    - Error tracking
    - Alerting
    """

    document_id: str = ""
    error: str = ""
    parser: str = ""

    @property
    def event_type(self) -> str:
        return "intelligence.form_extraction_failed"


# ============================================================================
# Template Events
# ============================================================================


@dataclass
class FormTemplateCreated(DomainEvent):
    """
    Emitted when a form template is created.

    Used for:
    - Audit logging
    """

    template_id: str = ""
    name: str = ""
    category: Optional[str] = None
    field_count: int = 0

    @property
    def event_type(self) -> str:
        return "intelligence.form_template_created"


@dataclass
class FormTemplateUpdated(DomainEvent):
    """
    Emitted when a form template is updated.

    Used for:
    - Audit logging
    """

    template_id: str = ""
    name: str = ""
    changes: Dict[str, Any] = field(default_factory=dict)

    @property
    def event_type(self) -> str:
        return "intelligence.form_template_updated"


@dataclass
class FormTemplateDeleted(DomainEvent):
    """
    Emitted when a form template is deleted.

    Used for:
    - Audit logging
    """

    template_id: str = ""
    name: str = ""

    @property
    def event_type(self) -> str:
        return "intelligence.form_template_deleted"
