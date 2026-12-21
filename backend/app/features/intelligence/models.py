"""
SQLAlchemy models for the Document Intelligence module.

Models for storing:
- Extracted entities (NER)
- Document classifications
- Form fields and templates
"""

from datetime import datetime
from enum import Enum
from typing import Optional, List, Dict, Any

from sqlalchemy import (
    String,
    Text,
    Integer,
    Float,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    JSON,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from app.platform.database.base_model import (
    BaseModel,
    TenantBaseModel,
    TenantAwareMixin,
    SoftDeleteMixin,
    TimestampMixin,
)
from app.platform.database.connection import Base


class EntityType(str, Enum):
    """Types of entities that can be extracted from documents."""

    PERSON = "person"
    ORGANIZATION = "organization"
    DATE = "date"
    MONEY = "money"
    LOCATION = "location"
    EMAIL = "email"
    PHONE = "phone"
    URL = "url"
    CITY = "city"
    COUNTRY = "country"
    PRODUCT = "product"
    EVENT = "event"
    SKILL = "skill"
    LANGUAGE = "language"
    QUANTITY = "quantity"
    ANIMAL = "animal"
    PLANT = "plant"
    CUSTOM = "custom"


class DocumentCategory(str, Enum):
    """Categories for document classification."""

    INVOICE = "invoice"
    CONTRACT = "contract"
    REPORT = "report"
    RESUME = "resume"
    LETTER = "letter"
    EMAIL = "email"
    LEGAL = "legal"
    FINANCIAL = "financial"
    TECHNICAL = "technical"
    MEDICAL = "medical"
    RECEIPT = "receipt"
    FORM = "form"
    PRESENTATION = "presentation"
    SPREADSHEET = "spreadsheet"
    OTHER = "other"


class ExtractedEntity(BaseModel, TenantAwareMixin):
    """
    Stores an extracted entity from a document.

    Entities are identified pieces of information like:
    - People's names
    - Organizations
    - Dates
    - Monetary amounts
    - Locations
    - Contact information (email, phone, URL)
    """

    __tablename__ = "extracted_entities"

    # Reference to source document
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Entity details
    entity_type: Mapped[str] = mapped_column(String(50), nullable=False)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_value: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # Standardized format (e.g., ISO date)

    # Confidence and position
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    start_position: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)  # Character position in text
    end_position: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Context and extra data
    context: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # Surrounding text snippet
    extra_data: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True, default=dict)  # Additional extraction metadata

    # Extraction source
    extractor_type: Mapped[str] = mapped_column(String(50), nullable=False)  # "llm", "spacy", "regex"

    __table_args__ = (
        Index("idx_entities_org_doc", "org_id", "document_id"),
        Index("idx_entities_org_type", "org_id", "entity_type"),
        Index("idx_entities_doc_type", "document_id", "entity_type"),
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "id": self.id,
            "document_id": self.document_id,
            "entity_type": self.entity_type,
            "value": self.value,
            "normalized_value": self.normalized_value,
            "confidence": self.confidence,
            "start_position": self.start_position,
            "end_position": self.end_position,
            "context": self.context,
            "extractor_type": self.extractor_type,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class DocumentClassification(BaseModel, TenantAwareMixin):
    """
    Stores a document classification result.

    Documents can have multiple classifications (one primary),
    and classifications can be overridden manually.
    """

    __tablename__ = "document_classifications"

    # Reference to document
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Classification details
    category: Mapped[str] = mapped_column(String(50), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    # Flags
    is_primary: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    is_manual_override: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    def __init__(self, **kwargs):
        # Set Python-level defaults for boolean fields
        kwargs.setdefault('is_primary', True)
        kwargs.setdefault('is_manual_override', False)
        super().__init__(**kwargs)

    # Source and reasoning
    classifier_type: Mapped[str] = mapped_column(String(50), nullable=False)  # "llm", "embedding", "manual"
    reasoning: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    __table_args__ = (
        Index("idx_classifications_org_doc", "org_id", "document_id"),
        Index("idx_classifications_org_category", "org_id", "category"),
        Index("idx_classifications_doc_primary", "document_id", "is_primary"),
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "id": self.id,
            "document_id": self.document_id,
            "category": self.category,
            "confidence": self.confidence,
            "is_primary": self.is_primary,
            "is_manual_override": self.is_manual_override,
            "classifier_type": self.classifier_type,
            "reasoning": self.reasoning,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class FormField(BaseModel, TenantAwareMixin):
    """
    Stores an extracted form field from a document.

    Form fields are key-value pairs extracted from forms,
    with optional bounding box information for PDFs.
    """

    __tablename__ = "form_fields"

    # Reference to document
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Field details
    field_name: Mapped[str] = mapped_column(String(255), nullable=False)
    field_value: Mapped[str] = mapped_column(Text, nullable=False)
    field_type: Mapped[str] = mapped_column(String(50), nullable=False)  # text, date, number, checkbox, signature, table

    # Confidence
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    # Position (for PDFs)
    bounding_box: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)  # {x, y, width, height, page}

    # Verification
    is_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    def __init__(self, **kwargs):
        # Set Python-level defaults for boolean fields
        kwargs.setdefault('is_verified', False)
        super().__init__(**kwargs)

    # Template reference (optional)
    template_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("form_templates.id", ondelete="SET NULL"),
        nullable=True,
    )

    __table_args__ = (
        Index("idx_form_fields_org_doc", "org_id", "document_id"),
        Index("idx_form_fields_doc_template", "document_id", "template_id"),
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "id": self.id,
            "document_id": self.document_id,
            "field_name": self.field_name,
            "field_value": self.field_value,
            "field_type": self.field_type,
            "confidence": self.confidence,
            "bounding_box": self.bounding_box,
            "is_verified": self.is_verified,
            "template_id": self.template_id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class FormTemplate(TenantBaseModel):
    """
    Defines a template for form field extraction.

    Templates specify expected fields, their types, and validation rules.
    They can be used to speed up extraction for known form types.
    """

    __tablename__ = "form_templates"

    # Template details
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Expected fields configuration
    expected_fields: Mapped[Optional[List[Any]]] = mapped_column(JSON, nullable=True, default=list)  # [{name, type, required, validation}]

    # Associated category (optional)
    category: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)

    # Sample document reference (optional)
    sample_document_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="SET NULL"),
        nullable=True,
    )

    # Form fields using this template
    form_fields = relationship(
        "FormField",
        backref="template",
        foreign_keys="FormField.template_id",
        lazy="selectin",
    )

    __table_args__ = (
        Index("idx_form_templates_org_name", "org_id", "name"),
        Index("idx_form_templates_org_category", "org_id", "category"),
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "expected_fields": self.expected_fields,
            "category": self.category,
            "sample_document_id": self.sample_document_id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


# =============================================================================
# Clause Library Models
# =============================================================================


class ClauseCategory(str, Enum):
    """Categories for clause templates."""

    INDEMNIFICATION = "indemnification"
    LIABILITY = "liability"
    TERMINATION = "termination"
    PAYMENT = "payment"
    CONFIDENTIALITY = "confidentiality"
    IP_ASSIGNMENT = "ip_assignment"
    NON_COMPETE = "non_compete"
    FORCE_MAJEURE = "force_majeure"
    GOVERNING_LAW = "governing_law"
    DATA_PROTECTION = "data_protection"
    WARRANTY = "warranty"
    SLA = "sla"
    OTHER = "other"


class ClauseIndustry(str, Enum):
    """Industries for clause templates."""

    SAAS = "saas"
    REAL_ESTATE = "real_estate"
    EMPLOYMENT = "employment"
    CONSULTING = "consulting"
    UNIVERSAL = "universal"


class ClauseTemplate(TenantBaseModel):
    """
    Pre-approved clause in the clause library.

    Used for comparing extracted contract clauses against
    organizational standards to detect deviations.
    
    System templates (is_system_template=True) have org_id=NULL
    and are visible to all organizations.
    """

    __tablename__ = "clause_templates"

    # Override org_id to be NULLABLE for global system templates
    org_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        index=True,
        nullable=True,  # Allow NULL for global templates
    )

    # Clause details
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str] = mapped_column(String(50), nullable=False)
    standard_text: Mapped[str] = mapped_column(Text, nullable=False)

    # Metadata
    industry: Mapped[str] = mapped_column(String(50), default="universal", nullable=False)
    risk_level_if_deviated: Mapped[str] = mapped_column(String(20), default="medium")
    guidance: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_required: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_system_template: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # Qdrant embedding reference (stored in same 'documents' collection)
    embedding_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)

    __table_args__ = (
        Index("idx_clause_templates_category", "category"),
        Index("idx_clause_templates_industry", "industry"),
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "standard_text": self.standard_text,
            "industry": self.industry,
            "risk_level_if_deviated": self.risk_level_if_deviated,
            "guidance": self.guidance,
            "is_required": self.is_required,
            "is_system_template": self.is_system_template,
            "embedding_id": self.embedding_id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class ContractAnalysisResult(BaseModel, TenantAwareMixin):
    """
    Stored result of contract analysis with deviation detection.

    Persists analysis results for history and reporting.
    """

    __tablename__ = "contract_analysis_results"

    # Reference to source document
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Contract details
    contract_type: Mapped[str] = mapped_column(String(100), nullable=False)
    parties: Mapped[List[str]] = mapped_column(JSON, default=list)
    effective_date: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    expiration_date: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)

    # Analysis results (stored as JSON)
    obligations: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    key_terms: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    risks: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)

    # Deviation analysis
    deviations: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    compliance_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Summary and timing
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    analysis_time_ms: Mapped[int] = mapped_column(Integer, default=0)

    __table_args__ = (
        Index("idx_contract_results_org_doc", "org_id", "document_id"),
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "id": self.id,
            "document_id": self.document_id,
            "contract_type": self.contract_type,
            "parties": self.parties,
            "effective_date": self.effective_date,
            "expiration_date": self.expiration_date,
            "obligations": self.obligations,
            "key_terms": self.key_terms,
            "risks": self.risks,
            "deviations": self.deviations,
            "compliance_score": self.compliance_score,
            "summary": self.summary,
            "analysis_time_ms": self.analysis_time_ms,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

