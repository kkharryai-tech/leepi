"""
Tests for Document Intelligence domain events.

Tests written BEFORE implementation following TDD.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from app.features.intelligence.events import (
    # Entity events
    EntitiesExtracted,
    EntityUpdated,
    EntityDeleted,
    ExtractionFailed,
    # Classification events
    DocumentClassified,
    ClassificationOverridden,
    ClassificationFailed,
    # Form events
    FormFieldsExtracted,
    FormFieldUpdated,
    FormFieldVerified,
    FormExtractionFailed,
    # Template events
    FormTemplateCreated,
    FormTemplateUpdated,
    FormTemplateDeleted,
)


class TestEntitiesExtracted:
    """Tests for EntitiesExtracted event."""

    def test_event_creation(self, org_id: str, user_id: str, document_id: str):
        """Test creating EntitiesExtracted event."""
        event = EntitiesExtracted(
            org_id=org_id,
            user_id=user_id,
            document_id=document_id,
            entity_count=10,
            entity_types=["person", "organization", "date"],
            extractor_used="llm",
            extraction_time_ms=250,
        )

        assert event.document_id == document_id
        assert event.entity_count == 10
        assert len(event.entity_types) == 3
        assert event.extractor_used == "llm"
        assert event.extraction_time_ms == 250

    def test_event_type(self, org_id: str, user_id: str):
        """Test event_type property."""
        event = EntitiesExtracted(org_id=org_id, user_id=user_id)
        assert event.event_type == "intelligence.entities_extracted"

    def test_event_has_timestamp(self, org_id: str, user_id: str):
        """Test event has timestamp."""
        event = EntitiesExtracted(org_id=org_id, user_id=user_id)
        assert event.timestamp is not None
        assert isinstance(event.timestamp, datetime)

    def test_event_has_id(self, org_id: str, user_id: str):
        """Test event has unique ID."""
        event = EntitiesExtracted(org_id=org_id, user_id=user_id)
        assert event.event_id is not None


class TestEntityUpdated:
    """Tests for EntityUpdated event."""

    def test_event_creation(self, org_id: str, user_id: str, document_id: str):
        """Test creating EntityUpdated event."""
        entity_id = str(uuid4())
        event = EntityUpdated(
            org_id=org_id,
            user_id=user_id,
            entity_id=entity_id,
            document_id=document_id,
            old_value="John Smith",
            new_value="John A. Smith",
            entity_type="person",
        )

        assert event.entity_id == entity_id
        assert event.document_id == document_id
        assert event.old_value == "John Smith"
        assert event.new_value == "John A. Smith"
        assert event.entity_type == "person"

    def test_event_type(self, org_id: str, user_id: str):
        """Test event_type property."""
        event = EntityUpdated(org_id=org_id, user_id=user_id)
        assert event.event_type == "intelligence.entity_updated"


class TestEntityDeleted:
    """Tests for EntityDeleted event."""

    def test_event_creation(self, org_id: str, user_id: str, document_id: str):
        """Test creating EntityDeleted event."""
        entity_id = str(uuid4())
        event = EntityDeleted(
            org_id=org_id,
            user_id=user_id,
            entity_id=entity_id,
            document_id=document_id,
            entity_type="person",
            value="John Smith",
        )

        assert event.entity_id == entity_id
        assert event.entity_type == "person"
        assert event.value == "John Smith"

    def test_event_type(self, org_id: str, user_id: str):
        """Test event_type property."""
        event = EntityDeleted(org_id=org_id, user_id=user_id)
        assert event.event_type == "intelligence.entity_deleted"


class TestExtractionFailed:
    """Tests for ExtractionFailed event."""

    def test_event_creation(self, org_id: str, user_id: str, document_id: str):
        """Test creating ExtractionFailed event."""
        event = ExtractionFailed(
            org_id=org_id,
            user_id=user_id,
            document_id=document_id,
            error="LLM provider error",
            extractor="llm",
        )

        assert event.document_id == document_id
        assert event.error == "LLM provider error"
        assert event.extractor == "llm"

    def test_event_type(self, org_id: str, user_id: str):
        """Test event_type property."""
        event = ExtractionFailed(org_id=org_id, user_id=user_id)
        assert event.event_type == "intelligence.extraction_failed"


class TestDocumentClassified:
    """Tests for DocumentClassified event."""

    def test_event_creation(self, org_id: str, user_id: str, document_id: str):
        """Test creating DocumentClassified event."""
        event = DocumentClassified(
            org_id=org_id,
            user_id=user_id,
            document_id=document_id,
            category="invoice",
            confidence=0.95,
            classifier_used="llm",
        )

        assert event.document_id == document_id
        assert event.category == "invoice"
        assert event.confidence == 0.95
        assert event.classifier_used == "llm"

    def test_event_type(self, org_id: str, user_id: str):
        """Test event_type property."""
        event = DocumentClassified(org_id=org_id, user_id=user_id)
        assert event.event_type == "intelligence.document_classified"


class TestClassificationOverridden:
    """Tests for ClassificationOverridden event."""

    def test_event_creation(self, org_id: str, user_id: str, document_id: str):
        """Test creating ClassificationOverridden event."""
        event = ClassificationOverridden(
            org_id=org_id,
            user_id=user_id,
            document_id=document_id,
            old_category="invoice",
            new_category="receipt",
            reasoning="This is actually a receipt",
        )

        assert event.document_id == document_id
        assert event.old_category == "invoice"
        assert event.new_category == "receipt"
        assert event.reasoning == "This is actually a receipt"

    def test_event_type(self, org_id: str, user_id: str):
        """Test event_type property."""
        event = ClassificationOverridden(org_id=org_id, user_id=user_id)
        assert event.event_type == "intelligence.classification_overridden"


class TestClassificationFailed:
    """Tests for ClassificationFailed event."""

    def test_event_creation(self, org_id: str, user_id: str, document_id: str):
        """Test creating ClassificationFailed event."""
        event = ClassificationFailed(
            org_id=org_id,
            user_id=user_id,
            document_id=document_id,
            error="Embedding service unavailable",
            classifier="embedding",
        )

        assert event.document_id == document_id
        assert event.error == "Embedding service unavailable"
        assert event.classifier == "embedding"

    def test_event_type(self, org_id: str, user_id: str):
        """Test event_type property."""
        event = ClassificationFailed(org_id=org_id, user_id=user_id)
        assert event.event_type == "intelligence.classification_failed"


class TestFormFieldsExtracted:
    """Tests for FormFieldsExtracted event."""

    def test_event_creation(self, org_id: str, user_id: str, document_id: str):
        """Test creating FormFieldsExtracted event."""
        event = FormFieldsExtracted(
            org_id=org_id,
            user_id=user_id,
            document_id=document_id,
            field_count=15,
            template_used="Invoice Template",
            extraction_time_ms=350,
        )

        assert event.document_id == document_id
        assert event.field_count == 15
        assert event.template_used == "Invoice Template"
        assert event.extraction_time_ms == 350

    def test_event_without_template(self, org_id: str, user_id: str, document_id: str):
        """Test event creation without template."""
        event = FormFieldsExtracted(
            org_id=org_id,
            user_id=user_id,
            document_id=document_id,
            field_count=10,
            extraction_time_ms=200,
        )

        assert event.template_used is None

    def test_event_type(self, org_id: str, user_id: str):
        """Test event_type property."""
        event = FormFieldsExtracted(org_id=org_id, user_id=user_id)
        assert event.event_type == "intelligence.form_fields_extracted"


class TestFormFieldUpdated:
    """Tests for FormFieldUpdated event."""

    def test_event_creation(self, org_id: str, user_id: str, document_id: str):
        """Test creating FormFieldUpdated event."""
        field_id = str(uuid4())
        event = FormFieldUpdated(
            org_id=org_id,
            user_id=user_id,
            field_id=field_id,
            document_id=document_id,
            field_name="First Name",
            old_value="John",
            new_value="Jonathan",
        )

        assert event.field_id == field_id
        assert event.field_name == "First Name"
        assert event.old_value == "John"
        assert event.new_value == "Jonathan"

    def test_event_type(self, org_id: str, user_id: str):
        """Test event_type property."""
        event = FormFieldUpdated(org_id=org_id, user_id=user_id)
        assert event.event_type == "intelligence.form_field_updated"


class TestFormFieldVerified:
    """Tests for FormFieldVerified event."""

    def test_event_creation(self, org_id: str, user_id: str, document_id: str):
        """Test creating FormFieldVerified event."""
        field_id = str(uuid4())
        event = FormFieldVerified(
            org_id=org_id,
            user_id=user_id,
            field_id=field_id,
            document_id=document_id,
            field_name="First Name",
            field_value="John",
        )

        assert event.field_id == field_id
        assert event.field_name == "First Name"
        assert event.field_value == "John"

    def test_event_type(self, org_id: str, user_id: str):
        """Test event_type property."""
        event = FormFieldVerified(org_id=org_id, user_id=user_id)
        assert event.event_type == "intelligence.form_field_verified"


class TestFormExtractionFailed:
    """Tests for FormExtractionFailed event."""

    def test_event_creation(self, org_id: str, user_id: str, document_id: str):
        """Test creating FormExtractionFailed event."""
        event = FormExtractionFailed(
            org_id=org_id,
            user_id=user_id,
            document_id=document_id,
            error="Template matching failed",
            parser="template",
        )

        assert event.document_id == document_id
        assert event.error == "Template matching failed"
        assert event.parser == "template"

    def test_event_type(self, org_id: str, user_id: str):
        """Test event_type property."""
        event = FormExtractionFailed(org_id=org_id, user_id=user_id)
        assert event.event_type == "intelligence.form_extraction_failed"


class TestFormTemplateCreated:
    """Tests for FormTemplateCreated event."""

    def test_event_creation(self, org_id: str, user_id: str):
        """Test creating FormTemplateCreated event."""
        template_id = str(uuid4())
        event = FormTemplateCreated(
            org_id=org_id,
            user_id=user_id,
            template_id=template_id,
            name="Invoice Template",
            category="invoice",
            field_count=12,
        )

        assert event.template_id == template_id
        assert event.name == "Invoice Template"
        assert event.category == "invoice"
        assert event.field_count == 12

    def test_event_type(self, org_id: str, user_id: str):
        """Test event_type property."""
        event = FormTemplateCreated(org_id=org_id, user_id=user_id)
        assert event.event_type == "intelligence.form_template_created"


class TestFormTemplateUpdated:
    """Tests for FormTemplateUpdated event."""

    def test_event_creation(self, org_id: str, user_id: str):
        """Test creating FormTemplateUpdated event."""
        template_id = str(uuid4())
        event = FormTemplateUpdated(
            org_id=org_id,
            user_id=user_id,
            template_id=template_id,
            name="Invoice Template v2",
            changes={"name": "Invoice Template v2", "field_count": 15},
        )

        assert event.template_id == template_id
        assert event.name == "Invoice Template v2"
        assert event.changes["field_count"] == 15

    def test_event_type(self, org_id: str, user_id: str):
        """Test event_type property."""
        event = FormTemplateUpdated(org_id=org_id, user_id=user_id)
        assert event.event_type == "intelligence.form_template_updated"


class TestFormTemplateDeleted:
    """Tests for FormTemplateDeleted event."""

    def test_event_creation(self, org_id: str, user_id: str):
        """Test creating FormTemplateDeleted event."""
        template_id = str(uuid4())
        event = FormTemplateDeleted(
            org_id=org_id,
            user_id=user_id,
            template_id=template_id,
            name="Invoice Template",
        )

        assert event.template_id == template_id
        assert event.name == "Invoice Template"

    def test_event_type(self, org_id: str, user_id: str):
        """Test event_type property."""
        event = FormTemplateDeleted(org_id=org_id, user_id=user_id)
        assert event.event_type == "intelligence.form_template_deleted"
