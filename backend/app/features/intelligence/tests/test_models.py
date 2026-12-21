"""
Tests for Document Intelligence models.

Tests written BEFORE implementation following TDD.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from app.features.intelligence.models import (
    EntityType,
    ExtractedEntity,
    DocumentCategory,
    DocumentClassification,
    FormField,
    FormTemplate,
)


class TestEntityType:
    """Tests for EntityType enum."""

    def test_entity_type_person(self):
        """Test PERSON entity type exists."""
        assert EntityType.PERSON == "person"

    def test_entity_type_organization(self):
        """Test ORGANIZATION entity type exists."""
        assert EntityType.ORGANIZATION == "organization"

    def test_entity_type_date(self):
        """Test DATE entity type exists."""
        assert EntityType.DATE == "date"

    def test_entity_type_money(self):
        """Test MONEY entity type exists."""
        assert EntityType.MONEY == "money"

    def test_entity_type_location(self):
        """Test LOCATION entity type exists."""
        assert EntityType.LOCATION == "location"

    def test_entity_type_email(self):
        """Test EMAIL entity type exists."""
        assert EntityType.EMAIL == "email"

    def test_entity_type_phone(self):
        """Test PHONE entity type exists."""
        assert EntityType.PHONE == "phone"

    def test_entity_type_url(self):
        """Test URL entity type exists."""
        assert EntityType.URL == "url"

    def test_entity_type_custom(self):
        """Test CUSTOM entity type exists."""
        assert EntityType.CUSTOM == "custom"

    def test_entity_type_is_string_enum(self):
        """Test EntityType values are strings."""
        for entity_type in EntityType:
            assert isinstance(entity_type.value, str)


class TestExtractedEntity:
    """Tests for ExtractedEntity model."""

    def test_extracted_entity_creation(self, org_id: str, user_id: str, document_id: str):
        """Test creating an ExtractedEntity with required fields."""
        entity = ExtractedEntity(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            entity_type=EntityType.PERSON,
            value="John Smith",
            confidence=0.95,
            extractor_type="llm",
        )

        assert entity.org_id == org_id
        assert entity.created_by_id == user_id
        assert entity.document_id == document_id
        assert entity.entity_type == EntityType.PERSON
        assert entity.value == "John Smith"
        assert entity.confidence == 0.95
        assert entity.extractor_type == "llm"

    def test_extracted_entity_with_position(self, org_id: str, user_id: str, document_id: str):
        """Test ExtractedEntity with character position tracking."""
        entity = ExtractedEntity(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            entity_type=EntityType.PERSON,
            value="John Smith",
            confidence=0.95,
            start_position=10,
            end_position=20,
            extractor_type="spacy",
        )

        assert entity.start_position == 10
        assert entity.end_position == 20

    def test_extracted_entity_with_normalized_value(self, org_id: str, user_id: str, document_id: str):
        """Test ExtractedEntity with normalized value."""
        entity = ExtractedEntity(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            entity_type=EntityType.DATE,
            value="March 15, 2020",
            normalized_value="2020-03-15",
            confidence=0.98,
            extractor_type="llm",
        )

        assert entity.value == "March 15, 2020"
        assert entity.normalized_value == "2020-03-15"

    def test_extracted_entity_with_context(self, org_id: str, user_id: str, document_id: str):
        """Test ExtractedEntity with surrounding context."""
        entity = ExtractedEntity(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            entity_type=EntityType.PERSON,
            value="John Smith",
            confidence=0.95,
            context="CEO John Smith announced the merger",
            extractor_type="llm",
        )

        assert entity.context == "CEO John Smith announced the merger"

    def test_extracted_entity_with_metadata(self, org_id: str, user_id: str, document_id: str):
        """Test ExtractedEntity with additional metadata."""
        metadata = {"role": "CEO", "department": "Executive"}
        entity = ExtractedEntity(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            entity_type=EntityType.PERSON,
            value="John Smith",
            confidence=0.95,
            metadata=metadata,
            extractor_type="llm",
        )

        assert entity.metadata == metadata
        assert entity.metadata["role"] == "CEO"

    def test_extracted_entity_confidence_range(self, org_id: str, user_id: str, document_id: str):
        """Test that confidence must be between 0.0 and 1.0."""
        entity = ExtractedEntity(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            entity_type=EntityType.PERSON,
            value="John Smith",
            confidence=0.0,
            extractor_type="llm",
        )
        assert entity.confidence == 0.0

        entity2 = ExtractedEntity(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            entity_type=EntityType.PERSON,
            value="John Smith",
            confidence=1.0,
            extractor_type="llm",
        )
        assert entity2.confidence == 1.0

    def test_extracted_entity_has_id(self, org_id: str, user_id: str, document_id: str):
        """Test ExtractedEntity gets an ID assigned."""
        entity = ExtractedEntity(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            entity_type=EntityType.PERSON,
            value="John Smith",
            confidence=0.95,
            extractor_type="llm",
        )
        # ID is assigned by database, check model accepts it
        entity.id = str(uuid4())
        assert entity.id is not None
        assert len(entity.id) == 36  # UUID format

    def test_extracted_entity_tablename(self):
        """Test ExtractedEntity has correct table name."""
        assert ExtractedEntity.__tablename__ == "extracted_entities"


class TestDocumentCategory:
    """Tests for DocumentCategory enum."""

    def test_category_invoice(self):
        """Test INVOICE category exists."""
        assert DocumentCategory.INVOICE == "invoice"

    def test_category_contract(self):
        """Test CONTRACT category exists."""
        assert DocumentCategory.CONTRACT == "contract"

    def test_category_report(self):
        """Test REPORT category exists."""
        assert DocumentCategory.REPORT == "report"

    def test_category_resume(self):
        """Test RESUME category exists."""
        assert DocumentCategory.RESUME == "resume"

    def test_category_letter(self):
        """Test LETTER category exists."""
        assert DocumentCategory.LETTER == "letter"

    def test_category_email(self):
        """Test EMAIL category exists."""
        assert DocumentCategory.EMAIL == "email"

    def test_category_legal(self):
        """Test LEGAL category exists."""
        assert DocumentCategory.LEGAL == "legal"

    def test_category_financial(self):
        """Test FINANCIAL category exists."""
        assert DocumentCategory.FINANCIAL == "financial"

    def test_category_technical(self):
        """Test TECHNICAL category exists."""
        assert DocumentCategory.TECHNICAL == "technical"

    def test_category_medical(self):
        """Test MEDICAL category exists."""
        assert DocumentCategory.MEDICAL == "medical"

    def test_category_receipt(self):
        """Test RECEIPT category exists."""
        assert DocumentCategory.RECEIPT == "receipt"

    def test_category_form(self):
        """Test FORM category exists."""
        assert DocumentCategory.FORM == "form"

    def test_category_presentation(self):
        """Test PRESENTATION category exists."""
        assert DocumentCategory.PRESENTATION == "presentation"

    def test_category_spreadsheet(self):
        """Test SPREADSHEET category exists."""
        assert DocumentCategory.SPREADSHEET == "spreadsheet"

    def test_category_other(self):
        """Test OTHER category exists."""
        assert DocumentCategory.OTHER == "other"

    def test_all_categories_are_strings(self):
        """Test all category values are strings."""
        for category in DocumentCategory:
            assert isinstance(category.value, str)


class TestDocumentClassification:
    """Tests for DocumentClassification model."""

    def test_classification_creation(self, org_id: str, user_id: str, document_id: str):
        """Test creating a DocumentClassification."""
        classification = DocumentClassification(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            category=DocumentCategory.INVOICE,
            confidence=0.95,
            classifier_type="llm",
        )

        assert classification.org_id == org_id
        assert classification.document_id == document_id
        assert classification.category == DocumentCategory.INVOICE
        assert classification.confidence == 0.95
        assert classification.classifier_type == "llm"

    def test_classification_is_primary_default(self, org_id: str, user_id: str, document_id: str):
        """Test classification is primary by default."""
        classification = DocumentClassification(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            category=DocumentCategory.INVOICE,
            confidence=0.95,
            classifier_type="llm",
        )

        assert classification.is_primary is True

    def test_classification_manual_override(self, org_id: str, user_id: str, document_id: str):
        """Test classification manual override flag."""
        classification = DocumentClassification(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            category=DocumentCategory.CONTRACT,
            confidence=1.0,
            is_manual_override=True,
            classifier_type="manual",
        )

        assert classification.is_manual_override is True
        assert classification.classifier_type == "manual"

    def test_classification_with_reasoning(self, org_id: str, user_id: str, document_id: str):
        """Test classification with reasoning explanation."""
        classification = DocumentClassification(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            category=DocumentCategory.INVOICE,
            confidence=0.95,
            reasoning="Contains invoice number, line items, and total",
            classifier_type="llm",
        )

        assert classification.reasoning == "Contains invoice number, line items, and total"

    def test_classification_tablename(self):
        """Test DocumentClassification has correct table name."""
        assert DocumentClassification.__tablename__ == "document_classifications"


class TestFormField:
    """Tests for FormField model."""

    def test_form_field_creation(self, org_id: str, user_id: str, document_id: str):
        """Test creating a FormField."""
        field = FormField(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            field_name="First Name",
            field_value="John",
            field_type="text",
            confidence=0.98,
        )

        assert field.org_id == org_id
        assert field.document_id == document_id
        assert field.field_name == "First Name"
        assert field.field_value == "John"
        assert field.field_type == "text"
        assert field.confidence == 0.98

    def test_form_field_with_bounding_box(self, org_id: str, user_id: str, document_id: str):
        """Test FormField with bounding box for PDFs."""
        bounding_box = {"x": 100, "y": 200, "width": 150, "height": 20, "page": 1}
        field = FormField(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            field_name="First Name",
            field_value="John",
            field_type="text",
            confidence=0.98,
            bounding_box=bounding_box,
        )

        assert field.bounding_box == bounding_box
        assert field.bounding_box["page"] == 1

    def test_form_field_verified_default(self, org_id: str, user_id: str, document_id: str):
        """Test FormField is not verified by default."""
        field = FormField(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            field_name="First Name",
            field_value="John",
            field_type="text",
            confidence=0.98,
        )

        assert field.is_verified is False

    def test_form_field_with_template(self, org_id: str, user_id: str, document_id: str):
        """Test FormField with template reference."""
        template_id = str(uuid4())
        field = FormField(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            field_name="First Name",
            field_value="John",
            field_type="text",
            confidence=0.98,
            template_id=template_id,
        )

        assert field.template_id == template_id

    def test_form_field_types(self, org_id: str, user_id: str, document_id: str):
        """Test various field types."""
        field_types = ["text", "date", "number", "checkbox", "signature", "table"]
        for field_type in field_types:
            field = FormField(
                org_id=org_id,
                created_by_id=user_id,
                document_id=document_id,
                field_name="Test Field",
                field_value="test",
                field_type=field_type,
                confidence=0.95,
            )
            assert field.field_type == field_type

    def test_form_field_tablename(self):
        """Test FormField has correct table name."""
        assert FormField.__tablename__ == "form_fields"


class TestFormTemplate:
    """Tests for FormTemplate model."""

    def test_form_template_creation(self, org_id: str, user_id: str):
        """Test creating a FormTemplate."""
        template = FormTemplate(
            org_id=org_id,
            created_by_id=user_id,
            name="Invoice Template",
            description="Template for extracting invoice fields",
        )

        assert template.org_id == org_id
        assert template.name == "Invoice Template"
        assert template.description == "Template for extracting invoice fields"

    def test_form_template_with_expected_fields(self, org_id: str, user_id: str):
        """Test FormTemplate with expected fields configuration."""
        expected_fields = [
            {"name": "Invoice Number", "type": "text", "required": True},
            {"name": "Date", "type": "date", "required": True},
            {"name": "Total", "type": "number", "required": True, "validation": {"min": 0}},
            {"name": "Notes", "type": "text", "required": False},
        ]
        template = FormTemplate(
            org_id=org_id,
            created_by_id=user_id,
            name="Invoice Template",
            expected_fields=expected_fields,
        )

        assert template.expected_fields == expected_fields
        assert len(template.expected_fields) == 4
        assert template.expected_fields[0]["name"] == "Invoice Number"
        assert template.expected_fields[2]["validation"]["min"] == 0

    def test_form_template_with_category(self, org_id: str, user_id: str):
        """Test FormTemplate with associated category."""
        template = FormTemplate(
            org_id=org_id,
            created_by_id=user_id,
            name="Invoice Template",
            category=DocumentCategory.INVOICE,
        )

        assert template.category == DocumentCategory.INVOICE

    def test_form_template_with_sample_document(self, org_id: str, user_id: str, document_id: str):
        """Test FormTemplate with sample document reference."""
        template = FormTemplate(
            org_id=org_id,
            created_by_id=user_id,
            name="Invoice Template",
            sample_document_id=document_id,
        )

        assert template.sample_document_id == document_id

    def test_form_template_tablename(self):
        """Test FormTemplate has correct table name."""
        assert FormTemplate.__tablename__ == "form_templates"
