"""
Tests for Document Intelligence schemas.

Tests written BEFORE implementation following TDD.
"""

import pytest
from datetime import datetime
from uuid import uuid4
from pydantic import ValidationError

from app.features.intelligence.schemas import (
    # Entity Extraction
    EntityExtractionRequest,
    EntityExtractionResponse,
    EntityResponse,
    EntityFilters,
    EntityUpdate,
    EntityStatistics,
    ExportFormat,
    # Classification
    ClassificationRequest,
    ClassificationResponse,
    CategoryScore,
    ClassificationHistoryItem,
    # Form Recognition
    FormExtractionRequest,
    FormExtractionResponse,
    FormFieldResponse,
    FormFieldUpdate,
    FormTemplateRequest,
    FormTemplateResponse,
    FormTemplateUpdate,
    BoundingBox,
    ExpectedField,
)
from app.features.intelligence.models import EntityType, DocumentCategory


class TestEntityExtractionRequest:
    """Tests for EntityExtractionRequest schema."""

    def test_valid_request(self, document_id: str):
        """Test valid entity extraction request."""
        request = EntityExtractionRequest(document_id=document_id)
        assert request.document_id == document_id

    def test_request_with_entity_types(self, document_id: str):
        """Test request with specific entity types."""
        request = EntityExtractionRequest(
            document_id=document_id,
            entity_types=[EntityType.PERSON, EntityType.ORGANIZATION],
        )
        assert len(request.entity_types) == 2
        assert EntityType.PERSON in request.entity_types

    def test_default_confidence_threshold(self, document_id: str):
        """Test default confidence threshold."""
        request = EntityExtractionRequest(document_id=document_id)
        assert request.confidence_threshold == 0.5

    def test_custom_confidence_threshold(self, document_id: str):
        """Test custom confidence threshold."""
        request = EntityExtractionRequest(
            document_id=document_id,
            confidence_threshold=0.8,
        )
        assert request.confidence_threshold == 0.8

    def test_confidence_threshold_validation_min(self, document_id: str):
        """Test confidence threshold minimum validation."""
        with pytest.raises(ValidationError):
            EntityExtractionRequest(
                document_id=document_id,
                confidence_threshold=-0.1,
            )

    def test_confidence_threshold_validation_max(self, document_id: str):
        """Test confidence threshold maximum validation."""
        with pytest.raises(ValidationError):
            EntityExtractionRequest(
                document_id=document_id,
                confidence_threshold=1.5,
            )

    def test_default_extractor(self, document_id: str):
        """Test default extractor selection."""
        request = EntityExtractionRequest(document_id=document_id)
        assert request.extractor == "auto"

    def test_specific_extractor(self, document_id: str):
        """Test specific extractor selection."""
        request = EntityExtractionRequest(
            document_id=document_id,
            extractor="llm",
        )
        assert request.extractor == "llm"

    def test_invalid_extractor(self, document_id: str):
        """Test invalid extractor rejection."""
        with pytest.raises(ValidationError):
            EntityExtractionRequest(
                document_id=document_id,
                extractor="invalid",
            )

    def test_include_context_default(self, document_id: str):
        """Test include_context default value."""
        request = EntityExtractionRequest(document_id=document_id)
        assert request.include_context is True

    def test_context_window_default(self, document_id: str):
        """Test context_window default value."""
        request = EntityExtractionRequest(document_id=document_id)
        assert request.context_window == 50


class TestEntityResponse:
    """Tests for EntityResponse schema."""

    def test_entity_response_creation(self):
        """Test creating an entity response."""
        entity_id = str(uuid4())
        response = EntityResponse(
            id=entity_id,
            entity_type=EntityType.PERSON,
            value="John Smith",
            confidence=0.95,
        )

        assert response.id == entity_id
        assert response.entity_type == EntityType.PERSON
        assert response.value == "John Smith"
        assert response.confidence == 0.95

    def test_entity_response_with_normalized_value(self):
        """Test entity response with normalized value."""
        response = EntityResponse(
            id=str(uuid4()),
            entity_type=EntityType.DATE,
            value="March 15, 2020",
            normalized_value="2020-03-15",
            confidence=0.98,
        )

        assert response.normalized_value == "2020-03-15"

    def test_entity_response_with_position(self):
        """Test entity response with position."""
        response = EntityResponse(
            id=str(uuid4()),
            entity_type=EntityType.PERSON,
            value="John Smith",
            confidence=0.95,
            start_position=10,
            end_position=20,
        )

        assert response.start_position == 10
        assert response.end_position == 20

    def test_entity_response_with_context(self):
        """Test entity response with context."""
        response = EntityResponse(
            id=str(uuid4()),
            entity_type=EntityType.PERSON,
            value="John Smith",
            confidence=0.95,
            context="CEO John Smith announced",
        )

        assert response.context == "CEO John Smith announced"


class TestEntityExtractionResponse:
    """Tests for EntityExtractionResponse schema."""

    def test_extraction_response_creation(self, document_id: str):
        """Test creating an extraction response."""
        entity = EntityResponse(
            id=str(uuid4()),
            entity_type=EntityType.PERSON,
            value="John Smith",
            confidence=0.95,
        )
        response = EntityExtractionResponse(
            document_id=document_id,
            entities=[entity],
            total_count=1,
            extraction_time_ms=150,
            extractor_used="llm",
        )

        assert response.document_id == document_id
        assert len(response.entities) == 1
        assert response.total_count == 1
        assert response.extraction_time_ms == 150
        assert response.extractor_used == "llm"

    def test_extraction_response_multiple_entities(self, document_id: str):
        """Test extraction response with multiple entities."""
        entities = [
            EntityResponse(
                id=str(uuid4()),
                entity_type=EntityType.PERSON,
                value="John Smith",
                confidence=0.95,
            ),
            EntityResponse(
                id=str(uuid4()),
                entity_type=EntityType.ORGANIZATION,
                value="Acme Corp",
                confidence=0.92,
            ),
        ]
        response = EntityExtractionResponse(
            document_id=document_id,
            entities=entities,
            total_count=2,
            extraction_time_ms=200,
            extractor_used="llm",
        )

        assert len(response.entities) == 2
        assert response.total_count == 2


class TestEntityFilters:
    """Tests for EntityFilters schema."""

    def test_empty_filters(self):
        """Test empty filters."""
        filters = EntityFilters()
        assert filters.entity_types is None
        assert filters.min_confidence is None
        assert filters.search_query is None

    def test_filters_with_entity_types(self):
        """Test filters with entity types."""
        filters = EntityFilters(
            entity_types=[EntityType.PERSON, EntityType.ORGANIZATION],
        )
        assert len(filters.entity_types) == 2

    def test_filters_with_confidence(self):
        """Test filters with minimum confidence."""
        filters = EntityFilters(min_confidence=0.8)
        assert filters.min_confidence == 0.8

    def test_filters_with_search(self):
        """Test filters with search query."""
        filters = EntityFilters(search_query="John")
        assert filters.search_query == "John"

    def test_filters_pagination(self):
        """Test filters with pagination."""
        filters = EntityFilters(page=2, page_size=20)
        assert filters.page == 2
        assert filters.page_size == 20


class TestEntityUpdate:
    """Tests for EntityUpdate schema."""

    def test_update_value(self):
        """Test updating entity value."""
        update = EntityUpdate(value="Jane Smith")
        assert update.value == "Jane Smith"

    def test_update_normalized_value(self):
        """Test updating normalized value."""
        update = EntityUpdate(normalized_value="2020-03-15")
        assert update.normalized_value == "2020-03-15"

    def test_update_entity_type(self):
        """Test updating entity type."""
        update = EntityUpdate(entity_type=EntityType.ORGANIZATION)
        assert update.entity_type == EntityType.ORGANIZATION

    def test_empty_update(self):
        """Test empty update (all fields optional)."""
        update = EntityUpdate()
        assert update.value is None
        assert update.entity_type is None


class TestEntityStatistics:
    """Tests for EntityStatistics schema."""

    def test_statistics_creation(self):
        """Test creating entity statistics."""
        stats = EntityStatistics(
            total_entities=100,
            by_type={"person": 40, "organization": 30, "date": 20, "money": 10},
            documents_with_entities=50,
        )

        assert stats.total_entities == 100
        assert stats.by_type["person"] == 40
        assert stats.documents_with_entities == 50


class TestExportFormat:
    """Tests for ExportFormat enum."""

    def test_json_format(self):
        """Test JSON export format."""
        assert ExportFormat.JSON == "json"

    def test_csv_format(self):
        """Test CSV export format."""
        assert ExportFormat.CSV == "csv"


class TestClassificationRequest:
    """Tests for ClassificationRequest schema."""

    def test_valid_request(self, document_id: str):
        """Test valid classification request."""
        request = ClassificationRequest(document_id=document_id)
        assert request.document_id == document_id

    def test_default_classifier(self, document_id: str):
        """Test default classifier selection."""
        request = ClassificationRequest(document_id=document_id)
        assert request.classifier == "auto"

    def test_specific_classifier(self, document_id: str):
        """Test specific classifier selection."""
        request = ClassificationRequest(
            document_id=document_id,
            classifier="llm",
        )
        assert request.classifier == "llm"

    def test_invalid_classifier(self, document_id: str):
        """Test invalid classifier rejection."""
        with pytest.raises(ValidationError):
            ClassificationRequest(
                document_id=document_id,
                classifier="invalid",
            )


class TestCategoryScore:
    """Tests for CategoryScore schema."""

    def test_category_score_creation(self):
        """Test creating a category score."""
        score = CategoryScore(
            category=DocumentCategory.INVOICE,
            confidence=0.95,
        )

        assert score.category == DocumentCategory.INVOICE
        assert score.confidence == 0.95

    def test_category_score_confidence_range(self):
        """Test confidence is in valid range."""
        score = CategoryScore(
            category=DocumentCategory.CONTRACT,
            confidence=0.5,
        )
        assert 0.0 <= score.confidence <= 1.0


class TestClassificationResponse:
    """Tests for ClassificationResponse schema."""

    def test_classification_response_creation(self, document_id: str):
        """Test creating a classification response."""
        response = ClassificationResponse(
            document_id=document_id,
            primary_category=DocumentCategory.INVOICE,
            confidence=0.95,
            all_categories=[
                CategoryScore(category=DocumentCategory.INVOICE, confidence=0.95),
                CategoryScore(category=DocumentCategory.RECEIPT, confidence=0.70),
            ],
            classifier_used="llm",
        )

        assert response.document_id == document_id
        assert response.primary_category == DocumentCategory.INVOICE
        assert response.confidence == 0.95
        assert len(response.all_categories) == 2
        assert response.classifier_used == "llm"

    def test_classification_response_with_reasoning(self, document_id: str):
        """Test classification response with reasoning."""
        response = ClassificationResponse(
            document_id=document_id,
            primary_category=DocumentCategory.INVOICE,
            confidence=0.95,
            all_categories=[],
            classifier_used="llm",
            reasoning="Contains invoice number and line items",
        )

        assert response.reasoning == "Contains invoice number and line items"


class TestFormExtractionRequest:
    """Tests for FormExtractionRequest schema."""

    def test_valid_request(self, document_id: str):
        """Test valid form extraction request."""
        request = FormExtractionRequest(document_id=document_id)
        assert request.document_id == document_id

    def test_request_with_template(self, document_id: str):
        """Test request with template ID."""
        template_id = str(uuid4())
        request = FormExtractionRequest(
            document_id=document_id,
            template_id=template_id,
        )
        assert request.template_id == template_id

    def test_default_parser(self, document_id: str):
        """Test default parser selection."""
        request = FormExtractionRequest(document_id=document_id)
        assert request.parser == "auto"

    def test_specific_parser(self, document_id: str):
        """Test specific parser selection."""
        request = FormExtractionRequest(
            document_id=document_id,
            parser="llm",
        )
        assert request.parser == "llm"


class TestBoundingBox:
    """Tests for BoundingBox schema."""

    def test_bounding_box_creation(self):
        """Test creating a bounding box."""
        box = BoundingBox(
            x=100,
            y=200,
            width=150,
            height=20,
            page=1,
        )

        assert box.x == 100
        assert box.y == 200
        assert box.width == 150
        assert box.height == 20
        assert box.page == 1

    def test_bounding_box_non_negative(self):
        """Test bounding box values must be non-negative."""
        with pytest.raises(ValidationError):
            BoundingBox(x=-10, y=100, width=150, height=20, page=1)


class TestFormFieldResponse:
    """Tests for FormFieldResponse schema."""

    def test_form_field_response_creation(self):
        """Test creating a form field response."""
        field_id = str(uuid4())
        response = FormFieldResponse(
            id=field_id,
            field_name="First Name",
            field_value="John",
            field_type="text",
            confidence=0.98,
            is_verified=False,
        )

        assert response.id == field_id
        assert response.field_name == "First Name"
        assert response.field_value == "John"
        assert response.field_type == "text"
        assert response.confidence == 0.98
        assert response.is_verified is False

    def test_form_field_response_with_bounding_box(self):
        """Test form field response with bounding box."""
        box = BoundingBox(x=100, y=200, width=150, height=20, page=1)
        response = FormFieldResponse(
            id=str(uuid4()),
            field_name="First Name",
            field_value="John",
            field_type="text",
            confidence=0.98,
            is_verified=False,
            bounding_box=box,
        )

        assert response.bounding_box is not None
        assert response.bounding_box.x == 100


class TestFormExtractionResponse:
    """Tests for FormExtractionResponse schema."""

    def test_form_extraction_response_creation(self, document_id: str):
        """Test creating a form extraction response."""
        field = FormFieldResponse(
            id=str(uuid4()),
            field_name="First Name",
            field_value="John",
            field_type="text",
            confidence=0.98,
            is_verified=False,
        )
        response = FormExtractionResponse(
            document_id=document_id,
            fields=[field],
            extraction_time_ms=250,
        )

        assert response.document_id == document_id
        assert len(response.fields) == 1
        assert response.extraction_time_ms == 250

    def test_form_extraction_response_with_template(self, document_id: str):
        """Test form extraction response with matched template."""
        response = FormExtractionResponse(
            document_id=document_id,
            fields=[],
            extraction_time_ms=150,
            template_matched="Invoice Template",
        )

        assert response.template_matched == "Invoice Template"


class TestFormFieldUpdate:
    """Tests for FormFieldUpdate schema."""

    def test_update_value(self):
        """Test updating field value."""
        update = FormFieldUpdate(field_value="Jane")
        assert update.field_value == "Jane"

    def test_update_verified(self):
        """Test updating verified status."""
        update = FormFieldUpdate(is_verified=True)
        assert update.is_verified is True

    def test_empty_update(self):
        """Test empty update."""
        update = FormFieldUpdate()
        assert update.field_value is None
        assert update.is_verified is None


class TestFormTemplateRequest:
    """Tests for FormTemplateRequest schema."""

    def test_valid_request(self):
        """Test valid template request."""
        request = FormTemplateRequest(
            name="Invoice Template",
            description="Template for invoices",
        )

        assert request.name == "Invoice Template"
        assert request.description == "Template for invoices"

    def test_request_with_expected_fields(self):
        """Test request with expected fields."""
        fields = [
            ExpectedField(name="Invoice Number", field_type="text", required=True),
            ExpectedField(name="Total", field_type="number", required=True),
        ]
        request = FormTemplateRequest(
            name="Invoice Template",
            expected_fields=fields,
        )

        assert len(request.expected_fields) == 2

    def test_request_with_category(self):
        """Test request with category."""
        request = FormTemplateRequest(
            name="Invoice Template",
            category=DocumentCategory.INVOICE,
        )

        assert request.category == DocumentCategory.INVOICE


class TestExpectedField:
    """Tests for ExpectedField schema."""

    def test_expected_field_creation(self):
        """Test creating an expected field."""
        field = ExpectedField(
            name="Invoice Number",
            field_type="text",
            required=True,
        )

        assert field.name == "Invoice Number"
        assert field.field_type == "text"
        assert field.required is True

    def test_expected_field_with_validation(self):
        """Test expected field with validation rules."""
        field = ExpectedField(
            name="Total",
            field_type="number",
            required=True,
            validation={"min": 0, "max": 1000000},
        )

        assert field.validation == {"min": 0, "max": 1000000}

    def test_expected_field_optional_by_default(self):
        """Test expected field is optional by default."""
        field = ExpectedField(
            name="Notes",
            field_type="text",
        )

        assert field.required is False


class TestFormTemplateResponse:
    """Tests for FormTemplateResponse schema."""

    def test_template_response_creation(self, org_id: str):
        """Test creating a template response."""
        template_id = str(uuid4())
        response = FormTemplateResponse(
            id=template_id,
            name="Invoice Template",
            description="Template for invoices",
            expected_fields=[],
            created_at=datetime.utcnow(),
        )

        assert response.id == template_id
        assert response.name == "Invoice Template"
        assert response.description == "Template for invoices"

    def test_template_response_with_fields(self):
        """Test template response with expected fields."""
        fields = [
            ExpectedField(name="Invoice Number", field_type="text", required=True),
        ]
        response = FormTemplateResponse(
            id=str(uuid4()),
            name="Invoice Template",
            expected_fields=fields,
            created_at=datetime.utcnow(),
        )

        assert len(response.expected_fields) == 1
