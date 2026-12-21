"""
Tests for Intelligence service.

Tests written following TDD approach.
"""

import pytest
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from app.features.intelligence.service import IntelligenceService, IIntelligenceService
from app.features.intelligence.models import (
    EntityType,
    ExtractedEntity,
    DocumentCategory,
    DocumentClassification,
    FormField,
    FormTemplate,
)
from app.features.intelligence.schemas import (
    EntityExtractionRequest,
    EntityExtractionResponse,
    EntityResponse,
    EntityFilters,
    EntityUpdate,
    EntityStatistics,
    ExportFormat,
    ClassificationRequest,
    ClassificationResponse,
    ManualClassificationRequest,
    FormExtractionRequest,
    FormExtractionResponse,
    FormFieldResponse,
    FormFieldUpdate,
    FormTemplateRequest,
    FormTemplateResponse,
    FormTemplateUpdate,
    PaginatedEntityResponse,
)
from app.features.intelligence.repository import (
    IEntityRepository,
    IClassificationRepository,
    IFormFieldRepository,
    IFormTemplateRepository,
)
from app.features.intelligence.extractors.base import ExtractedEntityData
from app.features.intelligence.events import (
    EntitiesExtracted,
    EntityUpdated,
    EntityDeleted,
    ExtractionFailed,
    DocumentClassified,
    FormFieldsExtracted,
)
from app.features.intelligence.exceptions import (
    EntityNotFoundError,
    EntityExtractionError,
    ExtractorNotAvailableError,
    DocumentNotFoundError,
)


class TestIntelligenceServiceProtocol:
    """Tests for IIntelligenceService protocol."""

    def test_service_implements_protocol(
        self,
        mock_entity_repo,
        mock_classification_repo,
        mock_form_field_repo,
        mock_form_template_repo,
    ):
        """Test IntelligenceService implements IIntelligenceService."""
        service = IntelligenceService(
            entity_repo=mock_entity_repo,
            classification_repo=mock_classification_repo,
            form_field_repo=mock_form_field_repo,
            form_template_repo=mock_form_template_repo,
        )
        assert isinstance(service, IIntelligenceService)


class TestExtractEntities:
    """Tests for extract_entities method."""

    @pytest.mark.asyncio
    async def test_extract_entities_success(
        self,
        intelligence_service,
        org_id: str,
        user_id: str,
        document_id: str,
        mock_document_service,
        mock_extractor,
        mock_entity_repo,
        mock_event_bus,
        sample_text_with_entities: str,
    ):
        """Test successful entity extraction."""
        # Setup mocks
        mock_document_service.get_content = AsyncMock(return_value=sample_text_with_entities)
        mock_extractor.extract = AsyncMock(return_value=[
            ExtractedEntityData(
                entity_type=EntityType.EMAIL,
                value="john.smith@acme.com",
                confidence=0.99,
                normalized_value="john.smith@acme.com",
            ),
            ExtractedEntityData(
                entity_type=EntityType.PHONE,
                value="+1-555-123-4567",
                confidence=0.98,
            ),
        ])
        mock_extractor.extractor_type = "regex"

        # Create mock saved entities
        saved_entity1 = MagicMock()
        saved_entity1.id = str(uuid4())
        saved_entity1.entity_type = EntityType.EMAIL
        saved_entity1.value = "john.smith@acme.com"
        saved_entity1.normalized_value = "john.smith@acme.com"
        saved_entity1.confidence = 0.99
        saved_entity1.start_position = None
        saved_entity1.end_position = None
        saved_entity1.context = None

        saved_entity2 = MagicMock()
        saved_entity2.id = str(uuid4())
        saved_entity2.entity_type = EntityType.PHONE
        saved_entity2.value = "+1-555-123-4567"
        saved_entity2.normalized_value = None
        saved_entity2.confidence = 0.98
        saved_entity2.start_position = None
        saved_entity2.end_position = None
        saved_entity2.context = None

        mock_entity_repo.create_batch.return_value = [saved_entity1, saved_entity2]

        request = EntityExtractionRequest(
            document_id=document_id,
            entity_types=[EntityType.EMAIL, EntityType.PHONE],
            confidence_threshold=0.5,
            extractor="regex",
        )

        response = await intelligence_service.extract_entities(request, org_id, user_id)

        assert isinstance(response, EntityExtractionResponse)
        assert response.document_id == document_id
        assert response.total_count == 2
        assert response.extractor_used == "regex"
        assert len(response.entities) == 2

        # Verify event was published
        mock_event_bus.publish_async.assert_called_once()
        event = mock_event_bus.publish_async.call_args[0][0]
        assert isinstance(event, EntitiesExtracted)
        assert event.document_id == document_id
        assert event.entity_count == 2

    @pytest.mark.asyncio
    async def test_extract_entities_filters_by_confidence(
        self,
        intelligence_service,
        org_id: str,
        user_id: str,
        document_id: str,
        mock_document_service,
        mock_extractor,
        mock_entity_repo,
        sample_text_with_entities: str,
    ):
        """Test entity extraction filters by confidence threshold."""
        mock_document_service.get_content = AsyncMock(return_value=sample_text_with_entities)
        mock_extractor.extract = AsyncMock(return_value=[
            ExtractedEntityData(
                entity_type=EntityType.EMAIL,
                value="john@test.com",
                confidence=0.9,
            ),
            ExtractedEntityData(
                entity_type=EntityType.EMAIL,
                value="low@confidence.com",
                confidence=0.3,  # Below threshold
            ),
        ])
        mock_extractor.extractor_type = "regex"

        saved_entity = MagicMock()
        saved_entity.id = str(uuid4())
        saved_entity.entity_type = EntityType.EMAIL
        saved_entity.value = "john@test.com"
        saved_entity.normalized_value = None
        saved_entity.confidence = 0.9
        saved_entity.start_position = None
        saved_entity.end_position = None
        saved_entity.context = None

        mock_entity_repo.create_batch.return_value = [saved_entity]

        request = EntityExtractionRequest(
            document_id=document_id,
            confidence_threshold=0.5,  # Should filter out 0.3 confidence
        )

        response = await intelligence_service.extract_entities(request, org_id, user_id)

        # Only 1 entity should be saved (0.3 filtered out)
        assert response.total_count == 1

    @pytest.mark.asyncio
    async def test_extract_entities_document_not_found(
        self,
        intelligence_service,
        org_id: str,
        user_id: str,
        document_id: str,
        mock_document_service,
    ):
        """Test entity extraction raises error when document not found."""
        mock_document_service.get_content = AsyncMock(return_value=None)

        request = EntityExtractionRequest(document_id=document_id)

        with pytest.raises(DocumentNotFoundError):
            await intelligence_service.extract_entities(request, org_id, user_id)

    @pytest.mark.asyncio
    async def test_extract_entities_extractor_not_available(
        self,
        intelligence_service_no_extractor,
        org_id: str,
        user_id: str,
        document_id: str,
        mock_document_service,
        sample_text_with_entities: str,
    ):
        """Test entity extraction raises error when extractor not available."""
        mock_document_service.get_content = AsyncMock(return_value=sample_text_with_entities)

        request = EntityExtractionRequest(
            document_id=document_id,
            extractor="llm",  # Request LLM but none configured
        )

        with pytest.raises(ExtractorNotAvailableError):
            await intelligence_service_no_extractor.extract_entities(request, org_id, user_id)

    @pytest.mark.asyncio
    async def test_extract_entities_emits_failure_event_on_error(
        self,
        intelligence_service,
        org_id: str,
        user_id: str,
        document_id: str,
        mock_document_service,
        mock_extractor,
        mock_event_bus,
        sample_text_with_entities: str,
    ):
        """Test entity extraction emits failure event on DB save error."""
        mock_document_service.get_content = AsyncMock(return_value=sample_text_with_entities)
        mock_extractor.extract = AsyncMock(return_value=[
            ExtractedEntityData(
                entity_type=EntityType.EMAIL,
                value="test@test.com",
                confidence=0.99,
            ),
        ])
        mock_extractor.extractor_type = "regex"

        # Make DB save fail to trigger the outer except → EntityExtractionError
        with patch("app.features.intelligence.service.get_async_db_context") as mock_db_ctx:
            mock_db_ctx.side_effect = Exception("DB connection failed")

            request = EntityExtractionRequest(document_id=document_id, force_refresh=True)

            with pytest.raises(EntityExtractionError):
                await intelligence_service.extract_entities(request, org_id, user_id)

        # Verify failure event was published
        mock_event_bus.publish_async.assert_called()
        event = mock_event_bus.publish_async.call_args[0][0]
        assert isinstance(event, ExtractionFailed)
        assert event.document_id == document_id


class TestGetEntities:
    """Tests for get_entities method."""

    @pytest.mark.asyncio
    async def test_get_entities_success(
        self,
        intelligence_service,
        org_id: str,
        document_id: str,
        mock_entity_repo,
    ):
        """Test get entities returns paginated response."""
        entity1 = MagicMock()
        entity1.id = str(uuid4())
        entity1.entity_type = EntityType.EMAIL
        entity1.value = "test@example.com"
        entity1.normalized_value = None
        entity1.confidence = 0.95
        entity1.start_position = 10
        entity1.end_position = 30
        entity1.context = "Contact: test@example.com"

        mock_entity_repo.get_by_document.return_value = [entity1]

        filters = EntityFilters(page=1, page_size=10)
        response = await intelligence_service.get_entities(document_id, org_id, filters)

        assert isinstance(response, PaginatedEntityResponse)
        assert len(response.items) == 1
        assert response.items[0].value == "test@example.com"
        assert response.page == 1
        assert response.page_size == 10

    @pytest.mark.asyncio
    async def test_get_entities_with_filters(
        self,
        intelligence_service,
        org_id: str,
        document_id: str,
        mock_entity_repo,
    ):
        """Test get entities applies filters correctly."""
        mock_entity_repo.get_by_document.return_value = []

        filters = EntityFilters(
            entity_types=[EntityType.EMAIL],
            min_confidence=0.8,
            page=2,
            page_size=5,
        )
        await intelligence_service.get_entities(document_id, org_id, filters)

        # Verify repository was called with correct filters
        mock_entity_repo.get_by_document.assert_called()
        call_args = mock_entity_repo.get_by_document.call_args
        assert call_args[0][0] == document_id
        assert call_args[0][1] == org_id

    @pytest.mark.asyncio
    async def test_get_entities_empty(
        self,
        intelligence_service,
        org_id: str,
        document_id: str,
        mock_entity_repo,
    ):
        """Test get entities returns empty response when no entities."""
        mock_entity_repo.get_by_document.return_value = []
        mock_entity_repo.count_by_document.return_value = 0

        filters = EntityFilters()
        response = await intelligence_service.get_entities(document_id, org_id, filters)

        assert isinstance(response, PaginatedEntityResponse)
        assert len(response.items) == 0
        assert response.total == 0


class TestGetEntity:
    """Tests for get_entity method."""

    @pytest.mark.asyncio
    async def test_get_entity_success(
        self,
        intelligence_service,
        org_id: str,
        mock_entity_repo,
    ):
        """Test get single entity by ID."""
        entity_id = str(uuid4())
        entity = MagicMock()
        entity.id = entity_id
        entity.entity_type = EntityType.PERSON
        entity.value = "John Smith"
        entity.normalized_value = None
        entity.confidence = 0.92
        entity.start_position = 5
        entity.end_position = 15
        entity.context = "Mr. John Smith is the CEO"

        mock_entity_repo.get_by_id.return_value = entity

        response = await intelligence_service.get_entity(entity_id, org_id)

        assert isinstance(response, EntityResponse)
        assert response.id == entity_id
        assert response.value == "John Smith"
        assert response.entity_type == EntityType.PERSON

    @pytest.mark.asyncio
    async def test_get_entity_not_found(
        self,
        intelligence_service,
        org_id: str,
        mock_entity_repo,
    ):
        """Test get entity raises error when not found."""
        entity_id = str(uuid4())
        mock_entity_repo.get_by_id.return_value = None

        with pytest.raises(EntityNotFoundError):
            await intelligence_service.get_entity(entity_id, org_id)


class TestUpdateEntity:
    """Tests for update_entity method."""

    @pytest.mark.asyncio
    async def test_update_entity_success(
        self,
        intelligence_service,
        org_id: str,
        user_id: str,
        document_id: str,
        mock_entity_repo,
        mock_event_bus,
    ):
        """Test update entity successfully."""
        entity_id = str(uuid4())

        existing_entity = MagicMock()
        existing_entity.id = entity_id
        existing_entity.document_id = document_id
        existing_entity.entity_type = EntityType.PERSON
        existing_entity.value = "John Smith"

        updated_entity = MagicMock()
        updated_entity.id = entity_id
        updated_entity.document_id = document_id
        updated_entity.entity_type = EntityType.PERSON
        updated_entity.value = "John A. Smith"
        updated_entity.normalized_value = "John A. Smith"
        updated_entity.confidence = 0.92
        updated_entity.start_position = 5
        updated_entity.end_position = 18
        updated_entity.context = "Mr. John A. Smith is the CEO"

        mock_entity_repo.get_by_id.return_value = existing_entity
        mock_entity_repo.update.return_value = updated_entity

        update = EntityUpdate(value="John A. Smith")
        response = await intelligence_service.update_entity(entity_id, org_id, user_id, update)

        assert isinstance(response, EntityResponse)
        assert response.value == "John A. Smith"

        # Verify event was published
        mock_event_bus.publish_async.assert_called_once()
        event = mock_event_bus.publish_async.call_args[0][0]
        assert isinstance(event, EntityUpdated)
        assert event.old_value == "John Smith"
        assert event.new_value == "John A. Smith"

    @pytest.mark.asyncio
    async def test_update_entity_not_found(
        self,
        intelligence_service,
        org_id: str,
        user_id: str,
        mock_entity_repo,
    ):
        """Test update entity raises error when not found."""
        entity_id = str(uuid4())
        mock_entity_repo.get_by_id.return_value = None

        update = EntityUpdate(value="New Value")
        with pytest.raises(EntityNotFoundError):
            await intelligence_service.update_entity(entity_id, org_id, user_id, update)

    @pytest.mark.asyncio
    async def test_update_entity_type(
        self,
        intelligence_service,
        org_id: str,
        user_id: str,
        document_id: str,
        mock_entity_repo,
        mock_event_bus,
    ):
        """Test update entity type."""
        entity_id = str(uuid4())

        existing_entity = MagicMock()
        existing_entity.id = entity_id
        existing_entity.document_id = document_id
        existing_entity.entity_type = EntityType.PERSON
        existing_entity.value = "John Smith"

        updated_entity = MagicMock()
        updated_entity.id = entity_id
        updated_entity.document_id = document_id
        updated_entity.entity_type = EntityType.ORGANIZATION
        updated_entity.value = "John Smith Inc"
        updated_entity.normalized_value = None
        updated_entity.confidence = 0.92
        updated_entity.start_position = 5
        updated_entity.end_position = 20
        updated_entity.context = None

        mock_entity_repo.get_by_id.return_value = existing_entity
        mock_entity_repo.update.return_value = updated_entity

        update = EntityUpdate(value="John Smith Inc", entity_type=EntityType.ORGANIZATION)
        response = await intelligence_service.update_entity(entity_id, org_id, user_id, update)

        assert response.entity_type == EntityType.ORGANIZATION


class TestDeleteEntity:
    """Tests for delete_entity method."""

    @pytest.mark.asyncio
    async def test_delete_entity_success(
        self,
        intelligence_service,
        org_id: str,
        user_id: str,
        document_id: str,
        mock_entity_repo,
        mock_event_bus,
    ):
        """Test delete entity successfully."""
        entity_id = str(uuid4())

        entity = MagicMock()
        entity.id = entity_id
        entity.document_id = document_id
        entity.entity_type = EntityType.EMAIL
        entity.value = "test@example.com"

        mock_entity_repo.get_by_id.return_value = entity
        mock_entity_repo.delete.return_value = True

        result = await intelligence_service.delete_entity(entity_id, org_id, user_id)

        assert result is True

        # Verify event was published
        mock_event_bus.publish_async.assert_called_once()
        event = mock_event_bus.publish_async.call_args[0][0]
        assert isinstance(event, EntityDeleted)
        assert event.entity_id == entity_id
        assert event.value == "test@example.com"

    @pytest.mark.asyncio
    async def test_delete_entity_not_found(
        self,
        intelligence_service,
        org_id: str,
        user_id: str,
        mock_entity_repo,
    ):
        """Test delete entity raises error when not found."""
        entity_id = str(uuid4())
        mock_entity_repo.get_by_id.return_value = None

        with pytest.raises(EntityNotFoundError):
            await intelligence_service.delete_entity(entity_id, org_id, user_id)


class TestGetEntityStatistics:
    """Tests for get_entity_statistics method."""

    @pytest.mark.asyncio
    async def test_get_entity_statistics(
        self,
        intelligence_service,
        org_id: str,
        mock_entity_repo,
    ):
        """Test get entity statistics."""
        mock_entity_repo.get_statistics.return_value = {
            "total_entities": 100,
            "by_type": {
                "email": 30,
                "phone": 20,
                "person": 25,
                "organization": 15,
                "date": 10,
            },
            "documents_with_entities": 15,
        }

        stats = await intelligence_service.get_entity_statistics(org_id)

        assert isinstance(stats, EntityStatistics)
        assert stats.total_entities == 100
        assert stats.by_type["email"] == 30
        assert stats.documents_with_entities == 15


class TestSearchEntities:
    """Tests for search_entities method."""

    @pytest.mark.asyncio
    async def test_search_entities(
        self,
        intelligence_service,
        org_id: str,
        mock_entity_repo,
    ):
        """Test search entities by value."""
        entity = MagicMock()
        entity.id = str(uuid4())
        entity.entity_type = EntityType.EMAIL
        entity.value = "john@acme.com"
        entity.normalized_value = None
        entity.confidence = 0.99
        entity.start_position = None
        entity.end_position = None
        entity.context = None

        mock_entity_repo.search.return_value = [entity]

        results = await intelligence_service.search_entities(org_id, "john")

        assert len(results) == 1
        assert results[0].value == "john@acme.com"

    @pytest.mark.asyncio
    async def test_search_entities_with_type_filter(
        self,
        intelligence_service,
        org_id: str,
        mock_entity_repo,
    ):
        """Test search entities with type filter."""
        mock_entity_repo.search.return_value = []

        await intelligence_service.search_entities(org_id, "john", EntityType.PERSON)

        mock_entity_repo.search.assert_called_once_with(org_id, "john", EntityType.PERSON)


class TestExportEntities:
    """Tests for export_entities method."""

    @pytest.mark.asyncio
    async def test_export_entities_json(
        self,
        intelligence_service,
        org_id: str,
        document_id: str,
        mock_entity_repo,
    ):
        """Test export entities as JSON."""
        entity = MagicMock()
        entity.id = str(uuid4())
        entity.entity_type = EntityType.EMAIL
        entity.value = "test@example.com"
        entity.to_dict.return_value = {
            "id": entity.id,
            "entity_type": "email",
            "value": "test@example.com",
        }

        mock_entity_repo.get_by_document.return_value = [entity]

        result = await intelligence_service.export_entities(document_id, org_id, ExportFormat.JSON)

        assert isinstance(result, bytes)
        import json
        data = json.loads(result.decode('utf-8'))
        assert len(data) == 1
        assert data[0]["value"] == "test@example.com"

    @pytest.mark.asyncio
    async def test_export_entities_csv(
        self,
        intelligence_service,
        org_id: str,
        document_id: str,
        mock_entity_repo,
    ):
        """Test export entities as CSV."""
        entity = MagicMock()
        entity.id = "entity-123"
        entity.entity_type = EntityType.EMAIL
        entity.value = "test@example.com"
        entity.normalized_value = "test@example.com"
        entity.confidence = 0.99

        mock_entity_repo.get_by_document.return_value = [entity]

        result = await intelligence_service.export_entities(document_id, org_id, ExportFormat.CSV)

        assert isinstance(result, bytes)
        csv_content = result.decode('utf-8')
        assert "entity_type" in csv_content
        assert "test@example.com" in csv_content


class TestClassifyDocument:
    """Tests for classify_document method."""

    @pytest.mark.asyncio
    async def test_classify_document_success(
        self,
        intelligence_service,
        org_id: str,
        user_id: str,
        document_id: str,
        mock_classification_repo,
        mock_event_bus,
        mock_document_service,
    ):
        """Test document classification success."""
        # Setup mocks
        mock_classification_repo.get_by_document.return_value = None
        mock_document_service.get_content = AsyncMock(return_value="Invoice #123 Total: $500")

        classification = MagicMock()
        classification.id = str(uuid4())
        classification.document_id = document_id
        classification.category = DocumentCategory.OTHER
        classification.confidence = 0.5
        classification.classifier_type = "auto"
        classification.reasoning = "Classification not yet implemented"

        mock_classification_repo.create.return_value = classification

        request = ClassificationRequest(document_id=document_id)
        response = await intelligence_service.classify_document(request, org_id, user_id)

        assert isinstance(response, ClassificationResponse)
        assert response.document_id == document_id
        assert response.primary_category == DocumentCategory.OTHER

        # Verify event was published
        mock_event_bus.publish_async.assert_called_once()
        event = mock_event_bus.publish_async.call_args[0][0]
        assert isinstance(event, DocumentClassified)

    @pytest.mark.asyncio
    async def test_classify_document_with_classifier(
        self,
        intelligence_service,
        org_id: str,
        user_id: str,
        document_id: str,
        mock_classification_repo,
        mock_event_bus,
        mock_document_service,
    ):
        """Test document classification with specific classifier."""
        # Setup mocks
        mock_classification_repo.get_by_document.return_value = None
        mock_document_service.get_content = AsyncMock(return_value="Invoice #123 Total: $500")

        classification = MagicMock()
        classification.id = str(uuid4())
        classification.document_id = document_id
        classification.category = DocumentCategory.OTHER
        classification.confidence = 0.5
        classification.classifier_type = "llm"
        classification.reasoning = "Classification not yet implemented"

        mock_classification_repo.create.return_value = classification

        request = ClassificationRequest(document_id=document_id, classifier="llm")
        response = await intelligence_service.classify_document(request, org_id, user_id)

        assert response.classifier_used == "llm"


class TestGetClassification:
    """Tests for get_classification method."""

    @pytest.mark.asyncio
    async def test_get_classification_success(
        self,
        intelligence_service,
        org_id: str,
        document_id: str,
        mock_classification_repo,
    ):
        """Test get classification for document."""
        classification = MagicMock()
        classification.id = str(uuid4())
        classification.document_id = document_id
        classification.category = DocumentCategory.INVOICE
        classification.confidence = 0.95
        classification.classifier_type = "llm"
        classification.reasoning = "Contains invoice number, line items, total"

        mock_classification_repo.get_by_document.return_value = classification

        response = await intelligence_service.get_classification(document_id, org_id)

        assert isinstance(response, ClassificationResponse)
        assert response.primary_category == DocumentCategory.INVOICE
        assert response.confidence == 0.95

    @pytest.mark.asyncio
    async def test_get_classification_not_found(
        self,
        intelligence_service,
        org_id: str,
        document_id: str,
        mock_classification_repo,
    ):
        """Test get classification returns None when not found."""
        mock_classification_repo.get_by_document.return_value = None

        response = await intelligence_service.get_classification(document_id, org_id)

        assert response is None


class TestExtractFormFields:
    """Tests for extract_form_fields method."""

    @pytest.mark.asyncio
    async def test_extract_form_fields_success(
        self,
        intelligence_service,
        org_id: str,
        user_id: str,
        document_id: str,
        mock_event_bus,
    ):
        """Test form field extraction success."""
        request = FormExtractionRequest(document_id=document_id)
        response = await intelligence_service.extract_form_fields(request, org_id, user_id)

        assert isinstance(response, FormExtractionResponse)
        assert response.document_id == document_id
        assert response.extraction_time_ms >= 0

        # Verify event was published
        mock_event_bus.publish_async.assert_called_once()
        event = mock_event_bus.publish_async.call_args[0][0]
        assert isinstance(event, FormFieldsExtracted)


class TestGetFormFields:
    """Tests for get_form_fields method."""

    @pytest.mark.asyncio
    async def test_get_form_fields_success(
        self,
        intelligence_service,
        org_id: str,
        document_id: str,
        mock_form_field_repo,
    ):
        """Test get form fields for document."""
        field = MagicMock()
        field.id = str(uuid4())
        field.field_name = "First Name"
        field.field_value = "John"
        field.field_type = "text"
        field.confidence = 0.98
        field.is_verified = False

        mock_form_field_repo.get_by_document.return_value = [field]

        response = await intelligence_service.get_form_fields(document_id, org_id)

        assert len(response) == 1
        assert isinstance(response[0], FormFieldResponse)
        assert response[0].field_name == "First Name"
        assert response[0].field_value == "John"

    @pytest.mark.asyncio
    async def test_get_form_fields_empty(
        self,
        intelligence_service,
        org_id: str,
        document_id: str,
        mock_form_field_repo,
    ):
        """Test get form fields returns empty list when none exist."""
        mock_form_field_repo.get_by_document.return_value = []

        response = await intelligence_service.get_form_fields(document_id, org_id)

        assert response == []


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def mock_entity_repo():
    """Mock entity repository."""
    repo = AsyncMock(spec=IEntityRepository)
    repo.create = AsyncMock()
    repo.create_batch = AsyncMock(return_value=[])
    repo.get_by_id = AsyncMock()
    repo.get_by_document = AsyncMock(return_value=[])
    repo.update = AsyncMock()
    repo.delete = AsyncMock(return_value=True)
    repo.delete_by_document = AsyncMock()
    repo.get_statistics = AsyncMock(return_value={
        "total_entities": 0,
        "by_type": {},
        "documents_with_entities": 0,
    })
    repo.search = AsyncMock(return_value=[])
    repo.count_by_document = AsyncMock(return_value=1)  # Default to 1 for tests with items
    return repo


@pytest.fixture
def mock_classification_repo():
    """Mock classification repository."""
    repo = AsyncMock(spec=IClassificationRepository)
    repo.create = AsyncMock()
    repo.get_by_document = AsyncMock()
    repo.update = AsyncMock()
    return repo


@pytest.fixture
def mock_form_field_repo():
    """Mock form field repository."""
    repo = AsyncMock(spec=IFormFieldRepository)
    repo.create = AsyncMock()
    repo.create_batch = AsyncMock(return_value=[])
    repo.get_by_document = AsyncMock(return_value=[])
    repo.get_by_id = AsyncMock()
    repo.update = AsyncMock()
    repo.delete = AsyncMock(return_value=True)
    repo.delete_by_document = AsyncMock(return_value=True)
    return repo


@pytest.fixture
def mock_form_template_repo():
    """Mock form template repository."""
    repo = AsyncMock(spec=IFormTemplateRepository)
    repo.create = AsyncMock()
    repo.get_by_id = AsyncMock()
    repo.get_all = AsyncMock(return_value=[])
    repo.update = AsyncMock()
    repo.delete = AsyncMock(return_value=True)
    return repo


@pytest.fixture
def mock_document_service():
    """Mock document service."""
    service = MagicMock()
    service.get_content = AsyncMock()
    return service


@pytest.fixture
def mock_extractor():
    """Mock entity extractor."""
    extractor = MagicMock()
    extractor.extract = AsyncMock(return_value=[])
    extractor.extractor_type = "regex"
    return extractor


@pytest.fixture
def mock_extractor_factory(mock_extractor):
    """Mock extractor factory."""
    factory = MagicMock()
    factory.get_extractor = MagicMock(return_value=mock_extractor)
    return factory


@pytest.fixture
def mock_extractor_factory_no_extractor():
    """Mock extractor factory that returns no extractor."""
    factory = MagicMock()
    factory.get_extractor = MagicMock(return_value=None)
    return factory


@pytest.fixture(autouse=True)
def patch_repositories(
    mock_entity_repo,
    mock_classification_repo,
    mock_form_field_repo,
    mock_form_template_repo,
):
    """Patch repositories to return mocks."""
    with patch("app.features.intelligence.repository.EntityRepository", return_value=mock_entity_repo), \
         patch("app.features.intelligence.repository.ClassificationRepository", return_value=mock_classification_repo), \
         patch("app.features.intelligence.repository.FormFieldRepository", return_value=mock_form_field_repo), \
         patch("app.features.intelligence.repository.FormTemplateRepository", return_value=mock_form_template_repo):
        yield


@pytest.fixture
def intelligence_service(
    mock_entity_repo,
    mock_classification_repo,
    mock_form_field_repo,
    mock_form_template_repo,
    mock_document_service,
    mock_event_bus,
    mock_extractor_factory,
    mock_llm_provider,
):
    """Create intelligence service with mocks."""
    service = IntelligenceService(
        entity_repo=mock_entity_repo,
        classification_repo=mock_classification_repo,
        form_field_repo=mock_form_field_repo,
        form_template_repo=mock_form_template_repo,
        document_service=mock_document_service,
        event_bus=mock_event_bus,
        extractor_factory=mock_extractor_factory,
        llm_provider=mock_llm_provider,
    )
    return service


@pytest.fixture
def intelligence_service_no_extractor(
    mock_entity_repo,
    mock_classification_repo,
    mock_form_field_repo,
    mock_form_template_repo,
    mock_document_service,
    mock_event_bus,
    mock_extractor_factory_no_extractor,
):
    """Create intelligence service with no extractor available."""
    service = IntelligenceService(
        entity_repo=mock_entity_repo,
        classification_repo=mock_classification_repo,
        form_field_repo=mock_form_field_repo,
        form_template_repo=mock_form_template_repo,
        document_service=mock_document_service,
        event_bus=mock_event_bus,
        extractor_factory=mock_extractor_factory_no_extractor,
    )
    return service
