"""
Tests for Document Intelligence repository layer.

Tests written BEFORE implementation following TDD.
"""

import pytest
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from sqlalchemy import select

from app.features.intelligence.models import (
    EntityType,
    ExtractedEntity,
    DocumentCategory,
    DocumentClassification,
    FormField,
    FormTemplate,
)
from app.features.intelligence.repository import (
    # Protocols
    IEntityRepository,
    IClassificationRepository,
    IFormFieldRepository,
    IFormTemplateRepository,
    # Implementations
    EntityRepository,
    ClassificationRepository,
    FormFieldRepository,
    FormTemplateRepository,
)
from app.features.intelligence.schemas import EntityFilters


@pytest.mark.asyncio
class TestEntityRepository:
    """Tests for EntityRepository."""

    async def test_create_entity(self, mock_session: AsyncMock, org_id: str, user_id: str, document_id: str):
        """Test creating a single entity."""
        repo = EntityRepository(mock_session)

        # Setup mock
        mock_session.refresh = AsyncMock(side_effect=lambda x: setattr(x, 'id', str(uuid4())))

        entity = await repo.create(
            org_id=org_id,
            user_id=user_id,
            document_id=document_id,
            entity_type=EntityType.PERSON,
            value="John Smith",
            confidence=0.95,
            extractor_type="llm",
        )

        mock_session.add.assert_called_once()
        mock_session.commit.assert_called_once()
        assert entity.entity_type == EntityType.PERSON
        assert entity.value == "John Smith"

    async def test_create_batch_entities(self, mock_session: AsyncMock, org_id: str, user_id: str, document_id: str):
        """Test creating multiple entities in batch."""
        repo = EntityRepository(mock_session)

        entities_data = [
            {"entity_type": EntityType.PERSON, "value": "John Smith", "confidence": 0.95},
            {"entity_type": EntityType.ORGANIZATION, "value": "Acme Corp", "confidence": 0.92},
            {"entity_type": EntityType.DATE, "value": "2024-01-15", "confidence": 0.98},
        ]

        entities = await repo.create_batch(
            org_id=org_id,
            user_id=user_id,
            document_id=document_id,
            entities_data=entities_data,
            extractor_type="llm",
        )

        assert len(entities) == 3
        assert mock_session.add_all.called or mock_session.add.call_count == 3
        mock_session.commit.assert_called()

    async def test_get_by_id(self, mock_session: AsyncMock, org_id: str):
        """Test getting entity by ID."""
        repo = EntityRepository(mock_session)
        entity_id = str(uuid4())

        # Setup mock result
        mock_entity = ExtractedEntity(
            id=entity_id,
            org_id=org_id,
            entity_type=EntityType.PERSON,
            value="John Smith",
            confidence=0.95,
            extractor_type="llm",
        )
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_entity
        mock_session.execute.return_value = mock_result

        result = await repo.get_by_id(entity_id, org_id)

        assert result is not None
        assert result.id == entity_id

    async def test_get_by_id_not_found(self, mock_session: AsyncMock, org_id: str):
        """Test getting non-existent entity."""
        repo = EntityRepository(mock_session)
        entity_id = str(uuid4())

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        result = await repo.get_by_id(entity_id, org_id)

        assert result is None

    async def test_get_by_document(self, mock_session: AsyncMock, org_id: str, document_id: str):
        """Test getting entities by document ID."""
        repo = EntityRepository(mock_session)

        mock_entities = [
            ExtractedEntity(entity_type=EntityType.PERSON, value="John", confidence=0.95, extractor_type="llm"),
            ExtractedEntity(entity_type=EntityType.ORGANIZATION, value="Acme", confidence=0.90, extractor_type="llm"),
        ]
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = mock_entities
        mock_session.execute.return_value = mock_result

        filters = EntityFilters()
        results = await repo.get_by_document(document_id, org_id, filters)

        assert len(results) == 2

    async def test_get_by_document_with_type_filter(self, mock_session: AsyncMock, org_id: str, document_id: str):
        """Test getting entities filtered by type."""
        repo = EntityRepository(mock_session)

        mock_entities = [
            ExtractedEntity(entity_type=EntityType.PERSON, value="John", confidence=0.95, extractor_type="llm"),
        ]
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = mock_entities
        mock_session.execute.return_value = mock_result

        filters = EntityFilters(entity_types=[EntityType.PERSON])
        results = await repo.get_by_document(document_id, org_id, filters)

        assert len(results) == 1
        assert results[0].entity_type == EntityType.PERSON

    async def test_get_by_document_with_confidence_filter(self, mock_session: AsyncMock, org_id: str, document_id: str):
        """Test getting entities filtered by minimum confidence."""
        repo = EntityRepository(mock_session)

        mock_entities = [
            ExtractedEntity(entity_type=EntityType.PERSON, value="John", confidence=0.95, extractor_type="llm"),
        ]
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = mock_entities
        mock_session.execute.return_value = mock_result

        filters = EntityFilters(min_confidence=0.8)
        results = await repo.get_by_document(document_id, org_id, filters)

        assert all(e.confidence >= 0.8 for e in results)

    async def test_get_by_type(self, mock_session: AsyncMock, org_id: str):
        """Test getting entities by type across org."""
        repo = EntityRepository(mock_session)

        mock_entities = [
            ExtractedEntity(entity_type=EntityType.PERSON, value="John", confidence=0.95, extractor_type="llm"),
            ExtractedEntity(entity_type=EntityType.PERSON, value="Jane", confidence=0.90, extractor_type="llm"),
        ]
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = mock_entities
        mock_session.execute.return_value = mock_result

        results = await repo.get_by_type(org_id, EntityType.PERSON)

        assert len(results) == 2

    async def test_update_entity(self, mock_session: AsyncMock, org_id: str):
        """Test updating an entity."""
        repo = EntityRepository(mock_session)
        entity_id = str(uuid4())

        mock_entity = ExtractedEntity(
            id=entity_id,
            org_id=org_id,
            entity_type=EntityType.PERSON,
            value="John Smith",
            confidence=0.95,
            extractor_type="llm",
        )
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_entity
        mock_session.execute.return_value = mock_result

        updated = await repo.update(entity_id, org_id, value="John A. Smith")

        assert updated is not None
        mock_session.commit.assert_called()

    async def test_delete_entity(self, mock_session: AsyncMock, org_id: str):
        """Test deleting an entity."""
        repo = EntityRepository(mock_session)
        entity_id = str(uuid4())

        mock_result = MagicMock()
        mock_result.rowcount = 1
        mock_session.execute.return_value = mock_result

        result = await repo.delete(entity_id, org_id)

        assert result is True
        mock_session.commit.assert_called()

    async def test_delete_entity_not_found(self, mock_session: AsyncMock, org_id: str):
        """Test deleting non-existent entity."""
        repo = EntityRepository(mock_session)
        entity_id = str(uuid4())

        mock_result = MagicMock()
        mock_result.rowcount = 0
        mock_session.execute.return_value = mock_result

        result = await repo.delete(entity_id, org_id)

        assert result is False

    async def test_delete_by_document(self, mock_session: AsyncMock, org_id: str, document_id: str):
        """Test deleting all entities for a document."""
        repo = EntityRepository(mock_session)

        mock_result = MagicMock()
        mock_result.rowcount = 5
        mock_session.execute.return_value = mock_result

        count = await repo.delete_by_document(document_id, org_id)

        assert count == 5
        mock_session.commit.assert_called()

    async def test_search_entities(self, mock_session: AsyncMock, org_id: str):
        """Test searching entities by value."""
        repo = EntityRepository(mock_session)

        mock_entities = [
            ExtractedEntity(entity_type=EntityType.PERSON, value="John Smith", confidence=0.95, extractor_type="llm"),
            ExtractedEntity(entity_type=EntityType.PERSON, value="John Doe", confidence=0.90, extractor_type="llm"),
        ]
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = mock_entities
        mock_session.execute.return_value = mock_result

        results = await repo.search(org_id, query="John")

        assert len(results) == 2

    async def test_get_statistics(self, mock_session: AsyncMock, org_id: str):
        """Test getting entity statistics."""
        repo = EntityRepository(mock_session)

        # Mock count query
        mock_result = MagicMock()
        mock_result.scalar_one.return_value = 100
        mock_result.all.return_value = []
        mock_session.execute.return_value = mock_result

        stats = await repo.get_statistics(org_id)

        assert stats is not None
        assert "total_entities" in stats
        assert "by_type" in stats

    async def test_org_isolation(self, mock_session: AsyncMock):
        """Test entities are isolated by org_id."""
        repo = EntityRepository(mock_session)
        org_id_1 = str(uuid4())
        org_id_2 = str(uuid4())
        entity_id = str(uuid4())

        # Entity belongs to org_id_1
        mock_entity = ExtractedEntity(
            id=entity_id,
            org_id=org_id_1,
            entity_type=EntityType.PERSON,
            value="John",
            confidence=0.95,
            extractor_type="llm",
        )

        mock_result = MagicMock()
        # Return None when querying with wrong org
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        # Query with org_id_2 should not find the entity
        result = await repo.get_by_id(entity_id, org_id_2)
        assert result is None


@pytest.mark.asyncio
class TestClassificationRepository:
    """Tests for ClassificationRepository."""

    async def test_create_classification(self, mock_session: AsyncMock, org_id: str, user_id: str, document_id: str):
        """Test creating a classification."""
        repo = ClassificationRepository(mock_session)

        classification = await repo.create(
            org_id=org_id,
            user_id=user_id,
            document_id=document_id,
            category=DocumentCategory.INVOICE,
            confidence=0.95,
            classifier_type="llm",
        )

        mock_session.add.assert_called_once()
        mock_session.commit.assert_called_once()
        assert classification.category == DocumentCategory.INVOICE

    async def test_get_by_document(self, mock_session: AsyncMock, org_id: str, document_id: str):
        """Test getting classification for document."""
        repo = ClassificationRepository(mock_session)

        mock_classification = DocumentClassification(
            document_id=document_id,
            org_id=org_id,
            category=DocumentCategory.INVOICE,
            confidence=0.95,
            classifier_type="llm",
            is_primary=True,
        )
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_classification
        mock_session.execute.return_value = mock_result

        result = await repo.get_by_document(document_id, org_id)

        assert result is not None
        assert result.category == DocumentCategory.INVOICE

    async def test_update_classification(self, mock_session: AsyncMock, org_id: str, document_id: str):
        """Test updating classification (manual override)."""
        repo = ClassificationRepository(mock_session)
        classification_id = str(uuid4())

        mock_classification = DocumentClassification(
            id=classification_id,
            document_id=document_id,
            org_id=org_id,
            category=DocumentCategory.INVOICE,
            confidence=0.95,
            classifier_type="llm",
        )
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_classification
        mock_session.execute.return_value = mock_result

        updated = await repo.update(
            classification_id,
            org_id,
            category=DocumentCategory.RECEIPT,
            is_manual_override=True,
        )

        assert updated is not None
        mock_session.commit.assert_called()

    async def test_get_history(self, mock_session: AsyncMock, org_id: str, document_id: str):
        """Test getting classification history."""
        repo = ClassificationRepository(mock_session)

        mock_classifications = [
            DocumentClassification(
                category=DocumentCategory.INVOICE,
                confidence=0.95,
                classifier_type="llm",
            ),
            DocumentClassification(
                category=DocumentCategory.RECEIPT,
                confidence=1.0,
                classifier_type="manual",
                is_manual_override=True,
            ),
        ]
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = mock_classifications
        mock_session.execute.return_value = mock_result

        history = await repo.get_history(document_id, org_id)

        assert len(history) == 2


@pytest.mark.asyncio
class TestFormFieldRepository:
    """Tests for FormFieldRepository."""

    async def test_create_field(self, mock_session: AsyncMock, org_id: str, user_id: str, document_id: str):
        """Test creating a form field."""
        repo = FormFieldRepository(mock_session)

        field = await repo.create(
            org_id=org_id,
            user_id=user_id,
            document_id=document_id,
            field_name="First Name",
            field_value="John",
            field_type="text",
            confidence=0.98,
        )

        mock_session.add.assert_called_once()
        mock_session.commit.assert_called_once()
        assert field.field_name == "First Name"

    async def test_create_batch_fields(self, mock_session: AsyncMock, org_id: str, user_id: str, document_id: str):
        """Test creating multiple fields in batch."""
        repo = FormFieldRepository(mock_session)

        fields_data = [
            {"field_name": "First Name", "field_value": "John", "field_type": "text", "confidence": 0.98},
            {"field_name": "Last Name", "field_value": "Smith", "field_type": "text", "confidence": 0.97},
        ]

        fields = await repo.create_batch(
            org_id=org_id,
            user_id=user_id,
            document_id=document_id,
            fields_data=fields_data,
        )

        assert len(fields) == 2

    async def test_get_by_document(self, mock_session: AsyncMock, org_id: str, document_id: str):
        """Test getting fields by document."""
        repo = FormFieldRepository(mock_session)

        mock_fields = [
            FormField(field_name="First Name", field_value="John", field_type="text", confidence=0.98),
            FormField(field_name="Last Name", field_value="Smith", field_type="text", confidence=0.97),
        ]
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = mock_fields
        mock_session.execute.return_value = mock_result

        results = await repo.get_by_document(document_id, org_id)

        assert len(results) == 2

    async def test_update_field(self, mock_session: AsyncMock, org_id: str):
        """Test updating a form field."""
        repo = FormFieldRepository(mock_session)
        field_id = str(uuid4())

        mock_field = FormField(
            id=field_id,
            org_id=org_id,
            field_name="First Name",
            field_value="John",
            field_type="text",
            confidence=0.98,
        )
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_field
        mock_session.execute.return_value = mock_result

        updated = await repo.update(field_id, org_id, field_value="Jonathan")

        assert updated is not None
        mock_session.commit.assert_called()

    async def test_verify_field(self, mock_session: AsyncMock, org_id: str):
        """Test marking a field as verified."""
        repo = FormFieldRepository(mock_session)
        field_id = str(uuid4())

        mock_field = FormField(
            id=field_id,
            org_id=org_id,
            field_name="First Name",
            field_value="John",
            field_type="text",
            confidence=0.98,
            is_verified=False,
        )
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_field
        mock_session.execute.return_value = mock_result

        updated = await repo.update(field_id, org_id, is_verified=True)

        assert updated is not None


@pytest.mark.asyncio
class TestFormTemplateRepository:
    """Tests for FormTemplateRepository."""

    async def test_create_template(self, mock_session: AsyncMock, org_id: str, user_id: str):
        """Test creating a form template."""
        repo = FormTemplateRepository(mock_session)

        expected_fields = [
            {"name": "Invoice Number", "field_type": "text", "required": True},
            {"name": "Total", "field_type": "number", "required": True},
        ]

        template = await repo.create(
            org_id=org_id,
            user_id=user_id,
            name="Invoice Template",
            description="Template for invoices",
            expected_fields=expected_fields,
            category=DocumentCategory.INVOICE,
        )

        mock_session.add.assert_called_once()
        mock_session.commit.assert_called_once()
        assert template.name == "Invoice Template"

    async def test_get_by_id(self, mock_session: AsyncMock, org_id: str):
        """Test getting template by ID."""
        repo = FormTemplateRepository(mock_session)
        template_id = str(uuid4())

        mock_template = FormTemplate(
            id=template_id,
            org_id=org_id,
            name="Invoice Template",
            expected_fields=[],
        )
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_template
        mock_session.execute.return_value = mock_result

        result = await repo.get_by_id(template_id, org_id)

        assert result is not None
        assert result.name == "Invoice Template"

    async def test_get_by_name(self, mock_session: AsyncMock, org_id: str):
        """Test getting template by name."""
        repo = FormTemplateRepository(mock_session)

        mock_template = FormTemplate(
            org_id=org_id,
            name="Invoice Template",
            expected_fields=[],
        )
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_template
        mock_session.execute.return_value = mock_result

        result = await repo.get_by_name("Invoice Template", org_id)

        assert result is not None

    async def test_list_templates(self, mock_session: AsyncMock, org_id: str):
        """Test listing templates."""
        repo = FormTemplateRepository(mock_session)

        mock_templates = [
            FormTemplate(name="Invoice Template", expected_fields=[]),
            FormTemplate(name="Contract Template", expected_fields=[]),
        ]
        # Mock for count
        mock_count_result = MagicMock()
        mock_count_result.scalar_one.return_value = 2
        # Mock for list
        mock_list_result = MagicMock()
        mock_list_result.scalars.return_value.all.return_value = mock_templates

        mock_session.execute.side_effect = [mock_count_result, mock_list_result]

        templates, total = await repo.list_templates(org_id)

        assert len(templates) == 2
        assert total == 2

    async def test_update_template(self, mock_session: AsyncMock, org_id: str):
        """Test updating a template."""
        repo = FormTemplateRepository(mock_session)
        template_id = str(uuid4())

        mock_template = FormTemplate(
            id=template_id,
            org_id=org_id,
            name="Invoice Template",
            expected_fields=[],
        )
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_template
        mock_session.execute.return_value = mock_result

        updated = await repo.update(template_id, org_id, name="Invoice Template v2")

        assert updated is not None
        mock_session.commit.assert_called()

    async def test_delete_template(self, mock_session: AsyncMock, org_id: str, user_id: str):
        """Test soft-deleting a template."""
        repo = FormTemplateRepository(mock_session)
        template_id = str(uuid4())

        mock_template = FormTemplate(
            id=template_id,
            org_id=org_id,
            name="Invoice Template",
            expected_fields=[],
            is_deleted=False,
        )
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_template
        mock_session.execute.return_value = mock_result

        result = await repo.delete(template_id, org_id, user_id)

        assert result is True
        mock_session.commit.assert_called()

    async def test_get_by_category(self, mock_session: AsyncMock, org_id: str):
        """Test getting templates by category."""
        repo = FormTemplateRepository(mock_session)

        mock_templates = [
            FormTemplate(name="Invoice Template 1", category=DocumentCategory.INVOICE, expected_fields=[]),
            FormTemplate(name="Invoice Template 2", category=DocumentCategory.INVOICE, expected_fields=[]),
        ]
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = mock_templates
        mock_session.execute.return_value = mock_result

        results = await repo.get_by_category(org_id, DocumentCategory.INVOICE)

        assert len(results) == 2
