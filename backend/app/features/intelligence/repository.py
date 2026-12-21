"""
Repository layer for the Document Intelligence module.

Provides data access patterns for entities, classifications,
form fields, and templates.
"""

from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple, Protocol, runtime_checkable

from sqlalchemy import select, update, delete, func, desc, and_, or_
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.logging import get_logger
from app.features.intelligence.models import (
    EntityType,
    ExtractedEntity,
    DocumentCategory,
    DocumentClassification,
    FormField,
    FormTemplate,
)
from app.features.intelligence.schemas import EntityFilters

logger = get_logger(__name__)


# ============================================================================
# Entity Repository
# ============================================================================


@runtime_checkable
class IEntityRepository(Protocol):
    """Protocol for entity repository."""

    async def create(
        self,
        org_id: str,
        user_id: str,
        document_id: str,
        entity_type: EntityType,
        value: str,
        confidence: float,
        extractor_type: str,
        **kwargs,
    ) -> ExtractedEntity:
        """Create a new extracted entity."""
        ...

    async def create_batch(
        self,
        org_id: str,
        user_id: str,
        document_id: str,
        entities_data: List[Dict[str, Any]],
        extractor_type: str,
    ) -> List[ExtractedEntity]:
        """Create multiple entities in batch."""
        ...

    async def get_by_id(
        self,
        entity_id: str,
        org_id: str,
    ) -> Optional[ExtractedEntity]:
        """Get entity by ID."""
        ...

    async def get_by_document(
        self,
        document_id: str,
        org_id: str,
        filters: EntityFilters,
    ) -> List[ExtractedEntity]:
        """Get entities by document ID with filters."""
        ...

    async def get_by_type(
        self,
        org_id: str,
        entity_type: EntityType,
        limit: int = 1000,
    ) -> List[ExtractedEntity]:
        """Get entities by type across org."""
        ...

    async def update(
        self,
        entity_id: str,
        org_id: str,
        **kwargs,
    ) -> Optional[ExtractedEntity]:
        """Update an entity."""
        ...

    async def delete(
        self,
        entity_id: str,
        org_id: str,
    ) -> bool:
        """Delete an entity."""
        ...

    async def delete_by_document(
        self,
        document_id: str,
        org_id: str,
    ) -> int:
        """Delete all entities for a document."""
        ...

    async def search(
        self,
        org_id: str,
        query: str,
        entity_type: Optional[EntityType] = None,
    ) -> List[ExtractedEntity]:
        """Search entities by value."""
        ...

    async def get_statistics(
        self,
        org_id: str,
    ) -> Dict[str, Any]:
        """Get entity statistics for org."""
        ...

    async def count_by_document(
        self,
        document_id: str,
        org_id: str,
        entity_types: Optional[List[EntityType]] = None,
        min_confidence: Optional[float] = None,
        search_query: Optional[str] = None,
    ) -> int:
        """Count entities for a document with optional filters."""
        ...


class EntityRepository(IEntityRepository):
    """Repository for entity operations."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(
        self,
        org_id: str,
        user_id: str,
        document_id: str,
        entity_type: EntityType,
        value: str,
        confidence: float,
        extractor_type: str,
        normalized_value: Optional[str] = None,
        start_position: Optional[int] = None,
        end_position: Optional[int] = None,
        context: Optional[str] = None,
        extra_data: Optional[Dict[str, Any]] = None,
    ) -> ExtractedEntity:
        """Create a new extracted entity."""
        entity = ExtractedEntity(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            entity_type=entity_type.value if isinstance(entity_type, EntityType) else entity_type,
            value=value,
            normalized_value=normalized_value,
            confidence=confidence,
            start_position=start_position,
            end_position=end_position,
            context=context,
            extra_data=extra_data or {},
            extractor_type=extractor_type,
        )

        self._session.add(entity)
        await self._session.commit()
        await self._session.refresh(entity)

        logger.info(
            "entity_created",
            entity_id=entity.id,
            entity_type=entity.entity_type,
            document_id=document_id,
            org_id=org_id,
        )

        return entity

    async def create_batch(
        self,
        org_id: str,
        user_id: str,
        document_id: str,
        entities_data: List[Dict[str, Any]],
        extractor_type: str,
    ) -> List[ExtractedEntity]:
        """Create multiple entities in batch."""
        entities = []
        for data in entities_data:
            entity = ExtractedEntity(
                org_id=org_id,
                created_by_id=user_id,
                document_id=document_id,
                entity_type=data["entity_type"].value if isinstance(data["entity_type"], EntityType) else data["entity_type"],
                value=data["value"],
                normalized_value=data.get("normalized_value"),
                confidence=data["confidence"],
                start_position=data.get("start_position"),
                end_position=data.get("end_position"),
                context=data.get("context"),
                extra_data=data.get("extra_data", {}),
                extractor_type=extractor_type,
            )
            entities.append(entity)
            self._session.add(entity)

        await self._session.commit()
        for entity in entities:
            await self._session.refresh(entity)

        logger.info(
            "entities_batch_created",
            count=len(entities),
            document_id=document_id,
            org_id=org_id,
        )

        return entities

    async def get_by_id(
        self,
        entity_id: str,
        org_id: str,
    ) -> Optional[ExtractedEntity]:
        """Get entity by ID."""
        stmt = select(ExtractedEntity).where(
            and_(
                ExtractedEntity.id == entity_id,
                ExtractedEntity.org_id == org_id,
            )
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_document(
        self,
        document_id: str,
        org_id: str,
        filters: EntityFilters,
    ) -> List[ExtractedEntity]:
        """Get entities by document ID with filters."""
        conditions = [
            ExtractedEntity.document_id == document_id,
            ExtractedEntity.org_id == org_id,
        ]

        if filters.entity_types:
            type_values = [t.value if isinstance(t, EntityType) else t for t in filters.entity_types]
            conditions.append(ExtractedEntity.entity_type.in_(type_values))

        if filters.min_confidence is not None:
            conditions.append(ExtractedEntity.confidence >= filters.min_confidence)

        if filters.search_query:
            conditions.append(ExtractedEntity.value.ilike(f"%{filters.search_query}%"))

        stmt = (
            select(ExtractedEntity)
            .where(and_(*conditions))
            .order_by(desc(ExtractedEntity.confidence))
            .offset((filters.page - 1) * filters.page_size)
            .limit(filters.page_size)
        )

        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_type(
        self,
        org_id: str,
        entity_type: EntityType,
        limit: int = 1000,
    ) -> List[ExtractedEntity]:
        """Get entities by type across org."""
        type_value = entity_type.value if isinstance(entity_type, EntityType) else entity_type
        stmt = (
            select(ExtractedEntity)
            .where(
                and_(
                    ExtractedEntity.org_id == org_id,
                    ExtractedEntity.entity_type == type_value,
                )
            )
            .order_by(desc(ExtractedEntity.created_at))
            .limit(limit)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def update(
        self,
        entity_id: str,
        org_id: str,
        value: Optional[str] = None,
        normalized_value: Optional[str] = None,
        entity_type: Optional[EntityType] = None,
    ) -> Optional[ExtractedEntity]:
        """Update an entity."""
        entity = await self.get_by_id(entity_id, org_id)
        if not entity:
            return None

        if value is not None:
            entity.value = value
        if normalized_value is not None:
            entity.normalized_value = normalized_value
        if entity_type is not None:
            entity.entity_type = entity_type.value if isinstance(entity_type, EntityType) else entity_type

        await self._session.commit()
        await self._session.refresh(entity)

        logger.info(
            "entity_updated",
            entity_id=entity_id,
            org_id=org_id,
        )

        return entity

    async def delete(
        self,
        entity_id: str,
        org_id: str,
    ) -> bool:
        """Delete an entity."""
        stmt = delete(ExtractedEntity).where(
            and_(
                ExtractedEntity.id == entity_id,
                ExtractedEntity.org_id == org_id,
            )
        )
        result = await self._session.execute(stmt)
        await self._session.commit()

        if result.rowcount > 0:  # type: ignore[attr-defined]
            logger.info(
                "entity_deleted",
                entity_id=entity_id,
                org_id=org_id,
            )
            return True
        return False

    async def delete_by_document(
        self,
        document_id: str,
        org_id: str,
    ) -> int:
        """Delete all entities for a document."""
        stmt = delete(ExtractedEntity).where(
            and_(
                ExtractedEntity.document_id == document_id,
                ExtractedEntity.org_id == org_id,
            )
        )
        result = await self._session.execute(stmt)
        await self._session.commit()

        logger.info(
            "entities_deleted_for_document",
            document_id=document_id,
            count=result.rowcount,  # type: ignore[attr-defined]
            org_id=org_id,
        )

        return result.rowcount  # type: ignore[attr-defined]

    async def search(
        self,
        org_id: str,
        query: str,
        entity_type: Optional[EntityType] = None,
    ) -> List[ExtractedEntity]:
        """Search entities by value."""
        conditions = [
            ExtractedEntity.org_id == org_id,
            ExtractedEntity.value.ilike(f"%{query}%"),
        ]

        if entity_type:
            type_value = entity_type.value if isinstance(entity_type, EntityType) else entity_type
            conditions.append(ExtractedEntity.entity_type == type_value)

        stmt = (
            select(ExtractedEntity)
            .where(and_(*conditions))
            .order_by(desc(ExtractedEntity.confidence))
            .limit(100)
        )

        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_statistics(
        self,
        org_id: str,
    ) -> Dict[str, Any]:
        """Get entity statistics for org."""
        # Total count
        total_stmt = select(func.count(ExtractedEntity.id)).where(
            ExtractedEntity.org_id == org_id
        )
        total_result = await self._session.execute(total_stmt)
        total = total_result.scalar_one()

        # Count by type
        by_type_stmt = (
            select(ExtractedEntity.entity_type, func.count(ExtractedEntity.id))
            .where(ExtractedEntity.org_id == org_id)
            .group_by(ExtractedEntity.entity_type)
        )
        by_type_result = (await self._session.execute(by_type_stmt)).all()
        by_type = {row[0]: row[1] for row in by_type_result}

        # Documents with entities
        docs_stmt = select(func.count(func.distinct(ExtractedEntity.document_id))).where(
            ExtractedEntity.org_id == org_id
        )
        docs_result = await self._session.execute(docs_stmt)
        docs_with_entities = docs_result.scalar_one()

        return {
            "total_entities": total,
            "by_type": by_type,
            "documents_with_entities": docs_with_entities,
        }

    async def count_by_document(
        self,
        document_id: str,
        org_id: str,
        entity_types: Optional[List[EntityType]] = None,
        min_confidence: Optional[float] = None,
        search_query: Optional[str] = None,
    ) -> int:
        """Count entities for a document with optional filters."""
        conditions = [
            ExtractedEntity.document_id == document_id,
            ExtractedEntity.org_id == org_id,
        ]

        if entity_types:
            type_values = [t.value if isinstance(t, EntityType) else t for t in entity_types]
            conditions.append(ExtractedEntity.entity_type.in_(type_values))

        if min_confidence is not None:
            conditions.append(ExtractedEntity.confidence >= min_confidence)

        if search_query:
            conditions.append(ExtractedEntity.value.ilike(f"%{search_query}%"))

        stmt = select(func.count(ExtractedEntity.id)).where(and_(*conditions))
        result = await self._session.execute(stmt)
        return result.scalar_one()


# ============================================================================
# Classification Repository
# ============================================================================


@runtime_checkable
class IClassificationRepository(Protocol):
    """Protocol for classification repository."""

    async def create(
        self,
        org_id: str,
        user_id: str,
        document_id: str,
        category: str,
        confidence: float,
        classifier_type: str,
        **kwargs,
    ) -> DocumentClassification:
        """Create a classification."""
        ...

    async def get_by_document(
        self,
        document_id: str,
        org_id: str,
        primary_only: bool = True,
    ) -> Optional[DocumentClassification]:
        """Get classification for document."""
        ...

    async def update(
        self,
        classification_id: str,
        org_id: str,
        **kwargs,
    ) -> Optional[DocumentClassification]:
        """Update a classification."""
        ...

    async def get_history(
        self,
        document_id: str,
        org_id: str,
    ) -> List[DocumentClassification]:
        """Get classification history for document."""
        ...


class ClassificationRepository(IClassificationRepository):
    """Repository for classification operations."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(
        self,
        org_id: str,
        user_id: str,
        document_id: str,
        category: str,
        confidence: float,
        classifier_type: str,
        is_primary: bool = True,
        is_manual_override: bool = False,
        reasoning: Optional[str] = None,
    ) -> DocumentClassification:
        """Create a classification."""
        # If this is primary, unset other primary classifications for this doc
        if is_primary:
            await self._unset_primary(document_id, org_id)

        classification = DocumentClassification(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            category=category.value if isinstance(category, DocumentCategory) else category,
            confidence=confidence,
            classifier_type=classifier_type,
            is_primary=is_primary,
            is_manual_override=is_manual_override,
            reasoning=reasoning,
        )

        self._session.add(classification)
        await self._session.commit()
        await self._session.refresh(classification)

        logger.info(
            "classification_created",
            classification_id=classification.id,
            category=classification.category,
            document_id=document_id,
            org_id=org_id,
        )

        return classification

    async def _unset_primary(self, document_id: str, org_id: str) -> None:
        """Unset primary flag for existing classifications."""
        stmt = (
            update(DocumentClassification)
            .where(
                and_(
                    DocumentClassification.document_id == document_id,
                    DocumentClassification.org_id == org_id,
                    DocumentClassification.is_primary == True,
                )
            )
            .values(is_primary=False)
        )
        await self._session.execute(stmt)

    async def get_by_document(
        self,
        document_id: str,
        org_id: str,
        primary_only: bool = True,
    ) -> Optional[DocumentClassification]:
        """Get classification for document."""
        conditions = [
            DocumentClassification.document_id == document_id,
            DocumentClassification.org_id == org_id,
        ]

        if primary_only:
            conditions.append(DocumentClassification.is_primary == True)

        stmt = (
            select(DocumentClassification)
            .where(and_(*conditions))
            .order_by(desc(DocumentClassification.created_at))
            .limit(1)
        )

        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def update(
        self,
        classification_id: str,
        org_id: str,
        category: Optional[str] = None,
        confidence: Optional[float] = None,
        is_primary: Optional[bool] = None,
        is_manual_override: Optional[bool] = None,
        reasoning: Optional[str] = None,
    ) -> Optional[DocumentClassification]:
        """Update a classification."""
        stmt = select(DocumentClassification).where(
            and_(
                DocumentClassification.id == classification_id,
                DocumentClassification.org_id == org_id,
            )
        )
        result = await self._session.execute(stmt)
        classification = result.scalar_one_or_none()

        if not classification:
            return None

        if category is not None:
            classification.category = category.value if isinstance(category, DocumentCategory) else category
        if confidence is not None:
            classification.confidence = confidence
        if is_primary is not None:
            if is_primary:
                await self._unset_primary(classification.document_id, org_id)
            classification.is_primary = is_primary
        if is_manual_override is not None:
            classification.is_manual_override = is_manual_override
        if reasoning is not None:
            classification.reasoning = reasoning

        await self._session.commit()
        await self._session.refresh(classification)

        logger.info(
            "classification_updated",
            classification_id=classification_id,
            org_id=org_id,
        )

        return classification

    async def get_history(
        self,
        document_id: str,
        org_id: str,
    ) -> List[DocumentClassification]:
        """Get classification history for document."""
        stmt = (
            select(DocumentClassification)
            .where(
                and_(
                    DocumentClassification.document_id == document_id,
                    DocumentClassification.org_id == org_id,
                )
            )
            .order_by(desc(DocumentClassification.created_at))
        )

        result = await self._session.execute(stmt)
        return list(result.scalars().all())


# ============================================================================
# Form Field Repository
# ============================================================================


@runtime_checkable
class IFormFieldRepository(Protocol):
    """Protocol for form field repository."""

    async def create(
        self,
        org_id: str,
        user_id: str,
        document_id: str,
        field_name: str,
        field_value: str,
        field_type: str,
        confidence: float,
        **kwargs,
    ) -> FormField:
        """Create a form field."""
        ...

    async def create_batch(
        self,
        org_id: str,
        user_id: str,
        document_id: str,
        fields_data: List[Dict[str, Any]],
    ) -> List[FormField]:
        """Create multiple fields in batch."""
        ...

    async def get_by_document(
        self,
        document_id: str,
        org_id: str,
    ) -> List[FormField]:
        """Get fields by document."""
        ...

    async def update(
        self,
        field_id: str,
        org_id: str,
        **kwargs,
    ) -> Optional[FormField]:
        """Update a form field."""
        ...


class FormFieldRepository(IFormFieldRepository):
    """Repository for form field operations."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(
        self,
        org_id: str,
        user_id: str,
        document_id: str,
        field_name: str,
        field_value: str,
        field_type: str,
        confidence: float,
        bounding_box: Optional[Dict[str, Any]] = None,
        template_id: Optional[str] = None,
    ) -> FormField:
        """Create a form field."""
        field = FormField(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            field_name=field_name,
            field_value=field_value,
            field_type=field_type,
            confidence=confidence,
            bounding_box=bounding_box,
            template_id=template_id,
            is_verified=False,
        )

        self._session.add(field)
        await self._session.commit()
        await self._session.refresh(field)

        logger.info(
            "form_field_created",
            field_id=field.id,
            field_name=field_name,
            document_id=document_id,
            org_id=org_id,
        )

        return field

    async def create_batch(
        self,
        org_id: str,
        user_id: str,
        document_id: str,
        fields_data: List[Dict[str, Any]],
        template_id: Optional[str] = None,
    ) -> List[FormField]:
        """Create multiple fields in batch."""
        fields = []
        for data in fields_data:
            field = FormField(
                org_id=org_id,
                created_by_id=user_id,
                document_id=document_id,
                field_name=data["field_name"],
                field_value=data["field_value"],
                field_type=data["field_type"],
                confidence=data["confidence"],
                bounding_box=data.get("bounding_box"),
                template_id=template_id or data.get("template_id"),
                is_verified=False,
            )
            fields.append(field)
            self._session.add(field)

        await self._session.commit()
        for field in fields:
            await self._session.refresh(field)

        logger.info(
            "form_fields_batch_created",
            count=len(fields),
            document_id=document_id,
            org_id=org_id,
        )

        return fields

    async def get_by_id(
        self,
        field_id: str,
        org_id: str,
    ) -> Optional[FormField]:
        """Get field by ID."""
        stmt = select(FormField).where(
            and_(
                FormField.id == field_id,
                FormField.org_id == org_id,
            )
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_document(
        self,
        document_id: str,
        org_id: str,
    ) -> List[FormField]:
        """Get fields by document."""
        stmt = (
            select(FormField)
            .where(
                and_(
                    FormField.document_id == document_id,
                    FormField.org_id == org_id,
                )
            )
            .order_by(FormField.field_name)
        )

        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def update(
        self,
        field_id: str,
        org_id: str,
        field_value: Optional[str] = None,
        field_name: Optional[str] = None,
        is_verified: Optional[bool] = None,
    ) -> Optional[FormField]:
        """Update a form field."""
        field = await self.get_by_id(field_id, org_id)
        if not field:
            return None

        if field_value is not None:
            field.field_value = field_value
        if field_name is not None:
            field.field_name = field_name
        if is_verified is not None:
            field.is_verified = is_verified

        await self._session.commit()
        await self._session.refresh(field)

        logger.info(
            "form_field_updated",
            field_id=field_id,
            org_id=org_id,
        )

        return field

    async def delete_by_document(
        self,
        document_id: str,
        org_id: str,
    ) -> int:
        """Delete all fields for a document."""
        stmt = delete(FormField).where(
            and_(
                FormField.document_id == document_id,
                FormField.org_id == org_id,
            )
        )
        result = await self._session.execute(stmt)
        await self._session.commit()

        return result.rowcount  # type: ignore[attr-defined]


# ============================================================================
# Form Template Repository
# ============================================================================


@runtime_checkable
class IFormTemplateRepository(Protocol):
    """Protocol for form template repository."""

    async def create(
        self,
        org_id: str,
        user_id: str,
        name: str,
        **kwargs,
    ) -> FormTemplate:
        """Create a form template."""
        ...

    async def get_by_id(
        self,
        template_id: str,
        org_id: str,
    ) -> Optional[FormTemplate]:
        """Get template by ID."""
        ...

    async def get_by_name(
        self,
        name: str,
        org_id: str,
    ) -> Optional[FormTemplate]:
        """Get template by name."""
        ...

    async def list_templates(
        self,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[FormTemplate], int]:
        """List templates for org."""
        ...

    async def update(
        self,
        template_id: str,
        org_id: str,
        **kwargs,
    ) -> Optional[FormTemplate]:
        """Update a template."""
        ...

    async def delete(
        self,
        template_id: str,
        org_id: str,
        user_id: str,
    ) -> bool:
        """Soft delete a template."""
        ...


class FormTemplateRepository(IFormTemplateRepository):
    """Repository for form template operations."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(
        self,
        org_id: str,
        user_id: str,
        name: str,
        description: Optional[str] = None,
        expected_fields: Optional[List[Dict[str, Any]]] = None,
        category: Optional[str] = None,
        sample_document_id: Optional[str] = None,
    ) -> FormTemplate:
        """Create a form template."""
        template = FormTemplate(
            org_id=org_id,
            created_by_id=user_id,
            name=name,
            description=description,
            expected_fields=expected_fields or [],
            category=category.value if isinstance(category, DocumentCategory) else category,
            sample_document_id=sample_document_id,
        )

        self._session.add(template)
        await self._session.commit()
        await self._session.refresh(template)

        logger.info(
            "form_template_created",
            template_id=template.id,
            name=name,
            org_id=org_id,
        )

        return template

    async def get_by_id(
        self,
        template_id: str,
        org_id: str,
    ) -> Optional[FormTemplate]:
        """Get template by ID."""
        stmt = select(FormTemplate).where(
            and_(
                FormTemplate.id == template_id,
                FormTemplate.org_id == org_id,
                FormTemplate.is_deleted == False,
            )
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_name(
        self,
        name: str,
        org_id: str,
    ) -> Optional[FormTemplate]:
        """Get template by name."""
        stmt = select(FormTemplate).where(
            and_(
                FormTemplate.name == name,
                FormTemplate.org_id == org_id,
                FormTemplate.is_deleted == False,
            )
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_templates(
        self,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[FormTemplate], int]:
        """List templates for org."""
        conditions = [
            FormTemplate.org_id == org_id,
            FormTemplate.is_deleted == False,
        ]

        # Count query
        count_stmt = select(func.count(FormTemplate.id)).where(and_(*conditions))
        count_result = await self._session.execute(count_stmt)
        total = count_result.scalar_one()

        # Data query
        stmt = (
            select(FormTemplate)
            .where(and_(*conditions))
            .order_by(FormTemplate.name)
            .offset((page - 1) * page_size)
            .limit(page_size)
        )

        result = await self._session.execute(stmt)
        templates = list(result.scalars().all())
        return templates, total

    async def update(
        self,
        template_id: str,
        org_id: str,
        name: Optional[str] = None,
        description: Optional[str] = None,
        expected_fields: Optional[List[Dict[str, Any]]] = None,
        category: Optional[str] = None,
    ) -> Optional[FormTemplate]:
        """Update a template."""
        template = await self.get_by_id(template_id, org_id)
        if not template:
            return None

        if name is not None:
            template.name = name
        if description is not None:
            template.description = description
        if expected_fields is not None:
            template.expected_fields = expected_fields
        if category is not None:
            template.category = category.value if isinstance(category, DocumentCategory) else category

        template.updated_at = datetime.utcnow()
        await self._session.commit()
        await self._session.refresh(template)

        logger.info(
            "form_template_updated",
            template_id=template_id,
            org_id=org_id,
        )

        return template

    async def delete(
        self,
        template_id: str,
        org_id: str,
        user_id: str,
    ) -> bool:
        """Soft delete a template."""
        template = await self.get_by_id(template_id, org_id)
        if not template:
            return False

        template.soft_delete(user_id)
        await self._session.commit()

        logger.info(
            "form_template_deleted",
            template_id=template_id,
            org_id=org_id,
        )

        return True

    async def get_by_category(
        self,
        org_id: str,
        category: DocumentCategory,
    ) -> List[FormTemplate]:
        """Get templates by category."""
        category_value = category.value if isinstance(category, DocumentCategory) else category
        stmt = (
            select(FormTemplate)
            .where(
                and_(
                    FormTemplate.org_id == org_id,
                    FormTemplate.category == category_value,
                    FormTemplate.is_deleted == False,
                )
            )
            .order_by(FormTemplate.name)
        )

        result = await self._session.execute(stmt)
        return list(result.scalars().all())


# ============================================================================
# Clause Template Repository
# ============================================================================


@runtime_checkable
class IClauseTemplateRepository(Protocol):
    """Protocol for clause template repository."""

    async def create(
        self,
        org_id: str,
        user_id: str,
        name: str,
        category: str,
        standard_text: str,
        **kwargs,
    ) -> "ClauseTemplate":
        """Create a clause template."""
        ...

    async def create_batch(
        self,
        org_id: str,
        user_id: str,
        clauses_data: List[Dict[str, Any]],
    ) -> List["ClauseTemplate"]:
        """Create multiple clause templates in batch."""
        ...

    async def get_by_id(
        self,
        clause_id: str,
        org_id: str,
    ) -> Optional["ClauseTemplate"]:
        """Get clause by ID."""
        ...

    async def get_by_category(
        self,
        org_id: str,
        category: str,
    ) -> List["ClauseTemplate"]:
        """Get clauses by category."""
        ...

    async def get_by_industry(
        self,
        org_id: str,
        industry: str,
    ) -> List["ClauseTemplate"]:
        """Get clauses by industry."""
        ...

    async def get_all(
        self,
        org_id: str,
    ) -> List["ClauseTemplate"]:
        """Get all clauses for org."""
        ...

    async def delete(
        self,
        clause_id: str,
        org_id: str,
    ) -> bool:
        """Delete a clause."""
        ...


class ClauseTemplateRepository(IClauseTemplateRepository):
    """Repository for clause template operations."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(
        self,
        org_id: str,
        user_id: str,
        name: str,
        category: str,
        standard_text: str,
        industry: str = "universal",
        risk_level_if_deviated: str = "medium",
        guidance: Optional[str] = None,
        is_required: bool = False,
        is_system_template: bool = False,
    ) -> "ClauseTemplate":
        """Create a clause template."""
        from app.features.intelligence.models import ClauseTemplate

        clause = ClauseTemplate(
            org_id=org_id,
            created_by_id=user_id,
            name=name,
            category=category,
            standard_text=standard_text,
            industry=industry,
            risk_level_if_deviated=risk_level_if_deviated,
            guidance=guidance,
            is_required=is_required,
            is_system_template=is_system_template,
        )

        self._session.add(clause)
        await self._session.commit()
        await self._session.refresh(clause)

        logger.info(
            "clause_template_created",
            clause_id=clause.id,
            name=name,
            category=category,
            org_id=org_id,
        )

        return clause

    async def create_batch(
        self,
        org_id: Optional[str],
        user_id: Optional[str],
        clauses_data: List[Dict[str, Any]],
    ) -> List["ClauseTemplate"]:
        """Create multiple clause templates in batch.

        Args:
            org_id: Organization ID or None for global system templates
            user_id: User ID or None for system templates
            clauses_data: List of template data dicts
        """
        from app.features.intelligence.models import ClauseTemplate

        clauses = []
        for data in clauses_data:
            clause = ClauseTemplate(
                org_id=org_id,  # Can be None for global templates
                created_by_id=user_id,
                name=data["name"],
                category=data["category"],
                standard_text=data["standard_text"],
                industry=data.get("industry", "universal"),
                risk_level_if_deviated=data.get("risk_level_if_deviated", "medium"),
                guidance=data.get("guidance"),
                is_required=data.get("is_required", False),
                is_system_template=data.get("is_system_template", False),
            )
            clauses.append(clause)
            self._session.add(clause)

        await self._session.commit()
        for clause in clauses:
            await self._session.refresh(clause)

        logger.info(
            "clause_templates_batch_created",
            count=len(clauses),
            global_templates=(org_id is None),
        )

        return clauses

    async def get_by_id(
        self,
        clause_id: str,
        org_id: str,
    ) -> Optional["ClauseTemplate"]:
        """Get clause by ID."""
        from app.features.intelligence.models import ClauseTemplate

        stmt = select(ClauseTemplate).where(
            and_(
                ClauseTemplate.id == clause_id,
                ClauseTemplate.org_id == org_id,
            )
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_category(
        self,
        org_id: str,
        category: str,
    ) -> List["ClauseTemplate"]:
        """Get clauses by category."""
        from app.features.intelligence.models import ClauseTemplate

        stmt = (
            select(ClauseTemplate)
            .where(
                and_(
                    ClauseTemplate.org_id == org_id,
                    ClauseTemplate.category == category,
                )
            )
            .order_by(ClauseTemplate.name)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_industry(
        self,
        org_id: str,
        industry: str,
    ) -> List["ClauseTemplate"]:
        """Get clauses by industry."""
        from app.features.intelligence.models import ClauseTemplate

        stmt = (
            select(ClauseTemplate)
            .where(
                and_(
                    ClauseTemplate.org_id == org_id,
                    ClauseTemplate.category.in_([industry, "universal"]),
                )
            )
            .order_by(ClauseTemplate.name)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_all(
        self,
        org_id: str,
    ) -> List["ClauseTemplate"]:
        """Get all clauses: global templates (org_id IS NULL) + org-specific templates."""
        from app.features.intelligence.models import ClauseTemplate
        from sqlalchemy import or_

        stmt = (
            select(ClauseTemplate)
            .where(
                or_(
                    ClauseTemplate.org_id.is_(None),  # Global templates (IS NULL)
                    ClauseTemplate.org_id == org_id,  # Org-specific templates
                )
            )
            .order_by(ClauseTemplate.category, ClauseTemplate.name)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def delete(
        self,
        clause_id: str,
        org_id: str,
    ) -> bool:
        """Delete a clause."""
        from app.features.intelligence.models import ClauseTemplate

        stmt = delete(ClauseTemplate).where(
            and_(
                ClauseTemplate.id == clause_id,
                ClauseTemplate.org_id == org_id,
            )
        )
        result = await self._session.execute(stmt)
        await self._session.commit()

        if result.rowcount > 0:  # type: ignore[attr-defined]
            logger.info(
                "clause_template_deleted",
                clause_id=clause_id,
                org_id=org_id,
            )
            return True
        return False

    async def update_embedding_id(
        self,
        clause_id: str,
        org_id: str,
        embedding_id: str,
    ) -> bool:
        """Update the embedding ID for a clause."""
        from app.features.intelligence.models import ClauseTemplate

        stmt = (
            update(ClauseTemplate)
            .where(
                and_(
                    ClauseTemplate.id == clause_id,
                    ClauseTemplate.org_id == org_id,
                )
            )
            .values(embedding_id=embedding_id)
        )
        result = await self._session.execute(stmt)
        await self._session.commit()
        return result.rowcount > 0  # type: ignore[attr-defined]


# ============================================================================
# Contract Analysis Result Repository
# ============================================================================


@runtime_checkable
class IContractAnalysisResultRepository(Protocol):
    """Protocol for contract analysis result repository."""

    async def create(
        self,
        org_id: str,
        user_id: str,
        document_id: str,
        contract_type: str,
        summary: str,
        **kwargs,
    ) -> "ContractAnalysisResult":
        """Create a contract analysis result."""
        ...

    async def get_by_id(
        self,
        result_id: str,
        org_id: str,
    ) -> Optional["ContractAnalysisResult"]:
        """Get result by ID."""
        ...

    async def get_by_document(
        self,
        document_id: str,
        org_id: str,
    ) -> List["ContractAnalysisResult"]:
        """Get all results for a document."""
        ...

    async def get_latest_by_document(
        self,
        document_id: str,
        org_id: str,
    ) -> Optional["ContractAnalysisResult"]:
        """Get latest result for a document."""
        ...

    async def list_for_org(
        self,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List["ContractAnalysisResult"], int]:
        """List results for org with pagination."""
        ...


class ContractAnalysisResultRepository(IContractAnalysisResultRepository):
    """Repository for contract analysis result operations."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(
        self,
        org_id: str,
        user_id: str,
        document_id: str,
        contract_type: str,
        summary: str,
        parties: Optional[List[str]] = None,
        effective_date: Optional[str] = None,
        expiration_date: Optional[str] = None,
        obligations: Optional[Dict[str, Any]] = None,
        key_terms: Optional[Dict[str, Any]] = None,
        risks: Optional[Dict[str, Any]] = None,
        deviations: Optional[Dict[str, Any]] = None,
        compliance_score: Optional[float] = None,
        analysis_time_ms: int = 0,
    ) -> "ContractAnalysisResult":
        """Create a contract analysis result."""
        from app.features.intelligence.models import ContractAnalysisResult

        result = ContractAnalysisResult(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            contract_type=contract_type,
            parties=parties or [],
            effective_date=effective_date,
            expiration_date=expiration_date,
            obligations=obligations or {},
            key_terms=key_terms or {},
            risks=risks or {},
            deviations=deviations,
            compliance_score=compliance_score,
            summary=summary,
            analysis_time_ms=analysis_time_ms,
        )

        self._session.add(result)
        await self._session.commit()
        await self._session.refresh(result)

        logger.info(
            "contract_analysis_result_created",
            result_id=result.id,
            document_id=document_id,
            contract_type=contract_type,
            org_id=org_id,
        )

        return result

    async def get_by_id(
        self,
        result_id: str,
        org_id: str,
    ) -> Optional["ContractAnalysisResult"]:
        """Get result by ID."""
        from app.features.intelligence.models import ContractAnalysisResult

        stmt = select(ContractAnalysisResult).where(
            and_(
                ContractAnalysisResult.id == result_id,
                ContractAnalysisResult.org_id == org_id,
            )
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_document(
        self,
        document_id: str,
        org_id: str,
    ) -> List["ContractAnalysisResult"]:
        """Get all results for a document."""
        from app.features.intelligence.models import ContractAnalysisResult

        stmt = (
            select(ContractAnalysisResult)
            .where(
                and_(
                    ContractAnalysisResult.document_id == document_id,
                    ContractAnalysisResult.org_id == org_id,
                )
            )
            .order_by(desc(ContractAnalysisResult.created_at))
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_latest_by_document(
        self,
        document_id: str,
        org_id: str,
    ) -> Optional["ContractAnalysisResult"]:
        """Get latest result for a document."""
        from app.features.intelligence.models import ContractAnalysisResult

        stmt = (
            select(ContractAnalysisResult)
            .where(
                and_(
                    ContractAnalysisResult.document_id == document_id,
                    ContractAnalysisResult.org_id == org_id,
                )
            )
            .order_by(desc(ContractAnalysisResult.created_at))
            .limit(1)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_for_org(
        self,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List["ContractAnalysisResult"], int]:
        """List results for org with pagination."""
        from app.features.intelligence.models import ContractAnalysisResult

        # Count
        count_stmt = select(func.count(ContractAnalysisResult.id)).where(
            ContractAnalysisResult.org_id == org_id
        )
        count_result = await self._session.execute(count_stmt)
        total = count_result.scalar_one()

        # Data
        stmt = (
            select(ContractAnalysisResult)
            .where(ContractAnalysisResult.org_id == org_id)
            .order_by(desc(ContractAnalysisResult.created_at))
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        data_result = await self._session.execute(stmt)
        results = list(data_result.scalars().all())

        return results, total

