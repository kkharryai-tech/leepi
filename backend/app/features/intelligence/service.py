"""
Intelligence service implementation.

The Intelligence service orchestrates:
- Entity extraction operations
- Document classification
- Form field extraction
"""

import time
from datetime import datetime
from typing import Optional, List, Dict, Any, Protocol, runtime_checkable

from app.platform.logging import get_logger
from app.platform.config import get_settings
from app.platform.events import event_bus as default_event_bus, EventBus
from app.platform.llm.protocol import Message
from app.platform.database.connection import get_async_db_context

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
    CategoryScore,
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
    EntityRepository,
    ClassificationRepository,
    FormFieldRepository,
    FormTemplateRepository,
)
from app.features.intelligence.extractors import (
    IEntityExtractor,
    ExtractorFactory,
    get_extractor,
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
    FormTemplateDeleted,
)
from app.features.intelligence.exceptions import (
    IntelligenceError,
    EntityNotFoundError,
    EntityExtractionError,
    ExtractorNotAvailableError,
    ClassificationError,
    DocumentNotFoundError,
    FormFieldNotFoundError,
    FormExtractionError,
    FormTemplateNotFoundError,
    DuplicateTemplateNameError,
)

logger = get_logger(__name__)


def get_event_bus() -> EventBus:
    """Get the default event bus instance."""
    return default_event_bus


@runtime_checkable
class IIntelligenceService(Protocol):
    """Protocol for intelligence service implementations."""

    # Entity Extraction
    async def extract_entities(
        self,
        request: EntityExtractionRequest,
        org_id: str,
        user_id: str,
    ) -> EntityExtractionResponse:
        """Extract entities from a document."""
        ...

    async def get_entities(
        self,
        document_id: str,
        org_id: str,
        filters: EntityFilters,
    ) -> PaginatedEntityResponse:
        """Get entities for a document."""
        ...

    async def update_entity(
        self,
        entity_id: str,
        org_id: str,
        user_id: str,
        update: EntityUpdate,
    ) -> EntityResponse:
        """Update an entity (user correction)."""
        ...

    async def delete_entity(
        self,
        entity_id: str,
        org_id: str,
        user_id: str,
    ) -> bool:
        """Delete an entity."""
        ...

    # Classification
    async def classify_document(
        self,
        request: ClassificationRequest,
        org_id: str,
        user_id: str,
    ) -> ClassificationResponse:
        """Classify a document."""
        ...

    async def get_classification(
        self,
        document_id: str,
        org_id: str,
    ) -> Optional[ClassificationResponse]:
        """Get classification for a document."""
        ...

    # Form Recognition
    async def extract_form_fields(
        self,
        request: FormExtractionRequest,
        org_id: str,
        user_id: str,
    ) -> FormExtractionResponse:
        """Extract form fields from a document."""
        ...

    async def get_form_fields(
        self,
        document_id: str,
        org_id: str,
    ) -> List[FormFieldResponse]:
        """Get form fields for a document."""
        ...


# Module-level cache for document content with LRU eviction (max 500 entries)
from cachetools import LRUCache
_CONTENT_CACHE: LRUCache = LRUCache(maxsize=500)


class IntelligenceService(IIntelligenceService):

    # Classification prompt for LLM
    CLASSIFICATION_PROMPT = """Classify document into ONE category:
invoice, contract, report, resume, letter, form, receipt, legal, medical, financial, technical, marketing, hr, other.

Respond ONLY with JSON:
{{
    "category": "<category>",
    "confidence": <0.0-1.0>,
    "reasoning": "<explanation>"
}}

Text:
{text}"""

    # Form extraction prompt for LLM
    FORM_EXTRACTION_PROMPT = """Extract key-value pairs from the document.
For each field: field_name, field_value, field_type (text, number, date, currency, email, phone, address, checkbox, other), confidence (0.0-1.0).

IMPORTANT: If the document does not appear to be a form or contains no clear key-value pairs, return an empty list immediately: {"fields": []}.

Respond ONLY with valid JSON:
{
    "fields": [
        {
            "field_name": "...",
            "field_value": "...",
            "field_type": "...",
            "confidence": 0.0
        }
    ]
}

Text:
{text}"""

    def __init__(
        self,
        entity_repo: IEntityRepository,
        classification_repo: IClassificationRepository,
        form_field_repo: IFormFieldRepository,
        form_template_repo: IFormTemplateRepository,
        document_service: Optional[Any] = None,
        event_bus: Optional[EventBus] = None,
        extractor_factory: Optional[ExtractorFactory] = None,
        llm_provider: Optional[Any] = None,
    ):
        """
        Initialize the intelligence service.

        Args:
            entity_repo: Repository for entity operations
            classification_repo: Repository for classification operations
            form_field_repo: Repository for form field operations
            form_template_repo: Repository for template operations
            document_service: Service for document operations
            event_bus: Event bus for domain events
            extractor_factory: Factory for entity extractors
            llm_provider: LLM provider for classification and extraction
        """
        self._entity_repo = entity_repo
        self._classification_repo = classification_repo
        self._form_field_repo = form_field_repo
        self._form_template_repo = form_template_repo
        self._document_service = document_service
        self._event_bus = event_bus or get_event_bus()
        self._extractor_factory = extractor_factory
        self._llm_provider = llm_provider

    # ========================================================================
    # Entity Extraction
    # ========================================================================

    async def extract_entities(
        self,
        request: EntityExtractionRequest,
        org_id: str,
        user_id: str,
    ) -> EntityExtractionResponse:
        """
        Extract entities from a document.

        Args:
            request: Entity extraction request
            org_id: Organization ID
            user_id: User ID

        Returns:
            Entity extraction response

        Raises:
            DocumentNotFoundError: If document not found
            ExtractorNotAvailableError: If extractor not available
            EntityExtractionError: If extraction fails
        """
        logger.info(
            "entity_extraction_started",
            document_id=request.document_id,
            org_id=org_id,
            user_id=user_id,
            extractor=request.extractor,
            force_refresh=request.force_refresh,
        )

        start_time = time.time()

        try:
            # Check for cached results if force_refresh is False
            if not request.force_refresh:
                async with get_async_db_context() as db:
                    from app.features.intelligence.repository import EntityRepository
                    entity_repo = EntityRepository(db)

                    # Apply the same filters from the request to the cache lookup
                    filters = EntityFilters(
                        entity_types=request.entity_types,
                        min_confidence=request.confidence_threshold,
                        page=1,
                        page_size=100,
                    )
                    existing_entities = await entity_repo.get_by_document(request.document_id, org_id, filters)

                    if existing_entities:
                        logger.info(
                            "entity_extraction_cached",
                            document_id=request.document_id,
                            entity_count=len(existing_entities),
                            entity_types_requested=request.entity_types,
                            min_confidence=request.confidence_threshold,
                        )

                        entity_responses = [
                            EntityResponse(
                                id=e.id,
                                entity_type=EntityType(e.entity_type) if isinstance(e.entity_type, str) else e.entity_type,
                                value=e.value,
                                normalized_value=e.normalized_value,
                                confidence=e.confidence,
                                start_position=e.start_position,
                                end_position=e.end_position,
                                context=e.context,
                            )
                            for e in existing_entities
                        ]

                        extraction_time_ms = int((time.time() - start_time) * 1000)

                        return EntityExtractionResponse(
                            document_id=request.document_id,
                            entities=entity_responses,
                            total_count=len(entity_responses),
                            extraction_time_ms=extraction_time_ms,
                            extractor_used="cached",
                        )

            # Get document content (limit to 4000 chars for entity extraction)
            document_content = await self._get_document_content(
                request.document_id,
                org_id,
                max_chars=4000,
            )

            # Get extractor
            extractor = self._get_extractor(request.extractor)
            if not extractor:
                raise ExtractorNotAvailableError(request.extractor)

            # 2. Extract entities (NLP/NER by default - NO DB session held)
            try:
                extracted_data = await extractor.extract(
                    document_content,
                    entity_types=request.entity_types,
                    include_context=request.include_context,
                    context_window=request.context_window,
                )
            except Exception as extraction_error:
                logger.warning(
                    "primary_extraction_failed_trying_regex",
                    extractor=extractor.extractor_type,
                    error=str(extraction_error),
                )
                # Fall back to regex extractor
                regex_extractor = self._extractor_factory.get_extractor("regex")
                if regex_extractor and regex_extractor.extractor_type != extractor.extractor_type:
                    extracted_data = await regex_extractor.extract(
                        document_content,
                        entity_types=request.entity_types,
                        include_context=request.include_context,
                        context_window=request.context_window,
                    )
                else:
                    extracted_data = []

            # Filter by confidence threshold
            filtered_data = [
                e for e in extracted_data
                if e.confidence >= request.confidence_threshold
            ]

            # 3. Save results (New short session)
            async with get_async_db_context() as db:
                from app.features.intelligence.repository import EntityRepository
                entity_repo = EntityRepository(db)

                # Delete existing entities for this document (re-extraction)
                await entity_repo.delete_by_document(request.document_id, org_id)

                # Save entities
                entities_data = [
                    {
                        "entity_type": e.entity_type,
                        "value": e.value,
                        "normalized_value": e.normalized_value,
                        "confidence": e.confidence,
                        "start_position": e.start_position,
                        "end_position": e.end_position,
                        "context": e.context,
                        "extra_data": e.metadata or {},
                    }
                    for e in filtered_data
                ]

                saved_entities = await entity_repo.create_batch(
                    org_id=org_id,
                    user_id=user_id,
                    document_id=request.document_id,
                    entities_data=entities_data,
                    extractor_type=extractor.extractor_type,
                )

                # Map to response objects while session is active to avoid detached instance errors
                entity_responses = [
                    EntityResponse(
                        id=e.id,
                        entity_type=EntityType(e.entity_type) if isinstance(e.entity_type, str) else e.entity_type,
                        value=e.value,
                        normalized_value=e.normalized_value,
                        confidence=e.confidence,
                        start_position=e.start_position,
                        end_position=e.end_position,
                        context=e.context,
                    )
                    for e in saved_entities
                ]

                # Capture data for event and logging
                captured_entity_count = len(saved_entities)
                captured_entity_types = list(set(e.entity_type for e in saved_entities))

            extraction_time_ms = int((time.time() - start_time) * 1000)

            # Emit event
            await self._event_bus.publish_async(
                EntitiesExtracted(
                    org_id=org_id,
                    user_id=user_id,
                    document_id=request.document_id,
                    entity_count=captured_entity_count,
                    entity_types=[t if isinstance(t, str) else t.value for t in captured_entity_types],
                    extractor_used=extractor.extractor_type,
                    extraction_time_ms=extraction_time_ms,
                )
            )

            logger.info(
                "entity_extraction_completed",
                document_id=request.document_id,
                entity_count=captured_entity_count,
                extraction_time_ms=extraction_time_ms,
            )

            return EntityExtractionResponse(
                document_id=request.document_id,
                entities=entity_responses,
                total_count=captured_entity_count,
                extraction_time_ms=extraction_time_ms,
                extractor_used=extractor.extractor_type,
            )

        except (DocumentNotFoundError, ExtractorNotAvailableError):
            raise
        except Exception as e:
            # Emit failure event (protected so it can't mask the original error)
            try:
                await self._event_bus.publish_async(
                    ExtractionFailed(
                        org_id=org_id,
                        user_id=user_id,
                        document_id=request.document_id,
                        error=str(e),
                        extractor=request.extractor,
                    )
                )
            except Exception:
                logger.warning("failed_to_publish_extraction_failed_event",
                               document_id=request.document_id, error=str(e))
            raise EntityExtractionError(request.document_id, str(e))

    async def get_entities(
        self,
        document_id: str,
        org_id: str,
        filters: EntityFilters,
    ) -> PaginatedEntityResponse:
        """
        Get entities for a document with filtering and pagination.

        Args:
            document_id: Document ID
            org_id: Organization ID
            filters: Entity filters

        Returns:
            Paginated entity response
        """
        entities = await self._entity_repo.get_by_document(document_id, org_id, filters)

        entity_responses = [
            EntityResponse(
                id=e.id,
                entity_type=EntityType(e.entity_type) if isinstance(e.entity_type, str) else e.entity_type,
                value=e.value,
                normalized_value=e.normalized_value,
                confidence=e.confidence,
                start_position=e.start_position,
                end_position=e.end_position,
                context=e.context,
            )
            for e in entities
        ]

        # Get total count using repository's count method
        total = await self._entity_repo.count_by_document(
            document_id,
            org_id,
            entity_types=filters.entity_types,
            min_confidence=filters.min_confidence,
            search_query=filters.search_query,
        )

        return PaginatedEntityResponse(
            items=entity_responses,
            total=total,
            page=filters.page,
            page_size=filters.page_size,
        )

    async def get_entity(
        self,
        entity_id: str,
        org_id: str,
    ) -> EntityResponse:
        """
        Get a single entity by ID.

        Args:
            entity_id: Entity ID
            org_id: Organization ID

        Returns:
            Entity response

        Raises:
            EntityNotFoundError: If entity not found
        """
        entity = await self._entity_repo.get_by_id(entity_id, org_id)
        if not entity:
            raise EntityNotFoundError(entity_id)

        return EntityResponse(
            id=entity.id,
            entity_type=EntityType(entity.entity_type) if isinstance(entity.entity_type, str) else entity.entity_type,
            value=entity.value,
            normalized_value=entity.normalized_value,
            confidence=entity.confidence,
            start_position=entity.start_position,
            end_position=entity.end_position,
            context=entity.context,
        )

    async def update_entity(
        self,
        entity_id: str,
        org_id: str,
        user_id: str,
        update: EntityUpdate,
    ) -> EntityResponse:
        """
        Update an entity (user correction).

        Args:
            entity_id: Entity ID
            org_id: Organization ID
            user_id: User ID
            update: Update data

        Returns:
            Updated entity response

        Raises:
            EntityNotFoundError: If entity not found
        """
        # Get existing entity for old value
        existing = await self._entity_repo.get_by_id(entity_id, org_id)
        if not existing:
            raise EntityNotFoundError(entity_id)

        old_value = existing.value

        # Update
        updated = await self._entity_repo.update(
            entity_id,
            org_id,
            value=update.value,
            normalized_value=update.normalized_value,
            entity_type=update.entity_type,
        )

        if not updated:
            raise EntityNotFoundError(entity_id)

        # Emit event
        await self._event_bus.publish_async(
            EntityUpdated(
                org_id=org_id,
                user_id=user_id,
                entity_id=entity_id,
                document_id=existing.document_id,
                old_value=old_value,
                new_value=update.value or old_value,
                entity_type=updated.entity_type,
            )
        )

        logger.info(
            "entity_updated",
            entity_id=entity_id,
            org_id=org_id,
        )

        return EntityResponse(
            id=updated.id,
            entity_type=EntityType(updated.entity_type) if isinstance(updated.entity_type, str) else updated.entity_type,
            value=updated.value,
            normalized_value=updated.normalized_value,
            confidence=updated.confidence,
            start_position=updated.start_position,
            end_position=updated.end_position,
            context=updated.context,
        )

    async def delete_entity(
        self,
        entity_id: str,
        org_id: str,
        user_id: str,
    ) -> bool:
        """
        Delete an entity.

        Args:
            entity_id: Entity ID
            org_id: Organization ID
            user_id: User ID

        Returns:
            True if deleted

        Raises:
            EntityNotFoundError: If entity not found
        """
        # Get entity for event data
        entity = await self._entity_repo.get_by_id(entity_id, org_id)
        if not entity:
            raise EntityNotFoundError(entity_id)

        # Delete
        result = await self._entity_repo.delete(entity_id, org_id)

        if result:
            # Emit event
            await self._event_bus.publish_async(
                EntityDeleted(
                    org_id=org_id,
                    user_id=user_id,
                    entity_id=entity_id,
                    document_id=entity.document_id,
                    entity_type=entity.entity_type,
                    value=entity.value,
                )
            )

            logger.info(
                "entity_deleted",
                entity_id=entity_id,
                org_id=org_id,
            )

        return result

    async def get_entity_statistics(
        self,
        org_id: str,
    ) -> EntityStatistics:
        """
        Get entity statistics for organization.

        Args:
            org_id: Organization ID

        Returns:
            Entity statistics
        """
        stats = await self._entity_repo.get_statistics(org_id)

        return EntityStatistics(
            total_entities=stats["total_entities"],
            by_type=stats["by_type"],
            documents_with_entities=stats["documents_with_entities"],
        )

    async def search_entities(
        self,
        org_id: str,
        query: str,
        entity_type: Optional[EntityType] = None,
    ) -> List[EntityResponse]:
        """
        Search entities by value.

        Args:
            org_id: Organization ID
            query: Search query
            entity_type: Optional type filter

        Returns:
            Matching entities
        """
        entities = await self._entity_repo.search(org_id, query, entity_type)

        return [
            EntityResponse(
                id=e.id,
                entity_type=EntityType(e.entity_type) if isinstance(e.entity_type, str) else e.entity_type,
                value=e.value,
                normalized_value=e.normalized_value,
                confidence=e.confidence,
                start_position=e.start_position,
                end_position=e.end_position,
                context=e.context,
            )
            for e in entities
        ]

    async def export_entities(
        self,
        document_id: str,
        org_id: str,
        format: ExportFormat,
    ) -> bytes:
        """
        Export entities for a document.

        Args:
            document_id: Document ID
            org_id: Organization ID
            format: Export format

        Returns:
            Exported data as bytes
        """
        # Use pagination to get all entities in batches
        all_entities = []
        page = 1
        page_size = 100
        while True:
            filters = EntityFilters(page=page, page_size=page_size)
            batch = await self._entity_repo.get_by_document(document_id, org_id, filters)
            if not batch:
                break
            all_entities.extend(batch)
            if len(batch) < page_size:
                break
            page += 1
        entities = all_entities

        if format == ExportFormat.JSON:
            import json
            data = [e.to_dict() for e in entities]
            return json.dumps(data, indent=2).encode('utf-8')

        elif format == ExportFormat.CSV:
            import csv
            import io
            output = io.StringIO()
            writer = csv.writer(output)
            writer.writerow(['id', 'entity_type', 'value', 'normalized_value', 'confidence'])
            for e in entities:
                writer.writerow([
                    e.id,
                    e.entity_type,
                    e.value,
                    e.normalized_value,
                    e.confidence,
                ])
            return output.getvalue().encode('utf-8')

        else:
            raise ValueError(f"Unsupported format: {format}")

    # ========================================================================
    # Classification
    # ========================================================================

    async def classify_document(
        self,
        request: ClassificationRequest,
        org_id: str,
        user_id: str,
    ) -> ClassificationResponse:
        """
        Classify a document using LLM.

        Args:
            request: Classification request
            org_id: Organization ID
            user_id: User ID

        Returns:
            Classification response
        """
        logger.info(
            "classification_started",
            document_id=request.document_id,
            org_id=org_id,
            classifier=request.classifier,
            force_refresh=request.force_refresh,
        )

        # Check for cached results if force_refresh is False
        if not request.force_refresh:
            async with get_async_db_context() as db:
                from app.features.intelligence.repository import ClassificationRepository
                classification_repo = ClassificationRepository(db)
                existing = await classification_repo.get_by_document(request.document_id, org_id)
                
                if existing:
                    logger.info(
                        "classification_cached",
                        document_id=request.document_id,
                        category=existing.category,
                    )
                    
                    return ClassificationResponse(
                        document_id=request.document_id,
                        primary_category=DocumentCategory(existing.category),
                        confidence=existing.confidence,
                        all_categories=[
                            CategoryScore(
                                category=DocumentCategory(existing.category),
                                confidence=existing.confidence,
                            )
                        ],
                        classifier_used="cached",
                        reasoning=existing.reasoning,
                    )

        # Get document content (limit to 2000 chars for classification)
        document_content = await self._get_document_content(
            request.document_id,
            org_id,
            max_chars=2000,
        )

        # FastFit fast-path removed — classification runs on celery-worker only.
        # DB cache (lines above) returns Celery's pre-computed result for 99%+ of calls.
        # force_refresh falls through to enrichment → keyword → LLM chain below.
        settings = get_settings()

        # --- Enrichment-based classification (uses NER metadata from chunks) ---
        # Scores categories using entity types from the enrichment pipeline.
        # If the enrichment score is above threshold, we skip keyword+LLM entirely.
        enrichment_handled = False
        if getattr(settings, 'ENABLE_ENRICHMENT_CLASSIFICATION', True):
            try:
                from app.features.intelligence.extractors.enrichment_classifier import (
                    EnrichmentClassifier,
                )
                from app.business.documents.repository import DocumentChunkRepository

                async with get_async_db_context() as enrich_db:
                    chunk_repo = DocumentChunkRepository(enrich_db)
                    chunks, _ = await chunk_repo.get_by_document(
                        document_id=request.document_id,
                        org_id=org_id,
                        page=1,
                        page_size=100,
                    )

                if chunks:
                    chunks_metadata = [
                        c.metadata_json for c in chunks
                        if c.metadata_json and isinstance(c.metadata_json, dict)
                    ]
                    if chunks_metadata:
                        enrichment_clf = EnrichmentClassifier(
                            min_confidence=getattr(
                                settings, 'ENRICHMENT_CLASSIFIER_MIN_CONFIDENCE', 0.35
                            ),
                            min_entity_count=getattr(
                                settings, 'ENRICHMENT_CLASSIFIER_MIN_ENTITIES', 3
                            ),
                        )
                        aggregated = EnrichmentClassifier.aggregate_chunk_metadata(
                            chunks_metadata
                        )
                        enrich_result = enrichment_clf.classify(aggregated)
                        if enrich_result is not None:
                            category = enrich_result.category
                            confidence = enrich_result.confidence
                            reasoning = enrich_result.reasoning
                            enrichment_handled = True
                            logger.info(
                                f"enrichment_classification_used "
                                f"doc_id={request.document_id} "
                                f"category={enrich_result.category.value} "
                                f"confidence={enrich_result.confidence:.2f} "
                                f"entity_count={aggregated.get('total_entity_count', 0)}"
                            )
                        else:
                            logger.info(
                                f"enrichment_classification_insufficient "
                                f"doc_id={request.document_id} "
                                f"entity_count={aggregated.get('total_entity_count', 0)} "
                                f"falling_back_to_keyword_llm=true"
                            )
            except Exception as e:
                logger.warning(
                    f"enrichment_classification_failed "
                    f"doc_id={request.document_id} error={e}"
                )
        # --- END Enrichment-based classification ---

        # Keyword + LLM classification chain (runs when enrichment is
        # disabled, unavailable, or returned low confidence)
        if not enrichment_handled:
            # Fast-path: Keyword-based classification
            category = DocumentCategory.OTHER
            confidence = 0.5
            reasoning = "Could not classify document"

            content_lower = document_content.lower()

            # Simple keyword mapping (covers 6 of 15 categories)
            keywords = {
                DocumentCategory.INVOICE: ["invoice", "bill to", "amount due", "purchase order", "tax invoice"],
                DocumentCategory.CONTRACT: ["agreement", "contract", "terms and conditions", "hereby agree", "signatory"],
                DocumentCategory.RESUME: ["resume", "curriculum vitae", "education", "experience", "skills", "work history"],
                DocumentCategory.RECEIPT: ["receipt", "total", "change", "cashier", "terminal id"],
                DocumentCategory.LEGAL: ["legal", "court", "plaintiff", "defendant", "judgment", "lawsuit"],
                DocumentCategory.MEDICAL: ["medical", "patient", "diagnosis", "prescription", "doctor", "hospital"],
            }

            for cat, kw_list in keywords.items():
                if any(kw in content_lower for kw in kw_list):
                    category = cat
                    confidence = 0.8
                    reasoning = f"Classified as {cat.value} via keyword matching"
                    break

            # Use LLM for classification if fast-path didn't find a strong match or if we want to refine
            if category == DocumentCategory.OTHER and self._llm_provider:
                try:
                    # Prepare prompt with document content
                    prompt = self.CLASSIFICATION_PROMPT.format(text=document_content)

                    # Call LLM with Message object
                    llm_response = await self._llm_provider.generate([Message.user(prompt)])
                    response = llm_response.content

                    # Parse response
                    classification_result = self._parse_classification_response(response)
                    if classification_result:
                        category = classification_result["category"]
                        confidence = classification_result["confidence"]
                        reasoning = classification_result["reasoning"]

                    logger.info(
                        "classification_llm_result",
                        category=category,
                        confidence=confidence,
                    )

                except Exception as e:
                    logger.error(
                        "classification_llm_failed",
                        error=str(e),
                    )
                    reasoning = f"LLM classification failed: {str(e)}"
            else:
                reasoning = "LLM provider not configured"

        # Save classification (New short session)
        try:
            # Ensure category is a valid DocumentCategory
            if not isinstance(category, DocumentCategory):
                try:
                    category = DocumentCategory(category)
                except ValueError:
                    logger.warning(f"Invalid category '{category}' returned by LLM, falling back to OTHER")
                    category = DocumentCategory.OTHER

            async with get_async_db_context() as db:
                from app.features.intelligence.repository import ClassificationRepository
                classification_repo = ClassificationRepository(db)

                classification = await classification_repo.create(
                    org_id=org_id,
                    user_id=user_id,
                    document_id=request.document_id,
                    category=category,
                    confidence=confidence,
                    classifier_type=(
                        "enrichment" if enrichment_handled
                        else (request.classifier or "llm")
                    ),
                    reasoning=reasoning,
                )
                
                # Capture data while session is active to avoid detached instance errors
                captured_category = DocumentCategory(classification.category)
                captured_confidence = classification.confidence
                captured_classifier = classification.classifier_type

            await self._event_bus.publish_async(
                DocumentClassified(
                    org_id=org_id,
                    user_id=user_id,
                    document_id=request.document_id,
                    category=captured_category,
                    confidence=captured_confidence,
                    classifier_used=captured_classifier,
                )
            )

            return ClassificationResponse(
                document_id=request.document_id,
                primary_category=captured_category,
                confidence=captured_confidence,
                all_categories=[
                    CategoryScore(
                        category=captured_category,
                        confidence=captured_confidence,
                    )
                ],
                classifier_used=captured_classifier,
                reasoning=reasoning,
            )
        except Exception as e:
            logger.error(
                "classification_save_failed",
                document_id=request.document_id,
                error=str(e),
            )
            raise ClassificationError(request.document_id, f"Failed to save classification: {str(e)}")

    def _parse_classification_response(self, response: str) -> Optional[Dict[str, Any]]:
        """Parse LLM classification response."""
        import json

        try:
            # Try to extract JSON from response
            json_str = response.strip()

            # Handle markdown code blocks
            if "```json" in response:
                start = response.find("```json") + 7
                end = response.find("```", start)
                if end > start:
                    json_str = response[start:end].strip()
            elif "```" in response:
                start = response.find("```") + 3
                end = response.find("```", start)
                if end > start:
                    json_str = response[start:end].strip()
            else:
                # Find JSON object
                start = response.find("{")
                end = response.rfind("}") + 1
                if start >= 0 and end > start:
                    json_str = response[start:end]
                else:
                    # If no JSON object found, check if the response itself is a category name
                    category_str = response.strip().lower().strip('"').strip("'")
                    valid_categories = {c.value for c in DocumentCategory}
                    if category_str in valid_categories:
                        return {
                            "category": DocumentCategory(category_str),
                            "confidence": 0.9,
                            "reasoning": "Classified by LLM (plain text response)",
                        }

            data = json.loads(json_str)

            # Validate and extract
            category_str = str(data.get("category", "other")).lower().strip()

            # Map to DocumentCategory enum
            category_mapping = {c.value: c for c in DocumentCategory}
            # Add common variations
            category_mapping.update({
                "cv": DocumentCategory.RESUME,
                "application": DocumentCategory.FORM,
                "bill": DocumentCategory.INVOICE,
                "agreement": DocumentCategory.CONTRACT,
            })

            category = category_mapping.get(category_str, DocumentCategory.OTHER)
            confidence = float(data.get("confidence", 0.5))
            confidence = max(0.0, min(1.0, confidence))  # Clamp to [0, 1]
            reasoning = data.get("reasoning", "Classified by LLM")

            return {
                "category": category,
                "confidence": confidence,
                "reasoning": reasoning,
            }

        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.warning("Failed to parse classification response", error=str(e), response=response[:200])
            
            # Fallback: check if any category name is in the response
            response_lower = response.lower()
            for cat in DocumentCategory:
                if cat.value in response_lower:
                    return {
                        "category": cat,
                        "confidence": 0.6,
                        "reasoning": f"Inferred category '{cat.value}' from LLM response text",
                    }
            
            return None

    async def get_classification(
        self,
        document_id: str,
        org_id: str,
    ) -> Optional[ClassificationResponse]:
        """
        Get classification for a document.

        Args:
            document_id: Document ID
            org_id: Organization ID

        Returns:
            Classification response or None
        """
        classification = await self._classification_repo.get_by_document(
            document_id,
            org_id,
        )

        if not classification:
            return None

        return ClassificationResponse(
            document_id=document_id,
            primary_category=DocumentCategory(classification.category),
            confidence=classification.confidence,
            all_categories=[
                CategoryScore(
                    category=DocumentCategory(classification.category),
                    confidence=classification.confidence,
                )
            ],
            classifier_used=classification.classifier_type,
            reasoning=classification.reasoning,
        )

    # ========================================================================
    # Form Recognition
    # ========================================================================

    async def extract_form_fields(
        self,
        request: FormExtractionRequest,
        org_id: str,
        user_id: str,
    ) -> FormExtractionResponse:
        """
        Extract form fields from a document using LLM.

        Args:
            request: Form extraction request
            org_id: Organization ID
            user_id: User ID

        Returns:
            Form extraction response
        """
        logger.info(
            "form_extraction_started",
            document_id=request.document_id,
            org_id=org_id,
            parser=request.parser,
            force_refresh=request.force_refresh,
        )

        start_time = time.time()

        # Check for cached results if force_refresh is False
        if not request.force_refresh:
            async with get_async_db_context() as db:
                from app.features.intelligence.repository import FormFieldRepository
                form_field_repo = FormFieldRepository(db)
                existing_fields = await form_field_repo.get_by_document(request.document_id, org_id)
                
                if existing_fields:
                    logger.info(
                        "form_extraction_cached",
                        document_id=request.document_id,
                        field_count=len(existing_fields),
                    )
                    
                    field_responses = [
                        FormFieldResponse(
                            id=f.id,
                            field_name=f.field_name,
                            field_value=f.field_value,
                            field_type=f.field_type,
                            confidence=f.confidence,
                        )
                        for f in existing_fields
                    ]
                    
                    extraction_time_ms = int((time.time() - start_time) * 1000)
                    
                    return FormExtractionResponse(
                        document_id=request.document_id,
                        fields=field_responses,
                        extraction_time_ms=extraction_time_ms,
                    )

        # Get document content (limit to 4000 chars for faster form extraction)
        document_content = await self._get_document_content(
            request.document_id,
            org_id,
            max_chars=4000,
        )

        # Delete existing fields for this document (re-extraction) - short session
        async with get_async_db_context() as db:
            from app.features.intelligence.repository import FormFieldRepository
            form_field_repo = FormFieldRepository(db)
            await form_field_repo.delete_by_document(request.document_id, org_id)

        # Load template if specified — uses expected_fields to guide extraction
        template = None
        if request.template_id:
            template = await self._form_template_repo.get_by_id(
                request.template_id, org_id
            )
            if template:
                logger.info(f"form_extraction_using_template template_id={request.template_id} name={template.name}")

        extracted_fields = []

        if self._llm_provider:
            try:
                # 2. Prepare prompt — template-guided if available, generic otherwise
                if template and template.expected_fields:
                    prompt = self._build_template_guided_prompt(
                        document_content, template.expected_fields
                    )
                else:
                    prompt = self.FORM_EXTRACTION_PROMPT.format(text=document_content)

                # 3. Call LLM with Message object (Long-running - NO DB session held)
                llm_response = await self._llm_provider.generate([Message.user(prompt)])
                response = llm_response.content

                # 4. Parse response
                fields_data = self._parse_form_extraction_response(response)

                # 5. Save results (New short session)
                async with get_async_db_context() as db:
                    form_field_repo = FormFieldRepository(db)
                    for field_data in fields_data:
                        field = await form_field_repo.create(
                            org_id=org_id,
                            user_id=user_id,
                            document_id=request.document_id,
                            field_name=field_data["field_name"],
                            field_value=field_data["field_value"],
                            field_type=field_data["field_type"],
                            confidence=field_data["confidence"],
                            template_id=request.template_id,
                        )
                        # Map to response object while session is active
                        extracted_fields.append(
                            FormFieldResponse(
                                id=field.id,
                                field_name=field.field_name,
                                field_value=field.field_value,
                                field_type=field.field_type,
                                confidence=field.confidence,
                            )
                        )

                logger.info(
                    "form_extraction_llm_result",
                    field_count=len(extracted_fields),
                )

            except Exception as e:
                logger.error(
                    "form_extraction_llm_failed",
                    error=str(e),
                )

        extraction_time_ms = int((time.time() - start_time) * 1000)

        await self._event_bus.publish_async(
            FormFieldsExtracted(
                org_id=org_id,
                user_id=user_id,
                document_id=request.document_id,
                field_count=len(extracted_fields),
                extraction_time_ms=extraction_time_ms,
            )
        )

        # Build response
        return FormExtractionResponse(
            document_id=request.document_id,
            fields=extracted_fields,
            extraction_time_ms=extraction_time_ms,
        )

    def _parse_form_extraction_response(self, response: str) -> List[Dict[str, Any]]:
        """Parse LLM form extraction response."""
        import json

        try:
            # Try to extract JSON from response
            json_str = response

            # Handle markdown code blocks
            if "```json" in response:
                start = response.find("```json") + 7
                end = response.find("```", start)
                if end > start:
                    json_str = response[start:end].strip()
            elif "```" in response:
                start = response.find("```") + 3
                end = response.find("```", start)
                if end > start:
                    json_str = response[start:end].strip()
            else:
                # Find JSON object
                start = response.find("{")
                end = response.rfind("}") + 1
                if start >= 0 and end > start:
                    json_str = response[start:end]

            data = json.loads(json_str)
            fields_list = data.get("fields", [])

            valid_fields = []
            valid_types = {"text", "number", "date", "currency", "email", "phone", "address", "checkbox", "other"}

            for item in fields_list:
                if not isinstance(item, dict):
                    continue

                field_name = str(item.get("field_name", "")).strip()
                field_value = str(item.get("field_value", "")).strip()
                field_type = str(item.get("field_type", "text")).lower()
                confidence = float(item.get("confidence", 0.5))

                if not field_name or not field_value:
                    continue

                # Validate field type
                if field_type not in valid_types:
                    field_type = "text"

                # Clamp confidence
                confidence = max(0.0, min(1.0, confidence))

                valid_fields.append({
                    "field_name": field_name,
                    "field_value": field_value,
                    "field_type": field_type,
                    "confidence": confidence,
                })

            return valid_fields

        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.warning("Failed to parse form extraction response", error=str(e))
            return []

    def _build_template_guided_prompt(
        self, document_content: str, expected_fields: list
    ) -> str:
        """Build extraction prompt guided by FormTemplate expected_fields.

        Uses the template's field definitions (name, type, required, validation)
        to produce a targeted extraction prompt instead of the generic one.

        Args:
            document_content: Truncated document text.
            expected_fields: List of ExpectedField dicts from FormTemplate.

        Returns:
            LLM prompt string with field-specific instructions.
        """
        field_lines = []
        for f in expected_fields:
            name = f.get("name", "") if isinstance(f, dict) else getattr(f, "name", "")
            ftype = f.get("field_type", "text") if isinstance(f, dict) else getattr(f, "field_type", "text")
            required = f.get("required", False) if isinstance(f, dict) else getattr(f, "required", False)
            req_label = " (REQUIRED)" if required else " (optional)"
            field_lines.append(f'  - "{name}" (type: {ftype}){req_label}')

        fields_block = "\n".join(field_lines)
        return (
            "Extract the following specific fields from the document.\n"
            "For each field, provide: field_name, field_value, field_type, confidence (0.0-1.0).\n\n"
            f"Expected fields:\n{fields_block}\n\n"
            "IMPORTANT:\n"
            "- Extract ONLY the listed fields. If a field is not found, omit it.\n"
            "- For REQUIRED fields, try harder to find a value. If truly absent, include it with confidence=0.0.\n"
            "- Return valid JSON only.\n\n"
            'Respond ONLY with valid JSON:\n'
            '{\n'
            '    "fields": [\n'
            '        {\n'
            '            "field_name": "...",\n'
            '            "field_value": "...",\n'
            '            "field_type": "...",\n'
            '            "confidence": 0.0\n'
            '        }\n'
            '    ]\n'
            '}\n\n'
            f"Text:\n{document_content}"
        )

    async def get_form_fields(
        self,
        document_id: str,
        org_id: str,
    ) -> List[FormFieldResponse]:
        """
        Get form fields for a document.

        Args:
            document_id: Document ID
            org_id: Organization ID

        Returns:
            List of form field responses
        """
        fields = await self._form_field_repo.get_by_document(document_id, org_id)

        return [
            FormFieldResponse(
                id=f.id,
                field_name=f.field_name,
                field_value=f.field_value,
                field_type=f.field_type,
                confidence=f.confidence,
                is_verified=f.is_verified,
            )
            for f in fields
        ]

    # ========================================================================
    # Helper Methods
    # ========================================================================

    async def _get_document_content(
        self,
        document_id: str,
        org_id: str,
        max_chars: Optional[int] = None,
    ) -> str:
        """Get document content for processing, with caching."""
        cache_key = (document_id, org_id)
        
        # If we have it in cache and it's long enough, use it
        if cache_key in _CONTENT_CACHE:
            cached_content = _CONTENT_CACHE[cache_key]
            if max_chars is None or len(cached_content) >= max_chars:
                return cached_content[:max_chars] if max_chars else cached_content

        if self._document_service is None:
            # For testing, return placeholder
            raise DocumentNotFoundError(document_id)

        content = await self._document_service.get_content(document_id, org_id, max_chars=max_chars)
        if content is None:
            raise DocumentNotFoundError(document_id)

        # Update cache if we fetched more or if it's the first time
        if cache_key not in _CONTENT_CACHE or (max_chars is None and len(content) > len(_CONTENT_CACHE[cache_key])):
            _CONTENT_CACHE[cache_key] = content

        return content

    def _get_extractor(self, extractor_type: str) -> Optional[IEntityExtractor]:
        """Get an extractor by type."""
        if self._extractor_factory:
            return self._extractor_factory.get_extractor(extractor_type)
        return get_extractor(extractor_type)
