"""
Dependency injection for the Intelligence module.

Provides FastAPI dependencies for:
- Intelligence service
- Repository instances
- Extractor factory
- Document content provider
"""

from typing import Optional

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.platform.database.connection import get_db
from app.platform.events import event_bus
from app.platform.llm.factory import get_default_llm_provider, get_fast_llm_provider
from app.platform.logging import get_logger

logger = get_logger(__name__)

from app.features.intelligence.repository import (
    EntityRepository,
    ClassificationRepository,
    FormFieldRepository,
    FormTemplateRepository,
    IEntityRepository,
    IClassificationRepository,
    IFormFieldRepository,
    IFormTemplateRepository,
)
from app.features.intelligence.service import IntelligenceService, IIntelligenceService
from app.features.intelligence.extractors import ExtractorFactory
from app.business.documents.models import Document, DocumentChunk



class DocumentContentProvider:
    """
    Provider for document content.

    Fetches document text content by joining all chunks.
    """

    def __init__(self, db: AsyncSession):
        self._db = db

    async def get_content(self, document_id: str, org_id: str, max_chars: Optional[int] = None) -> Optional[str]:
        """
        Get document text content by document ID.

        Returns the concatenated content of document chunks,
        limited by max_chars if provided.
        """
        # Check if document exists and belongs to org
        doc_stmt = select(Document).where(
            Document.id == document_id,
            Document.org_id == org_id,
        )
        doc_result = await self._db.execute(doc_stmt)
        doc = doc_result.scalar_one_or_none()
        if doc is None:
            return None

        # Get chunks ordered by position
        chunk_stmt = (
            select(DocumentChunk.content)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
        )

        chunk_result = await self._db.execute(chunk_stmt)
        chunks_iter = chunk_result.scalars()

        content_parts = []
        current_length = 0

        for chunk_content in chunks_iter:
            content_parts.append(chunk_content)
            current_length += len(chunk_content)

            if max_chars and current_length >= max_chars:
                break

        if not content_parts:
            return None

        # Join and truncate to exact max_chars if needed
        full_content = "\n\n".join(content_parts)
        if max_chars and len(full_content) > max_chars:
            return full_content[:max_chars]

        return full_content


def get_document_content_provider(
    db: AsyncSession = Depends(get_db),
) -> DocumentContentProvider:
    """Get document content provider instance."""
    return DocumentContentProvider(db)


def get_entity_repository(
    db: AsyncSession = Depends(get_db),
) -> IEntityRepository:
    """Get entity repository instance."""
    return EntityRepository(db)


def get_classification_repository(
    db: AsyncSession = Depends(get_db),
) -> IClassificationRepository:
    """Get classification repository instance."""
    return ClassificationRepository(db)


def get_form_field_repository(
    db: AsyncSession = Depends(get_db),
) -> IFormFieldRepository:
    """Get form field repository instance."""
    return FormFieldRepository(db)


def get_form_template_repository(
    db: AsyncSession = Depends(get_db),
) -> IFormTemplateRepository:
    """Get form template repository instance."""
    return FormTemplateRepository(db)


def get_extractor_factory() -> ExtractorFactory:
    """Get extractor factory instance. LLM disabled by default (pure NLP/NER)."""
    try:
        # Use Fast Tier for extraction tasks
        llm_provider = get_fast_llm_provider()
    except Exception as e:
        logger.warning("llm_provider_not_available", error=str(e), error_type=type(e).__name__)
        llm_provider = None
    return ExtractorFactory(llm_provider=llm_provider, enable_llm=False)


def get_llm_provider():
    """Get LLM provider instance."""
    try:
        # Use Fast Tier for general intelligence tasks
        return get_fast_llm_provider()
    except Exception as e:
        logger.warning("llm_provider_not_available_for_intelligence", error=str(e))
        return None


def get_intelligence_service(
    entity_repo: IEntityRepository = Depends(get_entity_repository),
    classification_repo: IClassificationRepository = Depends(get_classification_repository),
    form_field_repo: IFormFieldRepository = Depends(get_form_field_repository),
    form_template_repo: IFormTemplateRepository = Depends(get_form_template_repository),
    extractor_factory: ExtractorFactory = Depends(get_extractor_factory),
    document_service: DocumentContentProvider = Depends(get_document_content_provider),
) -> IIntelligenceService:
    """Get intelligence service instance."""
    llm_provider = get_llm_provider()
    return IntelligenceService(
        entity_repo=entity_repo,
        classification_repo=classification_repo,
        form_field_repo=form_field_repo,
        form_template_repo=form_template_repo,
        event_bus=event_bus,
        extractor_factory=extractor_factory,
        document_service=document_service,
        llm_provider=llm_provider,
    )


# =============================================================================
# Clause Library Dependencies
# =============================================================================


from app.features.intelligence.repository import (
    ClauseTemplateRepository,
    ContractAnalysisResultRepository,
    IClauseTemplateRepository,
    IContractAnalysisResultRepository,
)


def get_clause_template_repository(
    db: AsyncSession = Depends(get_db),
) -> IClauseTemplateRepository:
    """Get clause template repository instance."""
    return ClauseTemplateRepository(db)


def get_contract_analysis_result_repository(
    db: AsyncSession = Depends(get_db),
) -> IContractAnalysisResultRepository:
    """Get contract analysis result repository instance."""
    return ContractAnalysisResultRepository(db)


def get_clause_library_service(
    clause_repo: IClauseTemplateRepository = Depends(get_clause_template_repository),
    result_repo: IContractAnalysisResultRepository = Depends(get_contract_analysis_result_repository),
):
    """Get clause library service instance."""
    from app.features.intelligence.clause_library.service import ClauseLibraryService

    # Get optional vector store and LLM provider
    vector_store = None
    llm_provider = get_llm_provider()

    # Try to get vector store from search engine factory
    try:
        from app.business.search.engines.factory import get_search_engine_factory
        factory = get_search_engine_factory()
        if factory._vector_store:
            vector_store = factory._vector_store
    except Exception as e:
        logger.warning("vector_store_not_available_for_clause_library", error=str(e))

    return ClauseLibraryService(
        clause_repo=clause_repo,
        result_repo=result_repo,
        vector_store=vector_store,
        llm_provider=llm_provider,
    )

