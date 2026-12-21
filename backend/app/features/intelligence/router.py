"""
FastAPI router for the Document Intelligence module.

Provides REST API endpoints for:
- Entity extraction and management
- Document classification
- Form field extraction
"""

from typing import Any, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fastapi.responses import StreamingResponse

from app.platform.logging import get_logger

from app.features.intelligence.models import EntityType, DocumentCategory
from app.features.intelligence.schemas import (
    EntityExtractionRequest,
    EntityExtractionResponse,
    EntityResponse,
    EntityFilters,
    EntityUpdate,
    EntityStatistics,
    ExportFormat,
    ExportRequest,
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
from app.features.intelligence.service import IIntelligenceService
from app.features.intelligence.dependencies import get_intelligence_service
from app.identity.auth.dependencies import get_current_user
from app.features.intelligence.exceptions import (
    EntityNotFoundError,
    EntityExtractionError,
    ExtractorNotAvailableError,
    DocumentNotFoundError,
    ClassificationError,
    FormFieldNotFoundError,
    FormTemplateNotFoundError,
)

logger = get_logger(__name__)

router = APIRouter(tags=["intelligence"])


# ============================================================================
# Entity Extraction Endpoints
# ============================================================================


@router.post(
    "/entities/extract",
    response_model=EntityExtractionResponse,
    summary="Extract entities from a document",
    description="Extract named entities (people, organizations, dates, etc.) from a document",
)
async def extract_entities(
    request: EntityExtractionRequest,
    service: IIntelligenceService = Depends(get_intelligence_service),
    current_user: Any = Depends(get_current_user),
) -> EntityExtractionResponse:
    """Extract entities from a document."""
    try:
        return await service.extract_entities(
            request=request,
            org_id=current_user.org_id,
            user_id=current_user.id,
        )
    except DocumentNotFoundError as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=404, detail="Document not found")
    except ExtractorNotAvailableError as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=400, detail="Extractor not available")
    except EntityExtractionError as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=500, detail="Entity extraction failed")
    except Exception as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=500, detail="Entity extraction failed")


@router.get(
    "/documents/{document_id}/entities",
    response_model=PaginatedEntityResponse,
    summary="Get entities for a document",
    description="Retrieve extracted entities for a specific document with optional filtering",
)
async def get_entities(
    document_id: str,
    entity_types: Optional[List[EntityType]] = Query(None, description="Filter by entity types"),
    min_confidence: Optional[float] = Query(None, ge=0.0, le=1.0, description="Minimum confidence"),
    search_query: Optional[str] = Query(None, description="Search entities by value"),
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    service: IIntelligenceService = Depends(get_intelligence_service),
    current_user: Any = Depends(get_current_user),
) -> PaginatedEntityResponse:
    """Get entities for a document."""
    filters = EntityFilters(
        entity_types=entity_types,
        min_confidence=min_confidence,
        search_query=search_query,
        page=page,
        page_size=page_size,
    )

    return await service.get_entities(
        document_id=document_id,
        org_id=current_user.org_id,
        filters=filters,
    )


@router.get(
    "/entities/statistics",
    response_model=EntityStatistics,
    summary="Get entity statistics",
    description="Get statistics about extracted entities for the organization",
)
async def get_entity_statistics(
    service: IIntelligenceService = Depends(get_intelligence_service),
    current_user: Any = Depends(get_current_user),
) -> EntityStatistics:
    """Get entity statistics."""
    return await service.get_entity_statistics(org_id=current_user.org_id)


@router.get(
    "/entities/search",
    response_model=List[EntityResponse],
    summary="Search entities",
    description="Search entities by value across all documents",
)
async def search_entities(
    query: str = Query(..., min_length=1, description="Search query"),
    entity_type: Optional[EntityType] = Query(None, description="Filter by entity type"),
    service: IIntelligenceService = Depends(get_intelligence_service),
    current_user: Any = Depends(get_current_user),
) -> List[EntityResponse]:
    """Search entities."""
    return await service.search_entities(
        org_id=current_user.org_id,
        query=query,
        entity_type=entity_type,
    )


@router.get(
    "/entities/{entity_id}",
    response_model=EntityResponse,
    summary="Get a specific entity",
    description="Retrieve details of a specific extracted entity",
)
async def get_entity(
    entity_id: str,
    service: IIntelligenceService = Depends(get_intelligence_service),
    current_user: Any = Depends(get_current_user),
) -> EntityResponse:
    """Get a specific entity."""
    try:
        return await service.get_entity(
            entity_id=entity_id,
            org_id=current_user.org_id,
        )
    except EntityNotFoundError as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=404, detail="Entity not found")


@router.patch(
    "/entities/{entity_id}",
    response_model=EntityResponse,
    summary="Update an entity",
    description="Update an extracted entity (user correction)",
)
async def update_entity(
    entity_id: str,
    update: EntityUpdate,
    service: IIntelligenceService = Depends(get_intelligence_service),
    current_user: Any = Depends(get_current_user),
) -> EntityResponse:
    """Update an entity."""
    try:
        return await service.update_entity(
            entity_id=entity_id,
            org_id=current_user.org_id,
            user_id=current_user.id,
            update=update,
        )
    except EntityNotFoundError as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=404, detail="Entity not found")


@router.delete(
    "/entities/{entity_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an entity",
    description="Delete an extracted entity",
)
async def delete_entity(
    entity_id: str,
    service: IIntelligenceService = Depends(get_intelligence_service),
    current_user: Any = Depends(get_current_user),
) -> None:
    """Delete an entity."""
    try:
        await service.delete_entity(
            entity_id=entity_id,
            org_id=current_user.org_id,
            user_id=current_user.id,
        )
    except EntityNotFoundError as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=404, detail="Entity not found")


@router.post(
    "/documents/{document_id}/entities/export",
    summary="Export entities",
    description="Export entities for a document in JSON or CSV format",
)
async def export_entities(
    document_id: str,
    request: ExportRequest,
    service: IIntelligenceService = Depends(get_intelligence_service),
    current_user: Any = Depends(get_current_user),
) -> Response:
    """Export entities for a document."""
    data = await service.export_entities(
        document_id=document_id,
        org_id=current_user.org_id,
        format=request.format,
    )

    if request.format == ExportFormat.JSON:
        return Response(
            content=data,
            media_type="application/json",
            headers={
                "Content-Disposition": f"attachment; filename=entities_{document_id}.json"
            },
        )
    else:
        return Response(
            content=data,
            media_type="text/csv",
            headers={
                "Content-Disposition": f"attachment; filename=entities_{document_id}.csv"
            },
        )


# ============================================================================
# Classification Endpoints
# ============================================================================


@router.post(
    "/documents/{document_id}/classify",
    response_model=ClassificationResponse,
    summary="Classify a document",
    description="Automatically classify a document into categories",
)
async def classify_document(
    document_id: str,
    classifier: Optional[str] = Query("auto", description="Classifier to use: llm, embedding, or auto"),
    service: IIntelligenceService = Depends(get_intelligence_service),
    current_user: Any = Depends(get_current_user),
) -> ClassificationResponse:
    """Classify a document."""
    try:
        request = ClassificationRequest(
            document_id=document_id,
            classifier=classifier,
        )
        return await service.classify_document(
            request=request,
            org_id=current_user.org_id,
            user_id=current_user.id,
        )
    except DocumentNotFoundError as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=404, detail="Document not found")
    except ClassificationError as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=500, detail="Classification failed")


@router.get(
    "/documents/{document_id}/classification",
    response_model=ClassificationResponse,
    summary="Get document classification",
    description="Get the classification for a document",
)
async def get_classification(
    document_id: str,
    service: IIntelligenceService = Depends(get_intelligence_service),
    current_user: Any = Depends(get_current_user),
) -> ClassificationResponse:
    """Get document classification."""
    result = await service.get_classification(
        document_id=document_id,
        org_id=current_user.org_id,
    )

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="No classification found for this document",
        )

    return result


# ============================================================================
# Form Recognition Endpoints
# ============================================================================


@router.post(
    "/documents/{document_id}/forms/extract",
    response_model=FormExtractionResponse,
    summary="Extract form fields",
    description="Extract key-value pairs from a form document",
)
async def extract_form_fields(
    document_id: str,
    template_id: Optional[str] = Query(None, description="Template ID to use for extraction"),
    current_user: Any = Depends(get_current_user),
) -> FormExtractionResponse:
    """Extract form fields from a document using LLM."""
    from app.platform.database.connection import get_async_db_context
    from app.platform.llm.factory import get_fast_llm_provider
    from app.business.documents.repository import DocumentChunkRepository
    from app.features.intelligence.forms import (
        FormExtractionService,
        FormExtractionRequest,
    )
    from fastapi import HTTPException

    try:
        async with get_async_db_context() as db:
            llm = get_fast_llm_provider()
            chunk_repo = DocumentChunkRepository(db)
            service = FormExtractionService(llm, chunk_repo)
            
            result = await service.extract(
                FormExtractionRequest(
                    document_id=document_id,
                    template_id=template_id,
                ),
                org_id=current_user.org_id,
            )
            
            # Convert to response model
            return FormExtractionResponse(
                document_id=result.document_id,
                fields=[
                    FormFieldResponse(
                        id=f"temp-{i}",
                        field_name=f.field_name,
                        field_value=f.field_value,
                        field_type=f.field_type,
                        confidence=f.confidence,
                    )
                    for i, f in enumerate(result.fields)
                ],
                extraction_time_ms=result.extraction_time_ms,
            )
    except ValueError as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=404, detail="Resource not found")
    except Exception as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=500, detail="Form extraction failed")



@router.get(
    "/documents/{document_id}/forms/fields",
    response_model=List[FormFieldResponse],
    summary="Get form fields",
    description="Get extracted form fields for a document",
)
async def get_form_fields(
    document_id: str,
    service: IIntelligenceService = Depends(get_intelligence_service),
    current_user: Any = Depends(get_current_user),
) -> List[FormFieldResponse]:
    """Get form fields for a document."""
    return await service.get_form_fields(
        document_id=document_id,
        org_id=current_user.org_id,
    )


# ============================================================================
# Summarization Endpoints
# ============================================================================

@router.post(
    "/summarize",
    response_model=dict,
    summary="Summarize document",
    description="Generate a summary of a document",
)
async def summarize_document(
    document_id: str = Query(..., description="Document ID to summarize"),
    summary_type: str = Query("brief", description="Type: brief, detailed, or executive"),
    current_user: Any = Depends(get_current_user),
) -> dict:
    """Summarize a document using LLM."""
    from app.platform.database.connection import get_async_db_context
    from app.platform.llm.factory import get_fast_llm_provider
    from app.business.documents.repository import DocumentChunkRepository
    from app.features.intelligence.summarization import (
        SummarizationService,
        SummarizationRequest,
    )
    from fastapi import HTTPException

    try:
        async with get_async_db_context() as db:
            llm = get_fast_llm_provider()
            chunk_repo = DocumentChunkRepository(db)
            service = SummarizationService(llm, chunk_repo)

            result = await service.summarize(
                SummarizationRequest(
                    document_id=document_id,
                    summary_type=summary_type,
                ),
                org_id=current_user.org_id,
            )
            return result.model_dump()
    except ValueError as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=404, detail="Resource not found")
    except Exception as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=500, detail="Summarization failed")


# ============================================================================
# Contract Analysis Endpoints
# ============================================================================

@router.post(
    "/analyze-contract",
    response_model=dict,
    summary="Analyze contract",
    description="Extract obligations, terms, and risks from a contract",
)
async def analyze_contract(
    document_id: str = Query(..., description="Document ID to analyze"),
    current_user: Any = Depends(get_current_user),
) -> dict:
    """Analyze a contract document."""
    from app.platform.database.connection import get_async_db_context
    from app.platform.llm.factory import get_fast_llm_provider
    from app.business.documents.repository import DocumentChunkRepository
    from app.features.intelligence.contracts import (
        ContractAnalysisService,
        ContractAnalysisRequest,
    )
    from fastapi import HTTPException

    try:
        async with get_async_db_context() as db:
            llm = get_fast_llm_provider()
            chunk_repo = DocumentChunkRepository(db)
            
            # Simple contract analysis without clause deviation checking
            # Clause Library is available as a separate reference feature
            service = ContractAnalysisService(llm, chunk_repo)
            
            result = await service.analyze(
                ContractAnalysisRequest(document_id=document_id),
                org_id=current_user.org_id,
            )
            return result.model_dump()
    except ValueError as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=404, detail="Resource not found")
    except Exception as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=500, detail="Contract analysis failed")


# ============================================================================
# Document Diff Endpoints
# ============================================================================

@router.post(
    "/compare-documents",
    response_model=dict,
    summary="Compare documents",
    description="Compare two documents and show differences",
)
async def compare_documents(
    doc1_id: str = Query(..., description="First document ID to compare"),
    doc2_id: str = Query(..., description="Second document ID to compare"),
    engine: str = Query("text", description="Engine: text, semantic, or structured"),
    context_lines: int = Query(3, ge=0, le=10, description="Context lines around changes"),
    current_user: Any = Depends(get_current_user),
) -> dict:
    """Compare two documents using diff service."""
    from app.features.diff.repository import DiffResultRepository, DiffSessionRepository
    from app.features.diff.engines import TextDiffEngine, SemanticDiffEngine, StructuredDiffEngine
    from app.features.diff.dependencies import get_document_content_provider
    from app.features.diff.service import DiffService
    from app.features.diff.schemas import DocumentDiffRequest as DiffDocRequest, DiffType, DiffOptions
    from app.platform.database.connection import get_async_db_context
    from app.platform.events import event_bus
    from fastapi import HTTPException

    try:
        async with get_async_db_context() as db:
            diff_repo = DiffResultRepository(db)
            session_repo = DiffSessionRepository(db)
            doc_provider = get_document_content_provider()

            diff_service = DiffService(
                diff_repo=diff_repo,
                session_repo=session_repo,
                document_service=doc_provider,
                event_bus=event_bus,
                text_engine=TextDiffEngine(),
                semantic_engine=SemanticDiffEngine(),
                structured_engine=StructuredDiffEngine(),
            )

            # Map engine string to DiffType enum
            diff_type_map = {
                "text": DiffType.TEXT,
                "semantic": DiffType.SEMANTIC,
                "structured": DiffType.STRUCTURED,
            }

            request = DiffDocRequest(
                original_document_id=doc1_id,
                modified_document_id=doc2_id,
                diff_type=diff_type_map.get(engine, DiffType.TEXT),
                options=DiffOptions(context_lines=context_lines),
            )

            result = await diff_service.diff_documents(
                request=request,
                org_id=current_user.org_id,
                user_id=current_user.id,
            )

            # Convert to dict response
            return {
                "doc1_id": doc1_id,
                "doc2_id": doc2_id,
                "engine_used": engine,
                "total_changes": result.statistics.total_changes if result.statistics else 0,
                "additions": result.statistics.additions if result.statistics else 0,
                "deletions": result.statistics.deletions if result.statistics else 0,
                "modifications": result.statistics.modifications if result.statistics else 0,
                "similarity_score": result.similarity_score or 0.0,
                "diff_content": result.diff_output or "",
            }
    except ValueError as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=404, detail="Resource not found")
    except Exception as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=500, detail="Document comparison failed")


# ============================================================================
# Clause Library Endpoints
# ============================================================================


from app.features.intelligence.dependencies import get_clause_library_service
from app.features.intelligence.clause_library.service import ClauseLibraryService


@router.get(
    "/clause-library",
    summary="List clause templates",
    description="Get all clause templates for the organization",
)
async def list_clauses(
    category: Optional[str] = Query(None, description="Filter by category"),
    industry: Optional[str] = Query(None, description="Filter by industry"),
    clause_service: ClauseLibraryService = Depends(get_clause_library_service),
    current_user: Any = Depends(get_current_user),
) -> dict:
    """List clauses in user's library."""
    try:
        if category:
            clauses = await clause_service.get_clauses_by_category(current_user.org_id, category)
        elif industry:
            clauses = await clause_service.get_clauses_by_industry(current_user.org_id, industry)
        else:
            clauses = await clause_service.get_all_clauses(current_user.org_id)
        
        return {
            "clauses": [c.to_dict() for c in clauses],
            "total": len(clauses),
        }
    except Exception as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to list clauses")


@router.post(
    "/clause-library/seed/{industry}",
    summary="Seed industry templates",
    description="Seed pre-built clause templates for a specific industry",
)
async def seed_industry_templates(
    industry: str,
    clause_service: ClauseLibraryService = Depends(get_clause_library_service),
    current_user: Any = Depends(get_current_user),
) -> dict:
    """Seed pre-built templates for an industry."""
    valid_industries = ["saas", "real_estate", "employment", "consulting", "universal"]
    if industry not in valid_industries:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid industry. Must be one of: {', '.join(valid_industries)}"
        )
    
    try:
        count = await clause_service.seed_industry_templates(
            org_id=current_user.org_id,
            user_id=current_user.id,
            industry=industry,
        )
        return {
            "industry": industry,
            "seeded_count": count,
            "message": f"Successfully seeded {count} clause templates for {industry}",
        }
    except Exception as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to seed templates")


@router.post(
    "/clause-library/seed-all",
    summary="Seed all industry templates",
    description="Seed pre-built clause templates for all industries",
)
async def seed_all_templates(
    clause_service: ClauseLibraryService = Depends(get_clause_library_service),
    current_user: Any = Depends(get_current_user),
) -> dict:
    """Seed templates for all industries."""
    try:
        results = await clause_service.seed_all_industries(
            org_id=current_user.org_id,
            user_id=current_user.id,
        )
        total = sum(results.values())
        return {
            "industries": results,
            "total_seeded": total,
            "message": f"Successfully seeded {total} clause templates across all industries",
        }
    except Exception as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to seed templates")


@router.delete(
    "/clause-library/{clause_id}",
    summary="Delete a clause template",
    description="Delete a specific clause template by ID",
)
async def delete_clause(
    clause_id: str,
    clause_service: ClauseLibraryService = Depends(get_clause_library_service),
    current_user: Any = Depends(get_current_user),
) -> dict:
    """Delete a clause from the library."""
    try:
        success = await clause_service.delete_clause(clause_id, current_user.org_id)
        if not success:
            raise HTTPException(status_code=404, detail="Clause not found")
        return {"deleted": True, "clause_id": clause_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to delete clause")


@router.get(
    "/contract-analyses",
    summary="List contract analysis history",
    description="Get contract analysis history for the organization",
)
async def list_contract_analyses(
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    clause_service: ClauseLibraryService = Depends(get_clause_library_service),
    current_user: Any = Depends(get_current_user),
) -> dict:
    """List contract analysis history."""
    try:
        results, total = await clause_service.get_analysis_history(
            org_id=current_user.org_id,
            page=page,
            page_size=page_size,
        )
        return {
            "results": [r.to_dict() for r in results],
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": (total + page_size - 1) // page_size,
        }
    except Exception as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to list analyses")


@router.get(
    "/contract-analyses/{result_id}",
    summary="Get contract analysis result",
    description="Get a specific contract analysis result by ID",
)
async def get_contract_analysis(
    result_id: str,
    clause_service: ClauseLibraryService = Depends(get_clause_library_service),
    current_user: Any = Depends(get_current_user),
) -> dict:
    """Get a specific analysis result."""
    try:
        result = await clause_service.get_analysis_by_id(result_id, current_user.org_id)
        if not result:
            raise HTTPException(status_code=404, detail="Analysis result not found")
        return result.to_dict()
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"intelligence_error", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to get analysis")

