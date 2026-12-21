"""
RAG API router.

Provides REST endpoints for:
- RAG queries (sync and streaming)
- Query history and details
- Feedback submission
- Prompt template management
- Configuration management
- Statistics
"""

from typing import Optional, List
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from sse_starlette.sse import EventSourceResponse
import json

from app.platform.logging import get_logger
from app.platform.config import get_settings
from fastapi import Header

# Import CurrentUser from canonical location (consolidated Feb 2026)
from app.identity.auth.current_user import CurrentUser, get_current_user
from app.business.rag.dependencies import get_rag_service

from app.business.rag.schemas import (
    RAGQueryRequest,
    RAGStreamRequest,
    RAGResponse,
    RAGStreamChunk,
    RAGQueryHistoryResponse,
    RAGQueryDetailResponse,
    PromptTemplateCreateRequest,
    PromptTemplateUpdateRequest,
    PromptTemplateResponse,
    RAGConfigUpdateRequest,
    RAGConfigResponse,
    RAGStatsResponse,
    TemplateType,
)
from app.business.rag.service import IRAGService
from app.business.rag.dependencies import get_rag_service
from app.business.rag.exceptions import (
    RAGError,
    NoRelevantContextError,
    SynthesisError,
    GuardrailBlockedError,
    TemplateNotFoundError,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/rag", tags=["rag"])


# =============================================================================
# Query Endpoints
# =============================================================================


@router.post(
    "/query",
    response_model=RAGResponse,
    summary="Execute RAG query",
    description="Execute a RAG query to get an answer with citations from your documents.",
)
async def query(
    request: RAGQueryRequest,
    current_user: CurrentUser = Depends(get_current_user),
    rag_service: IRAGService = Depends(get_rag_service),
) -> RAGResponse:
    """
    Execute a RAG query.
    """
    try:
        response = await rag_service.query(
            request=request,
            org_id=current_user.org_id,
            user_id=current_user.user_id,
        )
        return response

    except NoRelevantContextError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "error": "no_relevant_context",
                "message": str(e),
                "query": e.query,
            },
        )

    except GuardrailBlockedError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "error": "guardrail_blocked",
                "message": str(e),
                "guardrail_type": e.guardrail_type,
                "reason": e.reason,
            },
        )

    except SynthesisError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "synthesis_error",
                "message": str(e),
            },
        )

    except RAGError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": e.code,
                "message": str(e),
            },
        )


@router.post(
    "/query/stream",
    summary="Execute streaming RAG query",
    description="Execute a RAG query with Server-Sent Events streaming response.",
)
async def query_stream(
    request: RAGStreamRequest,
    current_user: CurrentUser = Depends(get_current_user),
    rag_service: IRAGService = Depends(get_rag_service),
) -> EventSourceResponse:
    """
    Execute a streaming RAG query.
    """

    async def event_generator():
        try:
            async for chunk in rag_service.query_stream(
                request=request,
                org_id=current_user.org_id,
                user_id=current_user.user_id,
            ):
                yield {
                    "event": chunk.type,
                    "data": chunk.model_dump_json(),
                }

        except Exception as e:
            logger.error("stream_error", error=str(e), exc_info=True)
            yield {
                "event": "error",
                "data": json.dumps({"error": "Query processing failed"}),
            }

    return EventSourceResponse(event_generator())


# =============================================================================
# History Endpoints
# =============================================================================


@router.get(
    "/history",
    response_model=RAGQueryHistoryResponse,
    summary="Get query history",
    description="Get paginated history of RAG queries.",
)
async def get_history(
    session_id: Optional[str] = Query(None, description="Filter by session ID"),
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Page size"),
    current_user: CurrentUser = Depends(get_current_user),
    rag_service: IRAGService = Depends(get_rag_service),
) -> RAGQueryHistoryResponse:
    """
    Get query history for the current user.
    """
    return await rag_service.get_query_history(
        org_id=current_user.org_id,
        user_id=current_user.user_id,
        session_id=session_id,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/queries/{query_id}",
    response_model=RAGQueryDetailResponse,
    summary="Get query details",
    description="Get detailed information about a specific RAG query.",
)
async def get_query_detail(
    query_id: str,
    current_user: CurrentUser = Depends(get_current_user),
    rag_service: IRAGService = Depends(get_rag_service),
) -> RAGQueryDetailResponse:
    """
    Get detailed information about a specific query.
    """
    try:
        return await rag_service.get_query_detail(
            query_id=query_id,
            org_id=current_user.org_id,
        )
    except RAGError as e:
        if e.code == "QUERY_NOT_FOUND":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Query not found",
            )
        raise


# =============================================================================
# Statistics Endpoints
# =============================================================================


@router.get(
    "/stats",
    response_model=RAGStatsResponse,
    summary="Get RAG statistics",
    description="Get usage statistics for RAG operations.",
)
async def get_stats(
    days: int = Query(30, ge=1, le=365, description="Number of days to include"),
    current_user: CurrentUser = Depends(get_current_user),
    rag_service: IRAGService = Depends(get_rag_service),
) -> RAGStatsResponse:
    """
    Get RAG usage statistics.
    """
    return await rag_service.get_stats(
        org_id=current_user.org_id,
        days=days,
    )


# =============================================================================
# Prompt Template Endpoints
# =============================================================================


@router.post(
    "/templates",
    response_model=PromptTemplateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create prompt template",
    description="Create a new custom prompt template.",
)
async def create_template(
    request: PromptTemplateCreateRequest,
    current_user: CurrentUser = Depends(get_current_user),
    rag_service: IRAGService = Depends(get_rag_service),
) -> PromptTemplateResponse:
    """
    Create a new prompt template.
    """
    return await rag_service.create_template(
        request=request,
        org_id=current_user.org_id,
    )


@router.get(
    "/templates",
    response_model=List[PromptTemplateResponse],
    summary="List prompt templates",
    description="List all prompt templates for the organization.",
)
async def list_templates(
    template_type: Optional[TemplateType] = Query(None, description="Filter by type"),
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Page size"),
    current_user: CurrentUser = Depends(get_current_user),
    rag_service: IRAGService = Depends(get_rag_service),
) -> List[PromptTemplateResponse]:
    """
    List prompt templates.
    """
    return await rag_service.list_templates(
        org_id=current_user.org_id,
        template_type=template_type.value if template_type else None,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/templates/{template_id}",
    response_model=PromptTemplateResponse,
    summary="Get prompt template",
    description="Get a specific prompt template by ID.",
)
async def get_template(
    template_id: str,
    current_user: CurrentUser = Depends(get_current_user),
    rag_service: IRAGService = Depends(get_rag_service),
) -> PromptTemplateResponse:
    """Get a prompt template by ID."""
    try:
        return await rag_service.get_template(
            template_id=template_id,
            org_id=current_user.org_id,
        )
    except TemplateNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Template not found: {template_id}",
        )


@router.patch(
    "/templates/{template_id}",
    response_model=PromptTemplateResponse,
    summary="Update prompt template",
    description="Update an existing prompt template.",
)
async def update_template(
    template_id: str,
    request: PromptTemplateUpdateRequest,
    current_user: CurrentUser = Depends(get_current_user),
    rag_service: IRAGService = Depends(get_rag_service),
) -> PromptTemplateResponse:
    """Update a prompt template."""
    try:
        return await rag_service.update_template(
            template_id=template_id,
            request=request,
            org_id=current_user.org_id,
        )
    except TemplateNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Template not found: {template_id}",
        )


@router.delete(
    "/templates/{template_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete prompt template",
    description="Delete a prompt template.",
)
async def delete_template(
    template_id: str,
    current_user: CurrentUser = Depends(get_current_user),
    rag_service: IRAGService = Depends(get_rag_service),
) -> None:
    """Delete a prompt template."""
    deleted = await rag_service.delete_template(
        template_id=template_id,
        org_id=current_user.org_id,
    )
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Template not found: {template_id}",
        )


# =============================================================================
# Configuration Endpoints
# =============================================================================


@router.get(
    "/config",
    response_model=RAGConfigResponse,
    summary="Get RAG configuration",
    description="Get RAG configuration for the organization.",
)
async def get_config(
    current_user: CurrentUser = Depends(get_current_user),
    rag_service: IRAGService = Depends(get_rag_service),
) -> RAGConfigResponse:
    """
    Get RAG configuration.
    """
    return await rag_service.get_config(org_id=current_user.org_id)


@router.patch(
    "/config",
    response_model=RAGConfigResponse,
    summary="Update RAG configuration",
    description="Update RAG configuration for the organization.",
)
async def update_config(
    request: RAGConfigUpdateRequest,
    current_user: CurrentUser = Depends(get_current_user),
    rag_service: IRAGService = Depends(get_rag_service),
) -> RAGConfigResponse:
    """
    Update RAG configuration.
    """
    return await rag_service.update_config(
        request=request,
        org_id=current_user.org_id,
    )


# =============================================================================
# Semantic Cache Endpoints
# =============================================================================


@router.get(
    "/cache/stats",
    summary="Get semantic cache statistics",
    description="Get statistics about the semantic cache including hit rate, size, and evictions.",
)
async def get_cache_stats(
    current_user: CurrentUser = Depends(get_current_user),
    rag_service: IRAGService = Depends(get_rag_service),
):
    """
    Get semantic cache statistics.

    Returns hit rate, cache size, evictions, and other metrics.
    """
    return await rag_service.get_semantic_cache_stats()


@router.delete(
    "/cache",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Clear semantic cache",
    description="Clear all entries from the semantic cache.",
)
async def clear_cache(
    current_user: CurrentUser = Depends(get_current_user),
    rag_service: IRAGService = Depends(get_rag_service),
) -> None:
    """
    Clear all cache entries (in-memory semantic cache + DB cache).

    Useful for testing or forcing fresh results.
    """
    await rag_service.clear_semantic_cache(org_id=current_user.org_id)


@router.get(
    "/cache/recent",
    summary="Get recent cached queries",
    description="Get most recently accessed queries from the semantic cache.",
)
async def get_recent_queries(
    limit: int = Query(10, ge=1, le=100, description="Number of queries to return"),
    current_user: CurrentUser = Depends(get_current_user),
    rag_service: IRAGService = Depends(get_rag_service),
):
    """
    Get recently accessed cached queries.

    Returns the most recently accessed queries with metadata.
    """
    return await rag_service.get_semantic_cache_recent_queries(limit=limit)


@router.get(
    "/cache/top",
    summary="Get top cached queries",
    description="Get most frequently accessed queries from the semantic cache.",
)
async def get_top_queries(
    limit: int = Query(10, ge=1, le=100, description="Number of queries to return"),
    current_user: CurrentUser = Depends(get_current_user),
    rag_service: IRAGService = Depends(get_rag_service),
):
    """
    Get most frequently accessed cached queries.

    Returns the top queries by access count with metadata.
    """
    return await rag_service.get_semantic_cache_top_queries(limit=limit)
