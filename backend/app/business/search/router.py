"""
FastAPI router for the Search module.

Provides REST API endpoints for search operations, history,
saved searches, and statistics.
"""

from typing import List, Optional

from fastapi import APIRouter, Query, HTTPException, status

from app.platform.logging import get_logger
from app.business.search.dependencies import (
    SearchServiceDep,
    UserContextDep,
)
from app.business.search.schemas import (
    SearchRequest,
    SearchResponse,
    SearchResult,
    SearchFilters,
    SearchFeedbackRequest,
    SimilarChunksRequest,
    SearchHistoryResponse,
    ClearHistoryRequest,
    SearchStatsResponse,
    SearchSuggestionsResponse,
    SavedSearchCreate,
    SavedSearchUpdate,
    SavedSearchResponse,
    RunSavedSearchRequest,
    SearchType,
)
from app.business.search.exceptions import (
    SearchError,
    SavedSearchNotFoundError,
    InvalidSearchQueryError,
)

logger = get_logger(__name__)

router = APIRouter(
    prefix="/api/v1/search",
    tags=["search"],
)


# ============================================================================
# Search Endpoints
# ============================================================================


@router.post(
    "",
    response_model=SearchResponse,
    summary="Execute search",
    description="Execute a search query with configurable search type, filters, and reranking.",
)
async def search(
    request: SearchRequest,
    service: SearchServiceDep,
    context: UserContextDep,
) -> SearchResponse:
    """
    Execute a search query.

    Supports semantic, BM25, and hybrid search with optional reranking.
    Results can be filtered by document IDs, collections, date range, and metadata.
    """
    try:
        return await service.search(
            request=request,
            user_id=context.user_id,
            org_id=context.org_id,
        )
    except InvalidSearchQueryError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=e.to_dict(),
        )
    except SearchError as e:
        raise HTTPException(
            status_code=e.status_code,
            detail=e.to_dict(),
        )


@router.post(
    "/semantic",
    response_model=SearchResponse,
    summary="Semantic search",
    description="Execute semantic (vector similarity) search only.",
)
async def semantic_search(
    request: SearchRequest,
    service: SearchServiceDep,
    context: UserContextDep,
) -> SearchResponse:
    """Execute semantic search only."""
    request.search_type = SearchType.SEMANTIC
    request.rerank = False

    return await service.search(
        request=request,
        user_id=context.user_id,
        org_id=context.org_id,
    )


@router.post(
    "/bm25",
    response_model=SearchResponse,
    summary="BM25 keyword search",
    description="Execute BM25 keyword search only.",
)
async def bm25_search(
    request: SearchRequest,
    service: SearchServiceDep,
    context: UserContextDep,
) -> SearchResponse:
    """Execute BM25 keyword search only."""
    request.search_type = SearchType.BM25
    request.rerank = False

    return await service.search(
        request=request,
        user_id=context.user_id,
        org_id=context.org_id,
    )


@router.post(
    "/similar",
    response_model=List[SearchResult],
    summary="Find similar chunks",
    description="Find chunks similar to a given chunk using vector similarity.",
)
async def find_similar(
    request: SimilarChunksRequest,
    service: SearchServiceDep,
    context: UserContextDep,
) -> List[SearchResult]:
    """Find chunks similar to a given chunk."""
    return await service.find_similar_chunks(
        request=request,
        org_id=context.org_id,
    )


# ============================================================================
# Feedback Endpoints
# ============================================================================


@router.post(
    "/feedback",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Submit search feedback",
    description="Submit feedback on search results (clicks, helpfulness).",
)
async def submit_feedback(
    request: SearchFeedbackRequest,
    service: SearchServiceDep,
    context: UserContextDep,
) -> None:
    """Submit feedback on search results."""
    await service.submit_feedback(
        request=request,
        user_id=context.user_id,
        org_id=context.org_id,
    )


# ============================================================================
# History Endpoints
# ============================================================================


@router.get(
    "/history",
    response_model=SearchHistoryResponse,
    summary="Get search history",
    description="Get paginated search history for the current user.",
)
async def get_history(
    service: SearchServiceDep,
    context: UserContextDep,
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    search_type: Optional[str] = Query(None, description="Filter by search type"),
) -> SearchHistoryResponse:
    """Get search history for the current user."""
    return await service.get_history(
        user_id=context.user_id,
        org_id=context.org_id,
        page=page,
        page_size=page_size,
        search_type=search_type,
    )


@router.delete(
    "/history",
    summary="Clear search history",
    description="Clear search history for the current user.",
)
async def clear_history(
    service: SearchServiceDep,
    context: UserContextDep,
) -> dict:
    """Clear search history for the current user."""
    count = await service.clear_history(
        user_id=context.user_id,
        org_id=context.org_id,
    )
    return {"deleted_count": count}


# ============================================================================
# Statistics Endpoints
# ============================================================================


@router.get(
    "/stats",
    response_model=SearchStatsResponse,
    summary="Get search statistics",
    description="Get search statistics for the organization.",
)
async def get_stats(
    service: SearchServiceDep,
    context: UserContextDep,
    days: int = Query(30, ge=1, le=365, description="Number of days to analyze"),
) -> SearchStatsResponse:
    """Get search statistics for the organization."""
    return await service.get_stats(
        org_id=context.org_id,
        days=days,
    )


# ============================================================================
# Suggestions Endpoints
# ============================================================================


@router.get(
    "/suggestions",
    response_model=SearchSuggestionsResponse,
    summary="Get search suggestions",
    description="Get search suggestions based on query prefix.",
)
async def get_suggestions(
    service: SearchServiceDep,
    context: UserContextDep,
    q: str = Query(..., min_length=1, max_length=100, description="Query prefix"),
    limit: int = Query(5, ge=1, le=10, description="Maximum suggestions"),
) -> SearchSuggestionsResponse:
    """Get search suggestions based on query prefix."""
    return await service.get_suggestions(
        query_prefix=q,
        user_id=context.user_id,
        org_id=context.org_id,
        limit=limit,
    )


# ============================================================================
# Saved Search Endpoints
# ============================================================================


@router.post(
    "/saved",
    response_model=SavedSearchResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create saved search",
    description="Create a new saved search configuration.",
)
async def create_saved_search(
    request: SavedSearchCreate,
    service: SearchServiceDep,
    context: UserContextDep,
) -> SavedSearchResponse:
    """Create a saved search."""
    return await service.create_saved_search(
        data=request,
        user_id=context.user_id,
        org_id=context.org_id,
    )


@router.get(
    "/saved",
    response_model=List[SavedSearchResponse],
    summary="List saved searches",
    description="List all saved searches for the current user.",
)
async def list_saved_searches(
    service: SearchServiceDep,
    context: UserContextDep,
) -> List[SavedSearchResponse]:
    """List saved searches for the current user."""
    return await service.list_saved_searches(
        user_id=context.user_id,
        org_id=context.org_id,
    )


@router.get(
    "/saved/{saved_search_id}",
    response_model=SavedSearchResponse,
    summary="Get saved search",
    description="Get a saved search by ID.",
)
async def get_saved_search(
    saved_search_id: str,
    service: SearchServiceDep,
    context: UserContextDep,
) -> SavedSearchResponse:
    """Get a saved search by ID."""
    try:
        return await service.get_saved_search(
            saved_search_id=saved_search_id,
            org_id=context.org_id,
        )
    except SavedSearchNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.to_dict(),
        )


@router.post(
    "/saved/{saved_search_id}/run",
    response_model=SearchResponse,
    summary="Run saved search",
    description="Execute a saved search with optional variable substitution.",
)
async def run_saved_search(
    saved_search_id: str,
    request: RunSavedSearchRequest,
    service: SearchServiceDep,
    context: UserContextDep,
) -> SearchResponse:
    """Execute a saved search."""
    try:
        return await service.run_saved_search(
            saved_search_id=saved_search_id,
            request=request,
            user_id=context.user_id,
            org_id=context.org_id,
        )
    except SavedSearchNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.to_dict(),
        )
    except InvalidSearchQueryError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=e.to_dict(),
        )


@router.patch(
    "/saved/{saved_search_id}",
    response_model=SavedSearchResponse,
    summary="Update saved search",
    description="Update a saved search configuration.",
)
async def update_saved_search(
    saved_search_id: str,
    request: SavedSearchUpdate,
    service: SearchServiceDep,
    context: UserContextDep,
) -> SavedSearchResponse:
    """Update a saved search."""
    try:
        return await service.update_saved_search(
            saved_search_id=saved_search_id,
            data=request,
            user_id=context.user_id,
            org_id=context.org_id,
        )
    except SavedSearchNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.to_dict(),
        )


@router.delete(
    "/saved/{saved_search_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete saved search",
    description="Delete a saved search.",
)
async def delete_saved_search(
    saved_search_id: str,
    service: SearchServiceDep,
    context: UserContextDep,
) -> None:
    """Delete a saved search."""
    try:
        await service.delete_saved_search(
            saved_search_id=saved_search_id,
            user_id=context.user_id,
            org_id=context.org_id,
        )
    except SavedSearchNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.to_dict(),
        )
