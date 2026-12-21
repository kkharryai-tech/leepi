"""
FastAPI router for the Diff module.

Provides REST API endpoints for diff operations:
- Text diff (line/character level)
- Semantic diff (embedding-based)
- Structured diff (JSON/XML)
- Document and version comparisons
- Diff history management
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.platform.logging import get_logger
from app.identity.auth.dependencies import get_current_user, CurrentUser
from app.features.diff.schemas import (
    DiffType,
    TextDiffRequest,
    TextDiffResponse,
    SemanticDiffRequest,
    SemanticDiffResponse,
    StructuredDiffRequest,
    StructuredDiffResponse,
    DocumentDiffRequest,
    DocumentDiffResponse,
    VersionDiffRequest,
    VersionDiffResponse,
    DiffHistoryResponse,
)
from app.features.diff.service import DiffService, IDiffService
from app.features.diff.exceptions import (
    DiffError,
    DiffNotFoundError,
    DocumentNotFoundError,
    VersionNotFoundError,
    BinaryContentError,
    InvalidContentError,
)
from app.features.diff.dependencies import get_diff_service

logger = get_logger(__name__)

router = APIRouter(prefix="/diff", tags=["diff"])


# ============================================================================
# Auth helper
# ============================================================================


def get_org_context_from_user(current_user) -> dict:
    """Extract organization context from authenticated user."""
    return {"org_id": current_user.org_id, "user_id": current_user.id}


# ============================================================================
# Text Diff Endpoints
# ============================================================================


@router.post(
    "/text",
    response_model=TextDiffResponse,
    status_code=status.HTTP_200_OK,
    summary="Create text diff",
    description="Compare two text strings and return the differences.",
)
async def create_text_diff(
    request: TextDiffRequest,
    current_user: CurrentUser,
    service: IDiffService = Depends(get_diff_service),
) -> TextDiffResponse:
    """
    Create a text diff between two strings.

    Supports:
    - Line-level diff
    - Character-level diff (with option)
    - Multiple output formats (unified, side-by-side, HTML)
    - Whitespace/case normalization
    """
    try:
        return await service.diff_text(
            request=request,
            org_id=current_user.org_id,
            user_id=current_user.id,
        )
    except BinaryContentError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": e.code, "message": e.message},
        )
    except DiffError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": e.code, "message": e.message},
        )


# ============================================================================
# Semantic Diff Endpoints
# ============================================================================


@router.post(
    "/semantic",
    response_model=SemanticDiffResponse,
    status_code=status.HTTP_200_OK,
    summary="Create semantic diff",
    description="Compare two texts semantically using embeddings.",
)
async def create_semantic_diff(
    request: SemanticDiffRequest,
    current_user: CurrentUser,
    service: IDiffService = Depends(get_diff_service),
) -> SemanticDiffResponse:
    """
    Create a semantic diff between two texts.

    Uses embedding-based comparison to detect meaning changes,
    not just text changes.
    """
    try:
        return await service.diff_semantic(
            request=request,
            org_id=current_user.org_id,
            user_id=current_user.id,
        )
    except DiffError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": e.code, "message": e.message},
        )


# ============================================================================
# Structured Diff Endpoints
# ============================================================================


@router.post(
    "/structured",
    response_model=StructuredDiffResponse,
    status_code=status.HTTP_200_OK,
    summary="Create structured diff",
    description="Compare structured content (JSON/XML).",
)
async def create_structured_diff(
    request: StructuredDiffRequest,
    current_user: CurrentUser,
    service: IDiffService = Depends(get_diff_service),
) -> StructuredDiffResponse:
    """
    Create a structured diff between JSON or XML content.

    Identifies changes at the path/element level.
    """
    try:
        return await service.diff_structured(
            original=request.original,
            modified=request.modified,
            content_type=request.content_type,
            org_id=current_user.org_id,
            user_id=current_user.id,
        )
    except InvalidContentError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": e.code, "message": e.message},
        )
    except DiffError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": e.code, "message": e.message},
        )


# ============================================================================
# Document Diff Endpoints
# ============================================================================


@router.get(
    "/documents/{original_id}/{modified_id}",
    response_model=DocumentDiffResponse,
    status_code=status.HTTP_200_OK,
    summary="Compare two documents",
    description="Get the diff between two documents.",
)
async def diff_documents(
    original_id: str,
    modified_id: str,
    current_user: CurrentUser,
    diff_type: DiffType = Query(DiffType.TEXT, description="Type of diff"),
    service: IDiffService = Depends(get_diff_service),
) -> DocumentDiffResponse:
    """
    Compare two documents by ID.

    Supports text and semantic diff types.
    """
    try:
        request = DocumentDiffRequest(
            original_document_id=original_id,
            modified_document_id=modified_id,
            diff_type=diff_type,
        )
        return await service.diff_documents(
            request=request,
            org_id=current_user.org_id,
            user_id=current_user.id,
        )
    except DocumentNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": e.code, "message": e.message},
        )
    except DiffError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": e.code, "message": e.message},
        )


# ============================================================================
# Version Diff Endpoints
# ============================================================================


@router.get(
    "/versions/{document_id}/{version_1}/{version_2}",
    response_model=VersionDiffResponse,
    status_code=status.HTTP_200_OK,
    summary="Compare document versions",
    description="Get the diff between two versions of a document.",
)
async def diff_versions(
    document_id: str,
    version_1: int,
    version_2: int,
    current_user: CurrentUser,
    diff_type: DiffType = Query(DiffType.TEXT, description="Type of diff"),
    service: IDiffService = Depends(get_diff_service),
) -> VersionDiffResponse:
    """
    Compare two versions of a document.

    Returns the differences between version_1 and version_2.
    """
    try:
        request = VersionDiffRequest(
            document_id=document_id,
            version_1=version_1,
            version_2=version_2,
            diff_type=diff_type,
        )
        return await service.diff_versions(
            request=request,
            org_id=current_user.org_id,
            user_id=current_user.id,
        )
    except VersionNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": e.code, "message": e.message},
        )
    except DocumentNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": e.code, "message": e.message},
        )
    except DiffError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": e.code, "message": e.message},
        )


# ============================================================================
# History Endpoints
# ============================================================================


@router.get(
    "/history",
    response_model=DiffHistoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Get diff history",
    description="Get the user's diff history.",
)
async def get_history(
    current_user: CurrentUser,
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    diff_type: Optional[str] = Query(None, description="Filter by diff type"),
    service: IDiffService = Depends(get_diff_service),
) -> DiffHistoryResponse:
    """
    Get the user's diff history.

    Returns paginated list of past diff operations.
    """
    return await service.get_history(
        org_id=current_user.org_id,
        user_id=current_user.id,
        page=page,
        page_size=page_size,
        diff_type=diff_type,
    )


@router.delete(
    "/history",
    status_code=status.HTTP_200_OK,
    summary="Clear diff history",
    description="Clear all diff history for the current user.",
)
async def clear_history(
    current_user: CurrentUser,
    service: IDiffService = Depends(get_diff_service),
) -> dict:
    """
    Clear the user's diff history.

    Returns the number of deleted items.
    """
    deleted_count = await service.clear_history(
        org_id=current_user.org_id,
        user_id=current_user.id,
    )
    return {"deleted_count": deleted_count}


# ============================================================================
# Get Single Diff Endpoint
# ============================================================================


@router.get(
    "/{diff_id}",
    status_code=status.HTTP_200_OK,
    summary="Get diff by ID",
    description="Get a specific diff result by ID.",
)
async def get_diff(
    diff_id: str,
    current_user: CurrentUser,
    service: IDiffService = Depends(get_diff_service),
):
    """
    Get a specific diff result by ID.

    Returns the full diff result including output and statistics.
    """
    try:
        result = await service.get_diff(
            diff_id=diff_id,
            org_id=current_user.org_id,
        )
        return {
            "id": result.id,
            "diff_type": result.diff_type,
            "source_type": result.source_type,
            "diff_output": result.diff_output,
            "additions": result.additions,
            "deletions": result.deletions,
            "modifications": result.modifications,
            "similarity_score": result.similarity_score,
            "created_at": result.created_at.isoformat() if result.created_at else None,
        }
    except DiffNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": e.code, "message": e.message},
        )
