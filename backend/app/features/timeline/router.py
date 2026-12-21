"""
FastAPI router for the timeline module.

Provides REST API endpoints for:
- Document versions
- Snapshots
- Timeline entries
- Version comparison
"""

from typing import Optional, List

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.features.timeline.service import TimelineService
from app.features.timeline.schemas import (
    CreateSnapshotRequest,
    RestoreVersionRequest,
    CompareVersionsRequest,
    UpdateSnapshotRequest,
    DocumentVersionResponse,
    DocumentVersionDetailResponse,
    DocumentSnapshotResponse,
    TimelineEntryResponse,
    TimelineResponse,
    VersionListResponse,
    SnapshotListResponse,
    VersionComparisonResponse,
    TimelineStatsResponse,
    RestoreResultResponse,
)
from app.features.timeline.dependencies import (
    get_timeline_service,
    get_current_user,
    CurrentUser,
)
from app.platform.exceptions import NotFoundError, ValidationError, ConflictError

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/api/v1/timeline", tags=["timeline"])


# =============================================================================
# Timeline Endpoints
# =============================================================================


@router.get(
    "/documents/{document_id}",
    response_model=TimelineResponse,
    summary="Get document timeline",
)
async def get_timeline(
    document_id: str,
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    entry_types: Optional[str] = Query(
        None, description="Comma-separated entry types to filter"
    ),
    service: TimelineService = Depends(get_timeline_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """
    Get the complete timeline/activity history for a document.

    The timeline includes all significant events like:
    - Version creation
    - Snapshots
    - Restores
    - Document updates

    Supports filtering by entry type and pagination.
    """
    types_list = None
    if entry_types:
        types_list = [t.strip() for t in entry_types.split(",")]

    try:
        items, total = await service.get_timeline(
            document_id=document_id,
            org_id=current_user.org_id,
            page=page,
            page_size=page_size,
            entry_types=types_list,
        )

        return TimelineResponse(
            items=[TimelineEntryResponse.from_orm_with_relations(e) for e in items],
            total=total,
            page=page,
            page_size=page_size,
            has_more=total > page * page_size,
        )
    except NotFoundError as e:
        logger.exception(f"get_timeline_failed document_id={document_id} error={e}")
        raise HTTPException(status_code=404, detail="Document not found")


@router.get(
    "/documents/{document_id}/stats",
    response_model=TimelineStatsResponse,
    summary="Get timeline statistics",
)
async def get_timeline_stats(
    document_id: str,
    service: TimelineService = Depends(get_timeline_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """
    Get statistics about the document's version history.

    Returns counts of versions, snapshots, and other metrics.
    """
    try:
        return await service.get_timeline_stats(
            document_id=document_id,
            org_id=current_user.org_id,
        )
    except NotFoundError as e:
        logger.exception(f"get_timeline_stats_failed document_id={document_id} error={e}")
        raise HTTPException(status_code=404, detail="Document not found")


# =============================================================================
# Version Endpoints
# =============================================================================


@router.get(
    "/documents/{document_id}/versions",
    response_model=VersionListResponse,
    summary="List document versions",
)
async def list_versions(
    document_id: str,
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    service: TimelineService = Depends(get_timeline_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """
    List all versions for a document.

    Versions are returned in reverse chronological order (newest first).
    """
    items, total = await service.list_versions(
        document_id=document_id,
        org_id=current_user.org_id,
        page=page,
        page_size=page_size,
    )

    return VersionListResponse(
        items=[DocumentVersionResponse.from_orm_with_metadata(v) for v in items],
        total=total,
        page=page,
        page_size=page_size,
        has_more=total > page * page_size,
    )


@router.get(
    "/versions/{version_id}",
    response_model=DocumentVersionResponse,
    summary="Get version details",
)
async def get_version(
    version_id: str,
    service: TimelineService = Depends(get_timeline_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """
    Get details of a specific version.
    """
    try:
        version = await service.get_version(
            version_id=version_id,
            org_id=current_user.org_id,
        )
        return DocumentVersionResponse.from_orm_with_metadata(version)
    except NotFoundError as e:
        logger.exception(f"get_version_failed version_id={version_id} error={e}")
        raise HTTPException(status_code=404, detail="Version not found")


@router.get(
    "/versions/{version_id}/content",
    response_model=DocumentVersionDetailResponse,
    summary="Get version content",
)
async def get_version_content(
    version_id: str,
    service: TimelineService = Depends(get_timeline_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """
    Get the full content of a specific version.
    """
    try:
        version = await service.get_version(
            version_id=version_id,
            org_id=current_user.org_id,
        )
        return DocumentVersionDetailResponse(
            id=version.id,
            document_id=version.document_id,
            version_number=version.version_number,
            version_type=version.version_type,
            content_hash=version.content_hash,
            title=version.title,
            file_size=version.file_size,
            word_count=version.word_count,
            page_count=version.page_count,
            change_summary=version.change_summary,
            is_current=version.is_current,
            created_by_id=version.created_by_id,
            created_at=version.created_at,
            metadata=version.metadata_json or {},
            content=version.content,
        )
    except NotFoundError as e:
        logger.exception(f"get_version_content_failed version_id={version_id} error={e}")
        raise HTTPException(status_code=404, detail="Version not found")


@router.post(
    "/versions/{version_id}/restore",
    response_model=RestoreResultResponse,
    summary="Restore to version",
)
async def restore_version(
    version_id: str,
    request: RestoreVersionRequest,
    service: TimelineService = Depends(get_timeline_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """
    Restore a document to a previous version.

    This creates a new version with the content from the specified version.
    Optionally creates a snapshot of the current state before restoring.
    """
    try:
        # Get the version to determine the document_id
        version = await service.get_version(version_id, current_user.org_id)

        return await service.restore_version(
            version_id=version_id,
            document_id=version.document_id,
            org_id=current_user.org_id,
            user_id=current_user.user_id,
            reason=request.reason,
            create_snapshot=request.create_snapshot,
            user_name=current_user.user_name,
        )
    except NotFoundError as e:
        logger.exception(f"restore_version_failed version_id={version_id} error={e}")
        raise HTTPException(status_code=404, detail="Version not found")
    except ValidationError as e:
        logger.exception(f"restore_version_validation_failed version_id={version_id} error={e}")
        raise HTTPException(status_code=400, detail="Failed to restore version")


@router.post(
    "/compare",
    response_model=VersionComparisonResponse,
    summary="Compare two versions",
)
async def compare_versions(
    request: CompareVersionsRequest,
    service: TimelineService = Depends(get_timeline_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """
    Compare two versions and get the differences.
    """
    try:
        return await service.compare_versions(
            version_a_id=request.version_a_id,
            version_b_id=request.version_b_id,
            org_id=current_user.org_id,
        )
    except NotFoundError as e:
        logger.exception(f"compare_versions_failed error={e}")
        raise HTTPException(status_code=404, detail="Version not found")


# =============================================================================
# Snapshot Endpoints
# =============================================================================


@router.get(
    "/documents/{document_id}/snapshots",
    response_model=SnapshotListResponse,
    summary="List document snapshots",
)
async def list_snapshots(
    document_id: str,
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    service: TimelineService = Depends(get_timeline_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """
    List all snapshots for a document.
    """
    items, total = await service.list_snapshots(
        document_id=document_id,
        org_id=current_user.org_id,
        page=page,
        page_size=page_size,
    )

    return SnapshotListResponse(
        items=[DocumentSnapshotResponse.from_orm_with_version(s) for s in items],
        total=total,
        page=page,
        page_size=page_size,
        has_more=total > page * page_size,
    )


@router.post(
    "/documents/{document_id}/snapshots",
    response_model=DocumentSnapshotResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create snapshot",
)
async def create_snapshot(
    document_id: str,
    request: CreateSnapshotRequest,
    service: TimelineService = Depends(get_timeline_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """
    Create a named snapshot of the current document state.

    Snapshots are like bookmarks that allow easy restoration later.
    """
    try:
        snapshot = await service.create_snapshot(
            document_id=document_id,
            org_id=current_user.org_id,
            user_id=current_user.user_id,
            name=request.name,
            description=request.description,
            is_protected=request.is_protected,
            user_name=current_user.user_name,
        )
        return DocumentSnapshotResponse.from_orm_with_version(snapshot)
    except NotFoundError as e:
        logger.exception(f"create_snapshot_failed document_id={document_id} error={e}")
        raise HTTPException(status_code=404, detail="Document not found")
    except ConflictError as e:
        logger.exception(f"create_snapshot_conflict document_id={document_id} error={e}")
        raise HTTPException(status_code=409, detail="Snapshot conflict")


@router.get(
    "/snapshots/{snapshot_id}",
    response_model=DocumentSnapshotResponse,
    summary="Get snapshot",
)
async def get_snapshot(
    snapshot_id: str,
    service: TimelineService = Depends(get_timeline_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """
    Get details of a specific snapshot.
    """
    try:
        snapshot = await service.get_snapshot(
            snapshot_id=snapshot_id,
            org_id=current_user.org_id,
        )
        return DocumentSnapshotResponse.from_orm_with_version(snapshot)
    except NotFoundError as e:
        logger.exception(f"get_snapshot_failed snapshot_id={snapshot_id} error={e}")
        raise HTTPException(status_code=404, detail="Snapshot not found")


@router.patch(
    "/snapshots/{snapshot_id}",
    response_model=DocumentSnapshotResponse,
    summary="Update snapshot",
)
async def update_snapshot(
    snapshot_id: str,
    request: UpdateSnapshotRequest,
    service: TimelineService = Depends(get_timeline_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """
    Update a snapshot's name, description, or protection status.
    """
    try:
        snapshot = await service.update_snapshot(
            snapshot_id=snapshot_id,
            org_id=current_user.org_id,
            user_id=current_user.user_id,
            name=request.name,
            description=request.description,
            is_protected=request.is_protected,
        )
        return DocumentSnapshotResponse.from_orm_with_version(snapshot)
    except NotFoundError as e:
        logger.exception(f"update_snapshot_failed snapshot_id={snapshot_id} error={e}")
        raise HTTPException(status_code=404, detail="Snapshot not found")
    except ConflictError as e:
        logger.exception(f"update_snapshot_conflict snapshot_id={snapshot_id} error={e}")
        raise HTTPException(status_code=409, detail="Snapshot update conflict")


@router.delete(
    "/snapshots/{snapshot_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete snapshot",
)
async def delete_snapshot(
    snapshot_id: str,
    service: TimelineService = Depends(get_timeline_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """
    Delete a snapshot.
    """
    try:
        success = await service.delete_snapshot(
            snapshot_id=snapshot_id,
            org_id=current_user.org_id,
            user_id=current_user.user_id,
        )
        if not success:
            raise HTTPException(status_code=500, detail="Failed to delete snapshot")
    except NotFoundError as e:
        logger.exception(f"delete_snapshot_failed snapshot_id={snapshot_id} error={e}")
        raise HTTPException(status_code=404, detail="Snapshot not found")


# =============================================================================
# Retention Policy Endpoint
# =============================================================================


@router.post(
    "/documents/{document_id}/retention",
    summary="Apply retention policy",
)
async def apply_retention_policy(
    document_id: str,
    keep_count: int = Query(10, ge=1, le=1000, description="Number of versions to keep"),
    service: TimelineService = Depends(get_timeline_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """
    Apply a retention policy to clean up old versions.

    Keeps the most recent `keep_count` versions and soft-deletes older ones.
    Protected snapshots are not affected.
    """
    try:
        deleted_count = await service.apply_retention_policy(
            document_id=document_id,
            org_id=current_user.org_id,
            keep_count=keep_count,
        )
        return {
            "success": True,
            "versions_deleted": deleted_count,
            "message": f"Deleted {deleted_count} old versions",
        }
    except NotFoundError as e:
        logger.exception(f"apply_retention_policy_failed document_id={document_id} error={e}")
        raise HTTPException(status_code=404, detail="Document not found")
