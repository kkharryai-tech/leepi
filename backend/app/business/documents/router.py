"""
FastAPI router for documents module.

Provides REST API endpoints for:
- Document upload and management
- Document processing
- Collections and tags
- Statistics
"""

from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, UploadFile, File, Query, status
from fastapi.responses import StreamingResponse, JSONResponse
import io

from app.platform.exceptions import (
    NotFoundError,
    ValidationError,
    ConflictError,
    ProcessingError,
)
from app.platform.exceptions.base import TierLimitError
from app.platform.logging import get_logger

from app.business.documents.schemas import (
    DocumentResponse,
    DocumentListResponse,
    DocumentUploadRequest,
    DocumentUpdateRequest,
    DocumentListRequest,
    ChunkListResponse,
    ChunkingConfigRequest,
    DocumentChunkResponse,
    ProcessingStatusResponse,
    DocumentStatsResponse,
    UploadResponse,
    IngestURLRequest,
    IngestURLResponse,
    BulkDeleteRequest,
    BulkDeleteResponse,
    BulkMoveRequest,
    BulkMoveResponse,
    ReprocessRequest,
    CollectionResponse,
    CollectionListResponse,
    CollectionCreateRequest,
    CollectionUpdateRequest,
    CollectionDocumentsRequest,
    TagResponse,
    TagListResponse,
    TagCreateRequest,
    MessageResponse,
    DocumentStatusEnum,
    SortByEnum,
    SortOrderEnum,
    CollectionSummary,
    UploadLimitsResponse,
    NextTierInfo,
)
from app.business.documents.service import DocumentService
from app.business.documents.dependencies import (
    get_document_service,
    get_current_user,
    CurrentUser,
)
from sqlalchemy.ext.asyncio import AsyncSession
from app.platform.database.connection import get_db
from app.identity.tenants.models import SubscriptionTier
from app.identity.billing.quotas.limits import get_quota_limits, get_tier_pricing
from app.identity.billing.dependencies import get_tier_context_async, TierContext

logger = get_logger(__name__)

router = APIRouter()


def _sanitize_filename(name: str) -> str:
    """Sanitize a string for use in Content-Disposition filename.

    Removes characters that could enable header injection (quotes, newlines,
    carriage returns, backslashes, forward slashes) and truncates to 100 chars.
    """
    return name.replace('"', "").replace("\n", "").replace("\r", "").replace("\\", "_").replace("/", "_")[:100]


# ============================================================================
# Background Processing Helper
# ============================================================================


async def _process_document_background(
    document_id: str,
    org_id: str,
):
    """
    Process document with fresh DB session for background task.

    This helper creates a new database session to avoid issues with
    FastAPI's dependency cleanup closing the session before background
    tasks execute.

    Args:
        document_id: ID of document to process
        org_id: Organization ID for multi-tenancy
    """
    from app.platform.database.connection import AsyncSessionLocal
    from app.platform.events import event_bus
    from app.platform.storage.factory import get_storage_backend
    from app.business.documents.storage import DocumentStorageManager
    from app.business.documents.chunking.factory import get_chunker_factory
    from app.business.documents.repository import (
        DocumentRepository,
        DocumentChunkRepository,
        DocumentCollectionRepository,
        DocumentTagRepository,
    )
    from app.identity.tenants.models import Organization
    from sqlalchemy import select

    # Create fresh session for background processing
    async with AsyncSessionLocal() as session:
        try:
            # Create repositories with new session
            document_repo = DocumentRepository(session)
            chunk_repo = DocumentChunkRepository(session)
            collection_repo = DocumentCollectionRepository(session)
            tag_repo = DocumentTagRepository(session)

            # Fetch organization's subscription tier using central billing module
            from app.identity.billing.dependencies import get_tier_context_async
            tier_ctx = await get_tier_context_async(org_id, session)
            user_tier = tier_ctx.tier_value

            # Get cached processor factory (thread-safe, keyed by tier)
            from app.business.documents.processors.factory import get_cached_processor_factory

            # Get dependencies with tier support
            storage_backend = get_storage_backend()
            storage_manager = DocumentStorageManager(
                storage_backend=storage_backend,
                base_path="documents",
            )
            processor_factory = get_cached_processor_factory(user_tier=user_tier, org_id=org_id)
            chunker_factory = get_chunker_factory()

            # Create service with fresh dependencies
            service = DocumentService(
                document_repo=document_repo,
                chunk_repo=chunk_repo,
                collection_repo=collection_repo,
                tag_repo=tag_repo,
                storage_manager=storage_manager,
                processor_factory=processor_factory,
                chunker_factory=chunker_factory,
                event_bus=event_bus,
            )

            # Process document with fresh session
            await service.process(document_id=document_id, org_id=org_id)

            logger.info(
                "background_processing_completed",
                document_id=document_id,
                org_id=org_id,
            )

        except Exception as e:
            logger.error(
                "background_processing_failed",
                document_id=document_id,
                org_id=org_id,
                error=str(e),
                error_type=type(e).__name__,
                exc_info=True,
            )
            # Mark document as failed with error message stored in DB
            try:
                doc = await document_repo.get_by_id(document_id, org_id)
                if doc:
                    doc.fail_processing(str(e)[:500])
                    await session.commit()
            except Exception as status_err:
                logger.error(f"failed_to_set_document_status document_id={document_id} error={status_err}")


# ============================================================================
# Document Endpoints
# ============================================================================


@router.post(
    "",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a document",
    description="Upload a new document for processing.",
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    title: Optional[str] = Query(None, max_length=500),
    collection_id: Optional[str] = Query(None),
    tags: List[str] = Query(default=[]),
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """
    Upload a new document.

    The file is uploaded and queued for processing. Processing extracts
    text content and creates chunks for search.

    - **file**: Document file (PDF, DOCX, TXT, etc.)
    - **title**: Optional display title (defaults to filename)
    - **collection_id**: Optional collection to add document to
    - **tags**: Optional list of tags to apply
    """
    try:
        import time
        t0 = time.perf_counter()

        # Daily upload cap (Redis)
        from app.identity.billing.dependencies import get_tier_context_async
        from app.business.documents.upload_quota import UploadQuotaManager
        from app.platform.cache import get_cache

        _tier_ctx = await get_tier_context_async(current_user.org_id, service.document_repo.session)
        _daily_limit = _tier_ctx.quotas.get("daily_upload_limit", -1)
        if _daily_limit != -1:
            try:
                _upload_mgr = UploadQuotaManager(cache=get_cache())
                _allowed, _count = await _upload_mgr.check_and_increment(
                    current_user.org_id, limit=_daily_limit
                )
                if not _allowed:
                    raise TierLimitError(
                        message=f"Daily upload limit reached ({_daily_limit} per day). "
                        f"Upgrade your plan for more daily uploads.",
                        required_tier="starter" if _daily_limit <= 3 else "pro",
                        feature="daily_upload_limit",
                    )
            except TierLimitError:
                raise
            except Exception:
                pass  # Fail-open

        request = DocumentUploadRequest(
            title=title,
            collection_id=collection_id,
            tags=tags,
        )

        t1 = time.perf_counter()
        logger.info("upload_timing_request_created", elapsed_ms=int((t1-t0)*1000))

        document = await service.upload(
            file=file,
            request=request,
            user_id=current_user.user_id,
            org_id=current_user.org_id,
        )
        
        t2 = time.perf_counter()
        logger.info("upload_timing_service_upload_done", elapsed_ms=int((t2-t1)*1000), total_ms=int((t2-t0)*1000))

        # Commit document to database BEFORE scheduling background processing.
        # This ensures the PENDING document exists in DB when the response returns
        # and when the background task starts processing.
        await service.document_repo.session.commit()
        
        t3 = time.perf_counter()
        logger.info("upload_timing_commit_done", elapsed_ms=int((t3-t2)*1000), total_ms=int((t3-t0)*1000))

        # Schedule processing in background — upload returns PENDING immediately.
        # Use helper function that creates a fresh DB session to avoid session
        # lifecycle issues (BackgroundTasks run after dependency cleanup).
        background_tasks.add_task(
            _process_document_background,
            document_id=str(document.id),
            org_id=current_user.org_id,
        )
        
        t4 = time.perf_counter()
        logger.info("upload_timing_task_scheduled", elapsed_ms=int((t4-t3)*1000), total_ms=int((t4-t0)*1000))

        response = UploadResponse(
            id=document.id,
            title=document.title,
            filename=document.filename,
            file_type=document.file_type,
            file_size=document.file_size,
            status=DocumentStatusEnum(document.status),
            created_at=document.created_at,
        )
        
        t5 = time.perf_counter()
        logger.info("upload_timing_response_created", elapsed_ms=int((t5-t4)*1000), total_ms=int((t5-t0)*1000))
        
        return response

    except TierLimitError as e:
        return JSONResponse(
            status_code=402,
            content={
                "detail": e.message,
                "error_code": "TIER_LIMIT",
                "required_tier": e.details.get("required_tier"),
                "feature": e.details.get("feature"),
            },
        )
    except ValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=e.message,
        )
    except ProcessingError as e:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": e.message},
        )
    except Exception as e:
        logger.exception("Unhandled error during upload")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Upload failed due to an internal error"},
        )


@router.post(
    "/from-url",
    response_model=IngestURLResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest a URL or YouTube link",
    description="Extract content from a web page or YouTube video and create a document.",
)
async def ingest_url(
    request: IngestURLRequest,
    background_tasks: BackgroundTasks,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Ingest a URL or YouTube link as a document.

    The URL content is extracted and saved as a text file. Background
    processing (chunking, enrichment, embedding) runs asynchronously.

    - **url**: Web page URL or YouTube link
    - **title**: Optional display title (auto-detected if not provided)
    - **collection_id**: Optional folder to place document in
    - **tags**: Optional list of tags to apply
    """
    try:
        document = await service.ingest_url(
            url=request.url,
            user_id=current_user.user_id,
            org_id=current_user.org_id,
            title=request.title,
            collection_id=request.collection_id,
            tags=request.tags,
        )

        # Commit before scheduling background processing
        await service.document_repo.session.commit()

        # Schedule background processing (same as file upload)
        background_tasks.add_task(
            _process_document_background,
            document_id=str(document.id),
            org_id=current_user.org_id,
        )

        return IngestURLResponse(
            id=document.id,
            title=document.title,
            source_type=document.source_type,
            source_url=document.source_url,
            file_size=document.file_size,
            status=DocumentStatusEnum(document.status),
            created_at=document.created_at,
        )

    except ValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=e.message,
        )
    except ProcessingError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=e.message,
        )
    except Exception as e:
        logger.error(f"url_ingestion_failed url={request.url} error={e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to ingest URL",
        )


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List documents",
    description="List documents with filtering and pagination.",
)
async def list_documents(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    status: Optional[DocumentStatusEnum] = Query(None),
    file_type: Optional[str] = Query(None, max_length=50),
    collection_id: Optional[str] = Query(None),
    tag: Optional[str] = Query(None, max_length=100),
    search: Optional[str] = Query(None, max_length=255),
    sort_by: SortByEnum = Query(SortByEnum.CREATED_AT),
    sort_order: SortOrderEnum = Query(SortOrderEnum.DESC),
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """
    List documents with optional filters.

    - **status**: Filter by processing status
    - **file_type**: Filter by file type (e.g., "pdf", "docx")
    - **collection_id**: Filter by collection
    - **tag**: Filter by tag name
    - **search**: Search in document titles
    """
    filters = DocumentListRequest(
        page=page,
        page_size=page_size,
        status=status,
        file_type=file_type,
        collection_id=collection_id,
        tag=tag,
        search=search,
        sort_by=sort_by,
        sort_order=sort_order,
    )

    documents, total = await service.list(current_user.org_id, filters)

    total_pages = (total + page_size - 1) // page_size if total > 0 else 1

    # Convert to response models
    items = []
    for doc in documents:
        # Build collections list (M2M first, fallback to folder FK)
        collections = [
            CollectionSummary(
                id=c.id,
                name=c.name,
                color=c.color,
                icon=c.icon,
            )
            for c in doc.collections
        ]
        if not collections and doc.folder:
            collections = [
                CollectionSummary(
                    id=doc.folder.id,
                    name=doc.folder.name,
                    color=doc.folder.color,
                    icon=doc.folder.icon,
                )
            ]

        # Build tags list
        tags = [
            TagResponse(
                id=t.id,
                name=t.name,
                color=t.color,
                document_count=t.document_count,
                created_at=t.created_at,
            )
            for t in doc.tags
        ]

        items.append(DocumentResponse(
            id=doc.id,
            title=doc.title,
            filename=doc.filename,
            file_type=doc.file_type,
            file_size=doc.file_size,
            mime_type=doc.mime_type,
            status=DocumentStatusEnum(doc.status),
            processing_error=doc.processing_error,
            page_count=doc.page_count,
            word_count=doc.word_count,
            chunk_count=doc.chunk_count,
            language=doc.language,
            metadata=doc.metadata_json or {},
            collection=collections[0] if collections else None,
            collections=collections,
            tags=tags,
            created_at=doc.created_at,
            updated_at=doc.updated_at,
            created_by_id=doc.created_by_id,
        ))

    return DocumentListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        has_next=page < total_pages,
        has_prev=page > 1,
    )


@router.get(
    "/stats",
    response_model=DocumentStatsResponse,
    summary="Get document statistics",
    description="Get aggregate statistics about documents.",
)
async def get_stats(
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Get document statistics for the organization."""
    return await service.get_stats(current_user.org_id)


# Tier display name mapping (backend enum → user-facing name)
UPLOAD_TIER_DISPLAY = {
    "free": "Free",
    "starter": "Pro",
    "pro": "Premium",
    "business": "Enterprise",
}

# Next tier upgrade path: FREE→STARTER(Pro), STARTER→PRO(Premium), PRO→None, BUSINESS→None
NEXT_TIER_MAP = {
    "free": SubscriptionTier.STARTER,
    "starter": SubscriptionTier.PRO,
    "pro": None,
    "business": None,
}


@router.get(
    "/upload-limits",
    response_model=UploadLimitsResponse,
    summary="Get upload limits",
    description="Get current upload limits based on subscription tier.",
)
async def get_upload_limits(
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Get upload limits for the current user's organization tier."""
    # 1. Get tier context from central billing module
    tier_ctx = await get_tier_context_async(current_user.org_id, db)
    
    # 2. Extract quotas from tier context
    max_files = tier_ctx.quotas["max_files_per_upload"]
    max_size_mb = tier_ctx.quotas["max_upload_size_mb"]
    max_docs = tier_ctx.quotas["max_documents"]

    # 3. Get current document count
    stats = await service.get_stats(current_user.org_id)
    current_count = stats.total_documents
    remaining = max(0, max_docs - current_count)

    # 4. Build next tier info (if upgrade path exists)
    next_tier_info = None
    next_tier_enum = NEXT_TIER_MAP.get(tier_ctx.tier_value)
    if next_tier_enum is not None:
        next_quotas = get_quota_limits(next_tier_enum)
        next_pricing = get_tier_pricing(next_tier_enum)
        next_tier_info = NextTierInfo(
            name=UPLOAD_TIER_DISPLAY.get(next_tier_enum.value, next_tier_enum.value),
            max_files_per_upload=next_quotas["max_files_per_upload"],
            max_upload_size_bytes=next_quotas["max_upload_size_mb"] * 1024 * 1024,
            max_documents=next_quotas["max_documents"],
            price_monthly_dollars=next_pricing["price_monthly_dollars"],
        )

    return UploadLimitsResponse(
        tier=UPLOAD_TIER_DISPLAY.get(tier_ctx.tier_value, tier_ctx.tier_value),
        is_enterprise=(tier_ctx.tier_value == "business"),
        max_files_per_upload=max_files,
        max_upload_size_bytes=max_size_mb * 1024 * 1024,
        max_documents=max_docs,
        current_document_count=current_count,
        documents_remaining=remaining,
        next_tier=next_tier_info,
    )


# ============================================================================
# Collection Endpoints (MUST be before /{document_id} to avoid route conflict)
# ============================================================================


@router.post(
    "/collections",
    response_model=CollectionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create collection",
    description="Create a new document collection.",
)
async def create_collection(
    request: CollectionCreateRequest,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Create a new document collection."""
    try:
        collection = await service.create_collection(
            request=request,
            user_id=current_user.user_id,
            org_id=current_user.org_id,
        )

        return CollectionResponse(
            id=collection.id,
            name=collection.name,
            description=collection.description,
            color=collection.color,
            icon=collection.icon,
            is_default=collection.is_default,
            document_count=collection.document_count,
            parent_id=collection.parent_id,
            path=collection.path,
            depth=collection.depth,
            created_at=collection.created_at,
            updated_at=collection.updated_at,
        )

    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )
    except ConflictError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=e.message,
        )


@router.get(
    "/collections",
    response_model=CollectionListResponse,
    summary="List collections",
    description="List all document collections.",
)
async def list_collections(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=100),
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """List document collections."""
    collections, total = await service.list_collections(
        org_id=current_user.org_id,
        page=page,
        page_size=page_size,
    )

    items = [
        CollectionResponse(
            id=c.id,
            name=c.name,
            description=c.description,
            color=c.color,
            icon=c.icon,
            is_default=c.is_default,
            document_count=c.document_count,
            created_at=c.created_at,
            updated_at=c.updated_at,
        )
        for c in collections
    ]

    return CollectionListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
    )


@router.patch(
    "/collections/{collection_id}",
    response_model=CollectionResponse,
    summary="Update collection",
    description="Update a document collection.",
)
async def update_collection(
    collection_id: str,
    request: CollectionUpdateRequest,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Update a collection."""
    try:
        collection = await service.update_collection(
            collection_id=collection_id,
            request=request,
            user_id=current_user.user_id,
            org_id=current_user.org_id,
        )

        return CollectionResponse(
            id=collection.id,
            name=collection.name,
            description=collection.description,
            color=collection.color,
            icon=collection.icon,
            is_default=collection.is_default,
            document_count=collection.document_count,
            parent_id=collection.parent_id,
            path=collection.path,
            depth=collection.depth,
            created_at=collection.created_at,
            updated_at=collection.updated_at,
        )

    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )
    except ConflictError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=e.message,
        )


@router.delete(
    "/collections/{collection_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete collection",
    description="Delete a document collection.",
)
async def delete_collection(
    collection_id: str,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Delete a collection (does not delete documents)."""
    try:
        await service.delete_collection(
            collection_id=collection_id,
            user_id=current_user.user_id,
            org_id=current_user.org_id,
        )
    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )


@router.post(
    "/collections/{collection_id}/documents",
    response_model=MessageResponse,
    summary="Add documents to collection",
    description="Add documents to a collection.",
)
async def add_documents_to_collection(
    collection_id: str,
    request: CollectionDocumentsRequest,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Add documents to a collection."""
    try:
        added = await service.add_documents_to_collection(
            collection_id=collection_id,
            document_ids=request.document_ids,
            user_id=current_user.user_id,
            org_id=current_user.org_id,
        )

        return MessageResponse(message=f"Added {added} documents to collection")

    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )


@router.delete(
    "/collections/{collection_id}/documents",
    response_model=MessageResponse,
    summary="Remove documents from collection",
    description="Remove documents from a collection.",
)
async def remove_documents_from_collection(
    collection_id: str,
    request: CollectionDocumentsRequest,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Remove documents from a collection."""
    try:
        removed = await service.remove_documents_from_collection(
            collection_id=collection_id,
            document_ids=request.document_ids,
            user_id=current_user.user_id,
            org_id=current_user.org_id,
        )

        return MessageResponse(message=f"Removed {removed} documents from collection")

    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )


# ============================================================================
# Folder Hierarchy Endpoints (MUST be before /{document_id})
# ============================================================================


@router.get(
    "/collections/personal",
    response_model=CollectionResponse,
    summary="Get personal folder",
    description="Get or create the user's personal folder.",
)
async def get_personal_folder(
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Get or create the user's personal folder."""
    folder = await service.get_or_create_personal_folder(
        user_id=current_user.user_id,
        org_id=current_user.org_id,
    )

    return CollectionResponse(
        id=folder.id,
        name=folder.name,
        description=folder.description,
        color=folder.color,
        icon=folder.icon,
        is_default=folder.is_default,
        document_count=folder.document_count,
        created_at=folder.created_at,
        updated_at=folder.updated_at,
    )


@router.get(
    "/collections/tree",
    response_model=List[CollectionResponse],
    summary="Get folder tree",
    description="Get the full folder tree for the current user.",
)
async def get_folder_tree(
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Get the folder tree for the user (root folders with children)."""
    folders = await service.get_folder_tree(
        user_id=current_user.user_id,
        org_id=current_user.org_id,
    )

    return [
        CollectionResponse(
            id=f.id,
            name=f.name,
            description=f.description,
            color=f.color,
            icon=f.icon,
            is_default=f.is_default,
            document_count=f.document_count,
            created_at=f.created_at,
            updated_at=f.updated_at,
        )
        for f in folders
    ]


@router.get(
    "/collections/{collection_id}/children",
    response_model=List[CollectionResponse],
    summary="Get folder children",
    description="Get direct child folders of a folder.",
)
async def get_folder_children(
    collection_id: str,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Get direct child folders."""
    try:
        children = await service.get_folder_children(
            folder_id=collection_id,
            user_id=current_user.user_id,
            org_id=current_user.org_id,
        )

        return [
            CollectionResponse(
                id=c.id,
                name=c.name,
                description=c.description,
                color=c.color,
                icon=c.icon,
                is_default=c.is_default,
                document_count=c.document_count,
                created_at=c.created_at,
                updated_at=c.updated_at,
            )
            for c in children
        ]

    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )


@router.get(
    "/collections/{collection_id}/ancestors",
    response_model=List[CollectionResponse],
    summary="Get folder ancestors",
    description="Get ancestor chain for breadcrumb navigation.",
)
async def get_folder_ancestors(
    collection_id: str,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Get folder ancestors for breadcrumb navigation."""
    try:
        ancestors = await service.get_folder_ancestors(
            folder_id=collection_id,
            org_id=current_user.org_id,
        )

        return [
            CollectionResponse(
                id=a.id,
                name=a.name,
                description=a.description,
                color=a.color,
                icon=a.icon,
                is_default=a.is_default,
                document_count=a.document_count,
                created_at=a.created_at,
                updated_at=a.updated_at,
            )
            for a in ancestors
        ]

    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )


@router.post(
    "/collections/{collection_id}/move",
    response_model=CollectionResponse,
    summary="Move folder",
    description="Move a folder to a new parent folder.",
)
async def move_folder(
    collection_id: str,
    new_parent_id: Optional[str] = Query(None, description="New parent folder ID, null for root"),
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Move a folder to a new parent."""
    try:
        folder = await service.move_folder(
            folder_id=collection_id,
            new_parent_id=new_parent_id,
            user_id=current_user.user_id,
            org_id=current_user.org_id,
        )

        return CollectionResponse(
            id=folder.id,
            name=folder.name,
            description=folder.description,
            color=folder.color,
            icon=folder.icon,
            is_default=folder.is_default,
            document_count=folder.document_count,
            created_at=folder.created_at,
            updated_at=folder.updated_at,
        )

    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )
    except ValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=e.message,
        )


@router.post(
    "/{document_id}/move",
    response_model=DocumentResponse,
    summary="Move document to folder",
    description="Move a document to a different folder.",
)
async def move_document_to_folder(
    document_id: str,
    folder_id: Optional[str] = Query(None, description="Target folder ID (null to move to root)"),
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Move a document to a different folder."""
    try:
        from app.business.documents.models import DocumentStatus

        document = await service.move_document_to_folder(
            document_id=document_id,
            new_folder_id=folder_id,
            user_id=current_user.user_id,
            org_id=current_user.org_id,
        )

        return DocumentResponse(
            id=document.id,
            title=document.title,
            filename=document.filename,
            file_type=document.file_type,
            file_size=document.file_size,
            mime_type=document.mime_type,
            status=DocumentStatusEnum(document.status.value if isinstance(document.status, DocumentStatus) else document.status),
            chunk_count=document.chunk_count,
            page_count=document.page_count,
            word_count=document.word_count,
            processing_error=document.processing_error,
            collections=[
                CollectionSummary(id=c.id, name=c.name)
                for c in (document.collections or [])
            ],
            tags=[t.name for t in (document.tags or [])],
            created_at=document.created_at,
            updated_at=document.updated_at,
        )

    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )
    except ValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=e.message,
        )


@router.post(
    "/bulk-move",
    response_model=BulkMoveResponse,
    summary="Bulk move documents",
    description="Move multiple documents to a folder (or root if folder_id is null).",
)
async def bulk_move_documents(
    request: BulkMoveRequest,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Bulk move documents to a folder or root."""
    try:
        count = await service.bulk_move_documents(
            document_ids=request.document_ids,
            folder_id=request.folder_id,
            user_id=current_user.user_id,
            org_id=current_user.org_id,
        )
        return BulkMoveResponse(
            moved_count=count,
            message=f"Moved {count} document(s)",
        )
    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )


# ============================================================================
# Tag Endpoints (MUST be before /{document_id} to avoid route conflict)
# ============================================================================


@router.get(
    "/tags",
    response_model=TagListResponse,
    summary="List tags",
    description="List all document tags.",
)
async def list_tags(
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """List all tags for the organization."""
    tags = await service.list_tags(current_user.org_id)

    items = [
        TagResponse(
            id=t.id,
            name=t.name,
            color=t.color,
            document_count=t.document_count,
            created_at=t.created_at,
        )
        for t in tags
    ]

    return TagListResponse(
        items=items,
        total=len(items),
    )


@router.post(
    "/tags",
    response_model=TagResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create tag",
    description="Create a new document tag.",
)
async def create_tag(
    request: TagCreateRequest,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Create a new tag."""
    try:
        tag = await service.create_tag(
            request=request,
            user_id=current_user.user_id,
            org_id=current_user.org_id,
        )

        return TagResponse(
            id=tag.id,
            name=tag.name,
            color=tag.color,
            document_count=tag.document_count,
            created_at=tag.created_at,
        )

    except ConflictError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=e.message,
        )


@router.delete(
    "/tags/{tag_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete tag",
    description="Delete a document tag.",
)
async def delete_tag(
    tag_id: str,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Delete a tag (removes from all documents)."""
    try:
        await service.delete_tag(
            tag_id=tag_id,
            user_id=current_user.user_id,
            org_id=current_user.org_id,
        )
    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )


# ============================================================================
# Document by ID Endpoints (MUST be after /collections, /tags, /stats, /bulk)
# ============================================================================


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Get document details",
    description="Get detailed information about a document.",
)
async def get_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Get a document by ID."""
    try:
        doc = await service.get(document_id, current_user.org_id)

        collections = [
            CollectionSummary(
                id=c.id,
                name=c.name,
                color=c.color,
                icon=c.icon,
            )
            for c in doc.collections
        ]

        tags = [
            TagResponse(
                id=t.id,
                name=t.name,
                color=t.color,
                document_count=t.document_count,
                created_at=t.created_at,
            )
            for t in doc.tags
        ]

        return DocumentResponse(
            id=doc.id,
            title=doc.title,
            filename=doc.filename,
            file_type=doc.file_type,
            file_size=doc.file_size,
            mime_type=doc.mime_type,
            status=DocumentStatusEnum(doc.status),
            processing_error=doc.processing_error,
            page_count=doc.page_count,
            word_count=doc.word_count,
            chunk_count=doc.chunk_count,
            language=doc.language,
            metadata=doc.metadata_json or {},
            collection=collections[0] if collections else None,
            collections=collections,
            tags=tags,
            created_at=doc.created_at,
            updated_at=doc.updated_at,
            created_by_id=doc.created_by_id,
        )

    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )


@router.patch(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Update document",
    description="Update document metadata.",
)
async def update_document(
    document_id: str,
    request: DocumentUpdateRequest,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Update document metadata (title, tags, collection)."""
    try:
        doc = await service.update(
            document_id=document_id,
            request=request,
            user_id=current_user.user_id,
            org_id=current_user.org_id,
        )

        # Refresh to get updated relationships
        doc = await service.get(document_id, current_user.org_id)

        collections = [
            CollectionSummary(
                id=c.id,
                name=c.name,
                color=c.color,
                icon=c.icon,
            )
            for c in doc.collections
        ]

        tags = [
            TagResponse(
                id=t.id,
                name=t.name,
                color=t.color,
                document_count=t.document_count,
                created_at=t.created_at,
            )
            for t in doc.tags
        ]

        return DocumentResponse(
            id=doc.id,
            title=doc.title,
            filename=doc.filename,
            file_type=doc.file_type,
            file_size=doc.file_size,
            mime_type=doc.mime_type,
            status=DocumentStatusEnum(doc.status),
            processing_error=doc.processing_error,
            page_count=doc.page_count,
            word_count=doc.word_count,
            chunk_count=doc.chunk_count,
            language=doc.language,
            metadata=doc.metadata_json or {},
            collection=collections[0] if collections else None,
            collections=collections,
            tags=tags,
            created_at=doc.created_at,
            updated_at=doc.updated_at,
            created_by_id=doc.created_by_id,
        )

    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete document",
    description="Soft delete a document.",
)
async def delete_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Delete a document (soft delete)."""
    try:
        await service.delete(
            document_id=document_id,
            user_id=current_user.user_id,
            org_id=current_user.org_id,
        )
    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )


@router.post(
    "/bulk/delete",
    response_model=BulkDeleteResponse,
    summary="Bulk delete documents",
    description="Delete multiple documents at once.",
)
async def bulk_delete_documents(
    request: BulkDeleteRequest,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Bulk delete multiple documents."""
    deleted_count = await service.bulk_delete(
        document_ids=request.document_ids,
        user_id=current_user.user_id,
        org_id=current_user.org_id,
    )

    return BulkDeleteResponse(
        deleted_count=deleted_count,
        message=f"Deleted {deleted_count} documents",
    )


@router.delete(
    "",
    response_model=BulkDeleteResponse,
    summary="Delete all documents",
    description="Delete all documents for the current organization.",
)
async def delete_all_documents(
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Delete all documents for the current organization."""
    deleted_count = await service.delete_all(
        user_id=current_user.user_id,
        org_id=current_user.org_id,
    )

    return BulkDeleteResponse(
        deleted_count=deleted_count,
        message=f"Deleted all {deleted_count} documents",
    )


# ============================================================================
# Processing Endpoints
# ============================================================================


@router.post(
    "/{document_id}/process",
    response_model=MessageResponse,
    summary="Process document",
    description="Trigger document processing (extraction and chunking).",
)
async def process_document(
    document_id: str,
    chunking_config: Optional[ChunkingConfigRequest] = None,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """
    Trigger document processing.

    This extracts text content and creates chunks for search.
    """
    try:
        config = chunking_config

        await service.process(
            document_id=document_id,
            chunking_config=config,
            org_id=current_user.org_id,
        )

        return MessageResponse(message="Document processing started")

    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )
    except ProcessingError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=e.message,
        )


@router.post(
    "/{document_id}/reprocess",
    response_model=MessageResponse,
    summary="Reprocess document",
    description="Reprocess a document with new configuration.",
)
async def reprocess_document(
    document_id: str,
    request: ReprocessRequest,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Reprocess a document with new chunking configuration."""
    try:
        await service.reprocess(
            document_id=document_id,
            request=request,
            user_id=current_user.user_id,
            org_id=current_user.org_id,
        )

        return MessageResponse(message="Document reprocessing complete")

    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )
    except ValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=e.message,
        )
    except ProcessingError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=e.message,
        )


@router.get(
    "/{document_id}/status",
    response_model=ProcessingStatusResponse,
    summary="Get processing status",
    description="Get the current processing status of a document.",
)
async def get_processing_status(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Get document processing status."""
    try:
        return await service.get_processing_status(
            document_id, current_user.org_id
        )
    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )


@router.get(
    "/{document_id}/chunks",
    response_model=ChunkListResponse,
    summary="Get document chunks",
    description="Get the text chunks for a processed document.",
)
async def get_document_chunks(
    document_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=100),
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Get document chunks with pagination."""
    try:
        chunks, total = await service.get_chunks(
            document_id=document_id,
            org_id=current_user.org_id,
            page=page,
            page_size=page_size,
        )

        total_pages = (total + page_size - 1) // page_size if total > 0 else 1

        items = [
            DocumentChunkResponse(
                id=c.id,
                document_id=c.document_id,
                org_id=c.org_id,
                content=c.content,
                chunk_index=c.chunk_index,
                start_page=c.start_page,
                end_page=c.end_page,
                start_char=c.start_char,
                end_char=c.end_char,
                chunk_type=c.chunk_type,
                chunking_strategy=c.chunking_strategy,
                token_count=c.token_count,
                has_embedding=c.has_embedding,
                metadata_json=c.metadata_json,
            )
            for c in chunks
        ]

        return ChunkListResponse(
            items=items,
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
            has_next=page < total_pages,
            has_prev=page > 1,
        )

    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )


@router.get(
    "/{document_id}/download",
    summary="Download document",
    description="Download the original document file.",
)
async def download_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Download the original document file."""
    try:
        content, filename, content_type = await service.read_file(
            document_id, current_user.org_id
        )

        from starlette.responses import Response as RawResponse
        return RawResponse(
            content=content,
            media_type=content_type,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
            },
        )

    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )


# ============================================================================
# Table Extraction Endpoints
# ============================================================================


@router.get(
    "/{document_id}/tables/",
    summary="Get document tables",
    description="Get extracted tables from a processed document.",
)
async def get_document_tables(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Get tables extracted from a document."""
    try:
        document = await service.get(document_id, current_user.org_id)
        
        # Get tables from document metadata
        tables = document.metadata_json.get("tables", [])
        table_count = document.metadata_json.get("table_count", 0)
        
        return {
            "document_id": document_id,
            "table_count": table_count,
            "tables": tables,
        }

    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )


@router.get(
    "/{document_id}/tables/{table_index}/export/",
    summary="Export table",
    description="Export a specific table to Excel or CSV format.",
)
async def export_table(
    document_id: str,
    table_index: int,
    format: str = Query("xlsx", enum=["xlsx", "csv", "qbo"]),
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Export a table to Excel or CSV format."""
    try:
        document = await service.get(document_id, current_user.org_id)
        tables = document.metadata_json.get("tables", [])
        
        if table_index < 0 or table_index >= len(tables):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Table {table_index} not found. Document has {len(tables)} tables.",
            )
        
        table = tables[table_index]
        headers = table.get("headers", [])
        rows = table.get("rows", [])
        
        from starlette.responses import Response as RawResponse

        if format == "xlsx":
            from app.business.documents.exporters import ExcelExporter
            exporter = ExcelExporter()
            content = exporter.export_table(headers, rows, f"Table_{table_index + 1}")
            return RawResponse(
                content=content,
                media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                headers={
                    "Content-Disposition": f'attachment; filename="{_sanitize_filename(document.title)}_table_{table_index + 1}.xlsx"',
                },
            )
        elif format == "csv":
            from app.business.documents.exporters import QuickBooksExporter
            exporter = QuickBooksExporter()
            content = exporter.export_simple_table(headers, rows)
            return RawResponse(
                content=content.encode(),
                media_type="text/csv",
                headers={
                    "Content-Disposition": f'attachment; filename="{_sanitize_filename(document.title)}_table_{table_index + 1}.csv"',
                },
            )
        elif format == "qbo":
            from app.business.documents.exporters import QuickBooksExporter
            exporter = QuickBooksExporter()
            content = exporter.export_transactions(rows, headers)
            return RawResponse(
                content=content.encode(),
                media_type="text/csv",
                headers={
                    "Content-Disposition": f'attachment; filename="{_sanitize_filename(document.title)}_table_{table_index + 1}_qbo.csv"',
                },
            )

    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )


@router.get(
    "/{document_id}/tables/export-all/",
    summary="Export all tables",
    description="Export all tables from a document to a single Excel file.",
)
async def export_all_tables(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Export all tables to a single Excel file with multiple sheets."""
    try:
        document = await service.get(document_id, current_user.org_id)
        tables = document.metadata_json.get("tables", [])
        
        if not tables:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No tables found in document.",
            )
        
        from app.business.documents.exporters import ExcelExporter
        exporter = ExcelExporter()
        content = exporter.export_tables(tables, document.title)
        
        from starlette.responses import Response as RawResponse
        return RawResponse(
            content=content,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": f'attachment; filename="{_sanitize_filename(document.title)}_all_tables.xlsx"',
            },
        )

    except NotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )
