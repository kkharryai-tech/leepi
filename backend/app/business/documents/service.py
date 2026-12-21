"""
Document service implementation.

Handles all document business logic including:
- Document upload and metadata management
- Document processing (extraction, chunking)
- Collection and tag management
- Statistics and status tracking
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Coroutine, Optional, List, Tuple, Protocol, Dict, Any
from uuid import uuid4
import hashlib
import tempfile
import os

from fastapi import UploadFile

from app.platform.config import get_settings
from app.platform.events import EventBus
from app.platform.exceptions import (
    NotFoundError,
    ValidationError,
    ConflictError,
    ProcessingError,
)
from app.platform.exceptions.base import TierLimitError
from app.platform.logging import get_logger
from app.platform.observability.decorators import traced
from app.observability.logging.log_types import LogType

from app.business.documents.models import (
    Document,
    DocumentChunk,
    DocumentCollection,
    DocumentTag,
    DocumentStatus,
    FolderType,
)
from app.business.documents.schemas import (
    DocumentUploadRequest,
    DocumentUpdateRequest,
    DocumentListRequest,
    ChunkingConfigRequest,
    ReprocessRequest,
    CollectionCreateRequest,
    CollectionUpdateRequest,
    TagCreateRequest,
    ProcessingStatusResponse,
    DocumentStatsResponse,
    DocumentStatusEnum,
)
from app.business.documents.repository import (
    IDocumentRepository,
    IDocumentChunkRepository,
    IDocumentCollectionRepository,
    IDocumentTagRepository,
)
from app.business.documents.storage import DocumentStorageManager
from app.business.documents.processors import ProcessorFactory, ExtractedContent
from app.business.documents.utils import flatten_metadata_json
from app.business.documents.chunking import ChunkerFactory, ChunkResult
from app.business.documents.chunking.config import ChunkingConfig
from app.business.documents.chunking.two_stage_chunker import TwoStageChunker
from app.business.documents.events import (
    DocumentUploaded,
    DocumentProcessingStarted,
    DocumentProcessed,
    DocumentProcessingFailed,
    DocumentDeleted,
    DocumentReprocessed,
    ChunksGenerated,
    CollectionCreated,
    CollectionDeleted,
    DocumentAddedToCollection,
    DocumentRemovedFromCollection,
    TagCreated,
    TagDeleted,
    BulkDocumentsDeleted,
    DocumentMoved,
    FolderCreated,
    FolderMoved,
    FolderDeleted,
)

logger = get_logger(__name__)

import asyncio


@dataclass
class ClassifyResult:
    """Result from early classification."""
    category: str
    confidence: float


@dataclass
class IndexResult:
    """Result from _index_chunks() — point_ids always populated, enrichment_metadata only in sync path."""
    point_ids: List[str] = field(default_factory=list)
    enrichment_metadata: List[Dict[str, Any]] = field(default_factory=list)


class IDocumentService(Protocol):
    """Protocol for document service."""

    async def upload(
        self,
        file: UploadFile,
        request: DocumentUploadRequest,
        user_id: str,
        org_id: str,
    ) -> Document:
        """Upload a new document."""
        ...

    async def get(
        self,
        document_id: str,
        org_id: str,
    ) -> Document:
        """Get a document by ID."""
        ...

    async def list(
        self,
        org_id: str,
        filters: DocumentListRequest,
    ) -> Tuple[List[Document], int]:
        """List documents with filters."""
        ...

    async def update(
        self,
        document_id: str,
        request: DocumentUpdateRequest,
        user_id: str,
        org_id: str,
    ) -> Document:
        """Update document metadata."""
        ...

    async def delete(
        self,
        document_id: str,
        user_id: str,
        org_id: str,
    ) -> None:
        """Delete a document."""
        ...

    async def process(
        self,
        document_id: str,
        chunking_config: Optional[ChunkingConfigRequest] = None,
    ) -> None:
        """Process a document (extract and chunk)."""
        ...

    async def reprocess(
        self,
        document_id: str,
        request: ReprocessRequest,
        user_id: str,
        org_id: str,
    ) -> None:
        """Reprocess a document."""
        ...

    async def get_chunks(
        self,
        document_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 50,
    ) -> Tuple[List[DocumentChunk], int]:
        """Get document chunks."""
        ...

    async def get_processing_status(
        self,
        document_id: str,
        org_id: str,
    ) -> ProcessingStatusResponse:
        """Get processing status."""
        ...

    async def get_stats(self, org_id: str) -> DocumentStatsResponse:
        """Get document statistics."""
        ...

    async def bulk_delete(
        self,
        document_ids: List[str],
        user_id: str,
        org_id: str,
    ) -> int:
        """Bulk delete documents."""
        ...

    async def delete_all(
        self,
        user_id: str,
        org_id: str,
    ) -> int:
        """Delete all documents for an organization."""
        ...


class DocumentService:
    """
    Document service implementation.

    Handles all document operations with proper event emission
    and error handling.
    """

    # Supported file types and size limits
    SUPPORTED_EXTENSIONS = {
        ".pdf", ".txt", ".md", ".markdown",
        ".docx", ".doc", ".xlsx", ".xls", ".pptx", ".ppt",
        ".json", ".yaml", ".yml", ".xml", ".csv",
        ".py", ".js", ".ts", ".java", ".go", ".rs",
        ".html", ".htm", ".css",
        ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".webp",
        # Audio
        ".mp3", ".wav", ".m4a", ".ogg", ".flac",
        # Video
        ".mp4", ".webm", ".mov", ".avi", ".mkv",
    }

    # MAX_FILE_SIZE read from settings.max_upload_size_mb (configurable via env var)

    def __init__(
        self,
        document_repo: IDocumentRepository,
        chunk_repo: IDocumentChunkRepository,
        collection_repo: IDocumentCollectionRepository,
        tag_repo: IDocumentTagRepository,
        storage_manager: DocumentStorageManager,
        processor_factory: ProcessorFactory,
        chunker_factory: ChunkerFactory,
        event_bus: EventBus,
    ):
        self.document_repo = document_repo
        self.chunk_repo = chunk_repo
        self.collection_repo = collection_repo
        self.tag_repo = tag_repo
        self.storage_manager = storage_manager
        self.processor_factory = processor_factory
        self.chunker_factory = chunker_factory
        self.event_bus = event_bus
        self.settings = get_settings()

    async def _increment_document_quota(self, org_id: str, amount: int) -> None:
        """Increment (or decrement) the documents_count in usage_quotas.

        Uses the atomic SQL-level increment from billing repository.
        Fails silently — quota tracking should never block upload/delete.
        """
        try:
            from app.identity.billing.repository import UsageQuotaRepository
            quota_repo = UsageQuotaRepository(self.document_repo.session)
            await quota_repo.increment_documents(org_id, amount)
        except Exception as e:
            logger.warning(f"quota_counter_update_failed org_id={org_id} amount={amount} error={e}")

    async def _get_or_create_default_folder(
        self,
        org_id: str,
        user_id: str,
    ) -> DocumentCollection:
        """
        Get or create the default 'All Documents' folder for an organization.

        Every organization has exactly one default folder. All documents uploaded
        without a specific folder will be placed here.
        """
        # Try to find existing default folder for this org
        default_folder = await self.collection_repo.get_by_name("All Documents", org_id)
        if default_folder:
            return default_folder

        # Create the default folder
        folder_id = str(uuid4())
        folder = DocumentCollection(
            id=folder_id,
            name="All Documents",
            description="Default folder for all documents",
            org_id=org_id,
            owner_id=user_id,
            created_by_id=user_id,
            folder_type=FolderType.CUSTOM,  # Use CUSTOM type with is_default=True flag
            is_default=True,
        )
        created_folder = await self.collection_repo.create(folder)

        logger.info(
            "default_folder_created",
            folder_id=folder_id,
            org_id=org_id,
            created_by=user_id,
        )

        return created_folder

    # NOTE: Removed @traced("document_upload") - Langfuse decorator causes 60+ second
    # blocking during flush. Upload is a fast path; tracing adds no value but huge latency.
    async def upload(
        self,
        file: UploadFile,
        request: DocumentUploadRequest,
        user_id: str,
        org_id: str,
    ) -> Document:
        """
        Upload a new document.

        Args:
            file: Uploaded file
            request: Upload metadata
            user_id: User performing the upload
            org_id: Organization ID

        Returns:
            Created Document object

        Raises:
            ValidationError: If file type is not supported
            ProcessingError: If upload fails
        """
        import time
        start_time = time.perf_counter()

        logger.info(
            LogType.DOC_UPLOAD_STARTED,
            filename=file.filename,
            content_type=file.content_type,
            user_id=user_id,
            org_id=org_id,
        )

        # Validate file
        filename = file.filename or "untitled"
        extension = Path(filename).suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValidationError(
                f"Unsupported file type: {extension}",
                field="file",
            )

        # Read file content
        content = await file.read()
        file_size = len(content)

        # Magic bytes validation — reject mismatched file signatures
        from app.security.file_validator import validate_file_magic

        is_valid_magic, magic_error = validate_file_magic(content, extension)
        if not is_valid_magic:
            raise ValidationError(
                f"Invalid file: {magic_error}",
                field="file",
            )

        # Get org's tier and enforce tier-specific limits
        from app.identity.billing.dependencies import get_tier_context_async

        tier_ctx = await get_tier_context_async(org_id, self.document_repo.session)
        tier_quotas = tier_ctx.quotas

        # Tier-based file size limit
        max_bytes = tier_quotas["max_upload_size_mb"] * 1024 * 1024
        if file_size > max_bytes:
            raise ValidationError(
                f"File too large: {file_size / (1024 * 1024):.1f} MB "
                f"(max {tier_quotas['max_upload_size_mb']} MB on your plan)",
                field="file",
            )

        # Total document quota check (skip if unlimited = -1)
        stats = await self.get_stats(org_id)
        max_docs = tier_quotas["max_documents"]
        if max_docs != -1 and stats.total_documents >= max_docs:
            raise TierLimitError(
                message=f"You've reached the {max_docs}-document limit on your plan. "
                f"Upgrade to upload unlimited sources.",
                required_tier="starter",
                feature="unlimited_documents",
            )

        # Storage quota check (skip if unlimited = -1)
        storage_limit = tier_quotas.get("storage_limit_bytes", 0)
        if storage_limit > 0 and storage_limit != -1 and stats.total_size_bytes + file_size > storage_limit:
            limit_mb = storage_limit / (1024 * 1024)
            raise TierLimitError(
                message=f"Storage limit reached ({limit_mb:.0f} MB). "
                f"Upgrade for unlimited storage.",
                required_tier="starter",
                feature="unlimited_storage",
            )

        # Tier-gate image uploads (vision captioning required for meaningful results)
        content_type = file.content_type or "application/octet-stream"
        if content_type.startswith("image/"):
            if not tier_quotas.get("enable_vision_captioning", False):
                raise TierLimitError(
                    message="Image uploads require the Starter plan. "
                    "Upgrade to unlock AI-powered image understanding.",
                    required_tier="starter",
                    feature="vision_captioning",
                )

        # Tier-gate audio uploads
        if content_type.startswith("audio/"):
            if not tier_quotas.get("enable_audio_transcription", False):
                raise TierLimitError(
                    message="Audio uploads require the Starter plan. "
                    "Upgrade to unlock automatic audio transcription.",
                    required_tier="starter",
                    feature="audio_transcription",
                )

        # Tier-gate video uploads
        if content_type.startswith("video/"):
            if not tier_quotas.get("enable_video_processing", False):
                raise TierLimitError(
                    message="Video uploads require the Pro plan. "
                    "Upgrade to unlock video processing with transcription and keyframe analysis.",
                    required_tier="pro",
                    feature="video_processing",
                )

        # Content hash dedup — reject duplicate files within same org
        import hashlib

        content_hash = hashlib.sha256(content).hexdigest()
        existing = await self.document_repo.get_by_content_hash(org_id, content_hash)
        if existing:
            raise ValidationError(
                f"This file was already uploaded as '{existing.title}'.",
                field="file",
            )

        # Generate document ID
        document_id = str(uuid4())

        # Save to storage
        try:
            storage_path, storage_file = await self.storage_manager.save_bytes(
                content=content,
                org_id=org_id,
                filename=filename,
                document_id=document_id,
                content_type=content_type,
            )
        except Exception as e:
            logger.error(f"storage_upload_failed document_id={document_id} error={e}")
            raise ProcessingError("Failed to save file. Please try again.")

        logger.info(
            "Storage manager returned",
            storage_path=storage_path,
            file_size=storage_file.size,
        )

        # Determine title
        title = request.title or Path(filename).stem

        # Get file type from extension
        file_type = extension.lstrip(".")

        # Create document record
        document = Document(
            id=document_id,
            org_id=org_id,
            created_by_id=user_id,
            title=title,
            filename=filename,
            file_type=file_type,
            file_size=file_size,
            mime_type=content_type,
            storage_path=storage_path,
            storage_provider="local",  # TODO: Get from config
            status=DocumentStatus.PENDING,
            metadata_json=request.metadata,
            content_hash=content_hash,
        )

        created_document = await self.document_repo.create(document)

        # Set folder_id - ALWAYS assign a folder (never null)
        if request.collection_id:
            # User specified a folder - use it
            folder = await self.collection_repo.get_by_id(request.collection_id, org_id)
            if folder:
                created_document.folder_id = request.collection_id
            else:
                # Specified folder not found - use default
                default_folder = await self._get_or_create_default_folder(org_id, user_id)
                created_document.folder_id = str(default_folder.id)
        else:
            # No folder specified - use default "All Documents" folder
            default_folder = await self._get_or_create_default_folder(org_id, user_id)
            created_document.folder_id = str(default_folder.id)

        # Persist folder_id update
        await self.document_repo.update(created_document)

        # Sync folder FK to M2M join table (keeps document_count and collection_id filter consistent)
        if created_document.folder_id:
            await self.collection_repo.add_documents(
                created_document.folder_id, [str(created_document.id)], user_id
            )

        # Add tags
        for tag_name in request.tags:
            tag, _ = await self.tag_repo.get_or_create(tag_name, org_id, user_id)
            await self.tag_repo.add_to_document(tag.id, document_id)

        # Emit event
        self.event_bus.publish(
            DocumentUploaded(
                document_id=document_id,
                filename=filename,
                file_type=file_type,
                file_size=file_size,
                mime_type=content_type,
                org_id=org_id,
                user_id=user_id,
            )
        )

        upload_time_ms = int((time.perf_counter() - start_time) * 1000)

        # Log warning for large files (>10MB)
        LARGE_FILE_THRESHOLD = 10 * 1024 * 1024  # 10MB
        if file_size > LARGE_FILE_THRESHOLD:
            logger.warning(
                LogType.LARGE_PAYLOAD,
                document_id=document_id,
                file_size_bytes=file_size,
                file_size_mb=round(file_size / 1_000_000, 2),
                filename=filename,
            )

        logger.info(
            LogType.DOC_UPLOAD_COMPLETED,
            document_id=document_id,
            filename=filename,
            file_size_bytes=file_size,
            file_size_mb=round(file_size / 1_000_000, 2),
            upload_time_ms=upload_time_ms,
            file_type=file_type,
        )

        # Increment document count in usage_quotas
        await self._increment_document_quota(org_id, 1)

        return created_document

    async def ingest_url(
        self,
        url: str,
        user_id: str,
        org_id: str,
        title: Optional[str] = None,
        collection_id: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> Document:
        """Ingest a URL or YouTube link as a document.

        Extracts text content from the URL, saves it as a .txt file,
        and creates a Document record. Background processing (chunking,
        enrichment, embedding) is triggered by the caller.

        Args:
            url: Web page URL or YouTube URL.
            user_id: User performing the ingestion.
            org_id: Organization ID.
            title: Optional display title. Auto-detected from URL if not provided.
            collection_id: Optional folder to place document in.
            tags: Optional tags to apply.

        Returns:
            Created Document with status=PENDING.

        Raises:
            ValidationError: If URL is invalid or quota exceeded.
            ProcessingError: If extraction fails.
        """
        import time
        import httpx
        from urllib.parse import urlparse
        from app.features.agents.extractors.youtube_extractor import (
            YOUTUBE_PATTERNS,
            YouTubeTranscriptExtractor,
        )
        from app.features.agents.extractors.url_extractor import URLTextExtractor

        start_time = time.perf_counter()
        tags = tags or []

        # SSRF protection: block private/internal IPs
        parsed = urlparse(url)
        hostname = parsed.hostname or ""
        if hostname:
            import ipaddress
            # Block localhost and common internal hostnames
            blocked_hosts = {"localhost", "127.0.0.1", "0.0.0.0", "[::1]", "metadata.google.internal"}
            if hostname.lower() in blocked_hosts:
                raise ValidationError("URL points to a restricted address", field="url")
            # Block private IP ranges
            try:
                ip = ipaddress.ip_address(hostname)
                if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                    raise ValidationError("URL points to a restricted address", field="url")
            except ValueError:
                pass  # hostname is a domain name, not an IP — OK
            # Block cloud metadata endpoints
            if hostname.startswith("169.254."):
                raise ValidationError("URL points to a restricted address", field="url")

        # Detect YouTube vs web URL
        is_youtube = any(p.search(url) for p in YOUTUBE_PATTERNS)
        source_type = "youtube" if is_youtube else "url"

        # Enforce tier quotas (same as upload)
        from app.identity.billing.dependencies import get_tier_context_async
        tier_ctx = await get_tier_context_async(org_id, self.document_repo.session)
        tier_quotas = tier_ctx.quotas

        stats = await self.get_stats(org_id)
        max_docs = tier_quotas["max_documents"]
        if max_docs != -1 and stats.total_documents >= max_docs:
            raise ValidationError(
                f"Document limit reached ({max_docs}). "
                f"Upgrade your plan to upload more.",
                field="url",
            )

        # Extract content
        try:
            if is_youtube:
                from youtube_transcript_api import YouTubeTranscriptApi
                extractor = YouTubeTranscriptExtractor(transcript_api=YouTubeTranscriptApi)
                extracted_text = await extractor.extract(url)
            else:
                async with httpx.AsyncClient(
                    follow_redirects=True,
                    max_redirects=3,
                    timeout=30.0,
                    headers={
                        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
                        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                        "Accept-Language": "en-US,en;q=0.9",
                    },
                ) as client:
                    extractor = URLTextExtractor(http_client=client)
                    extracted_text = await extractor.extract(url)
        except Exception as e:
            logger.error(f"url_extraction_failed url={url} source_type={source_type} error={e}")
            error_str = str(e).lower()
            if "403" in error_str:
                raise ProcessingError("This website blocked access. Try a different URL.")
            elif "404" in error_str:
                raise ProcessingError("Page not found. Check the URL and try again.")
            elif "timeout" in error_str or isinstance(e, httpx.TimeoutException):
                raise ProcessingError("The website took too long to respond. Try again later.")
            elif "dns" in error_str or "name resolution" in error_str or "nodename nor servname" in error_str:
                raise ProcessingError("Could not reach this website. Check the URL.")
            else:
                raise ProcessingError("Failed to extract content from this URL.")

        if not extracted_text or not extracted_text.strip():
            raise ProcessingError("No readable text found on this page. The site may require JavaScript or login.")

        # Encode text and save to storage
        content_bytes = extracted_text.encode("utf-8")
        file_size = len(content_bytes)

        # Generate filename from URL
        parsed = urlparse(url)
        domain = parsed.hostname or "unknown"
        path_slug = parsed.path.strip("/").replace("/", "_")[:50] or "index"
        if is_youtube:
            # Extract video ID for filename
            video_id = "unknown"
            for pattern in YOUTUBE_PATTERNS:
                match = pattern.search(url)
                if match:
                    video_id = match.group(1)
                    break
            filename = f"youtube_{video_id}.txt"
        else:
            filename = f"url_{domain}_{path_slug}.txt"

        document_id = str(uuid4())

        storage_path, storage_file = await self.storage_manager.save_bytes(
            content=content_bytes,
            org_id=org_id,
            filename=filename,
            document_id=document_id,
            content_type="text/plain",
        )

        # Auto-generate title from URL if not provided
        if not title:
            if is_youtube:
                title = f"YouTube: {video_id}"
            else:
                title = f"{domain}/{path_slug}".replace("_", " ")[:200]

        # Create document record
        document = Document(
            id=document_id,
            org_id=org_id,
            created_by_id=user_id,
            title=title,
            filename=filename,
            file_type="txt",
            file_size=file_size,
            mime_type="text/plain",
            storage_path=storage_path,
            storage_provider="local",
            source_type=source_type,
            source_url=url,
            status=DocumentStatus.PENDING,
            metadata_json={"source_url": url, "source_type": source_type},
        )

        created_document = await self.document_repo.create(document)

        # Assign folder (same pattern as upload)
        if collection_id:
            folder = await self.collection_repo.get_by_id(collection_id, org_id)
            if folder:
                created_document.folder_id = collection_id
            else:
                default_folder = await self._get_or_create_default_folder(org_id, user_id)
                created_document.folder_id = str(default_folder.id)
        else:
            default_folder = await self._get_or_create_default_folder(org_id, user_id)
            created_document.folder_id = str(default_folder.id)

        await self.document_repo.update(created_document)

        if created_document.folder_id:
            await self.collection_repo.add_documents(
                created_document.folder_id, [str(created_document.id)], user_id
            )

        # Add tags
        for tag_name in tags:
            tag, _ = await self.tag_repo.get_or_create(tag_name, org_id, user_id)
            await self.tag_repo.add_to_document(tag.id, document_id)

        # Emit event
        self.event_bus.publish(
            DocumentUploaded(
                document_id=document_id,
                filename=filename,
                file_type="txt",
                file_size=file_size,
                mime_type="text/plain",
                org_id=org_id,
                user_id=user_id,
            )
        )

        ingest_time_ms = int((time.perf_counter() - start_time) * 1000)
        logger.info(
            f"url_ingestion_completed document_id={document_id} source_type={source_type} "
            f"url={url} file_size={file_size} ingest_time_ms={ingest_time_ms}"
        )

        # Increment document count in usage_quotas
        await self._increment_document_quota(org_id, 1)

        return created_document

    async def get(
        self,
        document_id: str,
        org_id: str,
    ) -> Document:
        """Get a document by ID."""
        document = await self.document_repo.get_by_id(document_id, org_id)

        if not document:
            raise NotFoundError(resource="Document", id=document_id)

        return document

    async def list(
        self,
        org_id: str,
        filters: DocumentListRequest,
    ) -> Tuple[List[Document], int]:
        """List documents with filters and pagination."""
        return await self.document_repo.list(org_id, filters)

    async def update(
        self,
        document_id: str,
        request: DocumentUpdateRequest,
        user_id: str,
        org_id: str,
    ) -> Document:
        """Update document metadata."""
        document = await self.document_repo.get_by_id(document_id, org_id)

        if not document:
            raise NotFoundError(resource="Document", id=document_id)

        # Update fields
        if request.title is not None:
            document.title = request.title

        if request.metadata is not None:
            # Merge metadata
            current_metadata = document.metadata_json or {}
            current_metadata.update(request.metadata)
            document.metadata_json = current_metadata

        document.updated_by_id = user_id
        document.increment_version(user_id)

        updated_document = await self.document_repo.update(document)

        # Handle collection change
        if request.collection_id is not None:
            # Remove from all current collections
            for collection in document.collections:
                await self.collection_repo.remove_documents(
                    collection.id, [document_id]
                )

            # Add to new collection (if not empty string)
            if request.collection_id:
                await self.collection_repo.add_documents(
                    request.collection_id, [document_id], user_id
                )

        # Handle tag changes
        if request.tags is not None:
            # Remove existing tags
            for tag in list(document.tags):
                await self.tag_repo.remove_from_document(tag.id, document_id)

            # Add new tags
            for tag_name in request.tags:
                tag, _ = await self.tag_repo.get_or_create(tag_name, org_id, user_id)
                await self.tag_repo.add_to_document(tag.id, document_id)

        logger.info("Document updated", document_id=document_id)

        return updated_document

    async def delete(
        self,
        document_id: str,
        user_id: str,
        org_id: str,
    ) -> None:
        """Delete a document and clean up all associated resources."""
        document = await self.document_repo.get_by_id(document_id, org_id)

        if not document:
            raise NotFoundError(resource="Document", id=document_id)

        filename = document.filename
        was_processed = document.is_processed
        storage_path = document.storage_path

        # 1. Delete vectors from Qdrant
        await self._delete_document_vectors(document_id, org_id)

        # 2. Delete chunks from PostgreSQL
        await self.chunk_repo.delete_by_document(document_id, org_id)

        # 3. Delete file from storage (local or S3)
        if storage_path:
            try:
                await self.storage_manager.delete_file(storage_path)
            except Exception as e:
                logger.warning("storage_deletion_failed", storage_path=storage_path, error=str(e))

        # 4. Soft delete document record
        deleted = await self.document_repo.soft_delete(document_id, org_id, user_id)

        if deleted:
            # Decrement document count in usage_quotas
            await self._increment_document_quota(org_id, -1)

            self.event_bus.publish(
                DocumentDeleted(
                    document_id=document_id,
                    filename=filename,
                    was_processed=was_processed,
                    org_id=org_id,
                    user_id=user_id,
                )
            )

            logger.info("Document deleted", document_id=document_id)

    @traced("document_processing")
    async def process(
        self,
        document_id: str,
        chunking_config: Optional[ChunkingConfigRequest] = None,
        org_id: Optional[str] = None,
    ) -> None:
        """
        Process a document: extract content and create chunks.

        Args:
            document_id: Document to process
            chunking_config: Optional chunking configuration
            org_id: Organization ID (for multi-tenant access)
        """
        # Get document - need to handle case where org_id might be on the document
        if org_id:
            document = await self.document_repo.get_by_id(document_id, org_id)
        else:
            # Try to get document without org_id check (for background processing)
            document = await self.document_repo.get_by_id(document_id, "", include_deleted=False)

        if not document:
            raise NotFoundError(resource="Document", id=document_id)

        org_id = document.org_id

        logger.info(
            LogType.DOC_PROCESSING_STARTED,
            document_id=document_id,
            file_type=document.file_type,
            file_size_bytes=document.file_size,
            filename=document.filename,
        )

        # Mark as processing and commit immediately so frontend sees PROCESSING status
        document.start_processing()
        await self.document_repo.update(document)
        await self.document_repo.session.commit()

        # Emit processing started event
        self.event_bus.publish(
            DocumentProcessingStarted(
                document_id=document_id,
                processor_type=document.file_type,
                org_id=org_id,
            )
        )

        import time as _time

        start_time = datetime.utcnow()
        temp_path = None
        is_temp_copy = False  # Track if we created a temp copy that needs cleanup

        # Per-step timing for performance diagnostics
        t_extraction = 0
        t_chunking = 0
        t_indexing = 0
        t_intelligence = 0
        t_classification = 0

        try:
            # Get file from storage to local path
            # For local storage: returns direct path (no copy, no cleanup needed)
            # For cloud storage: downloads to temp file (needs cleanup)
            temp_path, is_temp_copy = await self.storage_manager.get_temp_path(
                document.storage_path
            )

            # Extract content
            _t0 = _time.perf_counter()
            extracted = await self._extract_content(temp_path, document.mime_type)

            # Vision captioning: generate rich descriptions for extracted images
            await self._apply_vision_captioning(extracted)
            t_extraction = int((_time.perf_counter() - _t0) * 1000)

            # Per-document page count limit
            from app.identity.billing.dependencies import get_tier_context_async as _get_tier_ctx

            _tier_ctx = await _get_tier_ctx(org_id, self.document_repo.session)
            _max_pages = _tier_ctx.quotas.get("max_pages_per_document", -1)
            if _max_pages > 0 and extracted.page_count > _max_pages:
                document.fail_processing(f"Document has {extracted.page_count} pages (max {_max_pages})")
                await self.document_repo.update(document)
                await self.document_repo.session.commit()
                raise TierLimitError(
                    message=f"Document has {extracted.page_count} pages (max {_max_pages} on your plan). "
                    f"Upgrade to process larger documents.",
                    required_tier="pro",
                    feature="higher_page_limit",
                )

            # Create chunks
            _t0 = _time.perf_counter()
            config = chunking_config or ChunkingConfigRequest()
            chunks = await self._create_chunks(
                document=document,
                extracted=extracted,
                config=config,
            )
            t_chunking = int((_time.perf_counter() - _t0) * 1000)

            # Index chunks + run LLM intelligence in parallel
            _t0 = _time.perf_counter()
            settings = get_settings()
            index_result = IndexResult()
            if chunks:
                results = await asyncio.gather(
                    self._index_chunks(chunks, document),
                    self._analyze_document_intelligence(document, chunks, [{}] * len(chunks)),
                    return_exceptions=True,
                )
                # _index_chunks must succeed; intelligence analysis is non-critical
                if isinstance(results[0], Exception):
                    raise results[0]
                index_result = results[0]
                if isinstance(results[1], Exception):
                    logger.warning(f"document_intelligence_failed doc_id={document.id} error={results[1]}")
            t_indexing = int((_time.perf_counter() - _t0) * 1000)

            # Classification and enrichment now both on Celery — no sync path
            t_classification = 0

            # CRITICAL: Commit chunks to database BEFORE dispatching Celery tasks.
            # Celery workers query PG for chunks — dispatch before commit causes
            # race condition where worker finds 0 chunks and exits silently.
            await self.document_repo.session.commit()

            if settings.ENABLE_DEFERRED_ENRICHMENT:
                # Dispatch FastFit classification to Celery worker (non-blocking)
                _auto = getattr(settings, "ENABLE_AUTO_CLASSIFICATION", False)
                _fastfit = getattr(settings, "ENABLE_FASTFIT_CLASSIFICATION", False)
                _queue = getattr(settings, "queue_enabled", False)
                if chunks and _auto and _fastfit and _queue:
                    try:
                        from app.platform.queue.enrichment_tasks import classify_document_task
                        sample_text = " ".join(c.content for c in chunks[:5])[
                            :getattr(settings, "FASTFIT_MAX_CHARS", 2000)
                        ]
                        classify_document_task.apply_async(
                            kwargs=dict(
                                doc_id=str(document.id),
                                org_id=org_id,
                                user_id=str(document.created_by_id or ""),
                                sample_text=sample_text,
                            ),
                            ignore_result=True,
                        )
                        logger.info(f"classify_dispatch_sent doc_id={document.id}")
                    except Exception as e:
                        logger.error(f"classify_dispatch_failed doc_id={document.id} error={e}")
                else:
                    logger.info(
                        f"classify_dispatch_skipped doc_id={document.id} "
                        f"chunks={bool(chunks)} auto={_auto} fastfit={_fastfit} queue={_queue}"
                    )

                # Phase 2: dispatch enrichment to Celery worker (NER + YAKE + PG + Qdrant + KG)
                if chunks and index_result.point_ids:
                    try:
                        from app.platform.queue.enrichment_tasks import enrich_document_task
                        enrich_document_task.apply_async(
                            kwargs=dict(
                                doc_id=str(document.id),
                                org_id=org_id,
                                point_ids=index_result.point_ids,
                            ),
                            ignore_result=True,
                        )
                        logger.info(f"enrich_dispatch_sent doc_id={document.id} chunks={len(chunks)}")
                    except Exception as e:
                        logger.error(f"enrich_dispatch_failed doc_id={document.id} error={e}")

                # Phase 3: visual indexing (parallel — zero dependency on Phase 2)
                if settings.ENABLE_VISUAL_RETRIEVAL and document.file_type == "pdf":
                    self._create_supervised_task(
                        self._index_visual_embeddings(document, org_id),
                        name=f"visual_indexing_{document.id}",
                        timeout_seconds=settings.MODAL_EMBED_TIMEOUT * 3,
                    )

            # Calculate processing time
            end_time = datetime.utcnow()
            processing_time_ms = int((end_time - start_time).total_seconds() * 1000)

            # Structured timing log for performance diagnostics
            logger.info(
                "doc_processing_timing",
                document_id=document_id,
                extraction_ms=t_extraction,
                chunking_ms=t_chunking,
                indexing_ms=t_indexing,
                intelligence_ms=t_intelligence,
                classification_ms=t_classification,
                total_ms=processing_time_ms,
            )

            # Detect language if not already set by processor
            detected_language = extracted.metadata.get("language")
            if not detected_language and extracted.text:
                try:
                    from langdetect import detect
                    sample = extracted.text[:2000]
                    detected_language = detect(sample)
                except Exception:
                    pass

            # Update document
            document.complete_processing(
                page_count=extracted.page_count,
                word_count=extracted.word_count,
                language=detected_language,
            )
            document.metadata_json.update(extracted.metadata)
            
            # Store extracted tables in metadata for API access
            if extracted.tables:
                serialized_tables = [
                    {
                        "page_number": t.page_number,
                        "headers": t.headers,
                        "rows": t.rows,
                        "caption": t.caption,
                    }
                    for t in extracted.tables
                ]
                document.metadata_json["tables"] = serialized_tables
                document.metadata_json["table_count"] = len(serialized_tables)
            
            # Fix: Ensure document is tracked and dirty state is preserved to prevent refresh overwrite
            # The previous session.commit() expired the instance. repo.update() does a refresh,
            # which would pull the OLD status ("processing") from DB if we don't re-add it first.
            self.document_repo.session.add(document)



            await self.document_repo.update(document)
            await self.document_repo.session.commit()  # Persist COMPLETED status immediately

            # Emit success events
            self.event_bus.publish(
                ChunksGenerated(
                    document_id=document_id,
                    chunk_count=len(chunks),
                    strategy=config.strategy.value,
                    avg_tokens_per_chunk=sum(c.token_count for c in chunks) / len(chunks) if chunks else 0,
                    total_tokens=sum(c.token_count for c in chunks),
                    org_id=org_id,
                )
            )

            self.event_bus.publish(
                DocumentProcessed(
                    document_id=document_id,
                    chunk_count=len(chunks),
                    processing_time_ms=processing_time_ms,
                    page_count=extracted.page_count,
                    word_count=extracted.word_count,
                    org_id=org_id,
                )
            )

            logger.info(
                LogType.DOC_PROCESSING_COMPLETED,
                document_id=document_id,
                chunk_count=len(chunks),
                processing_time_ms=processing_time_ms,
                page_count=extracted.page_count,
                word_count=extracted.word_count,
                file_type=document.file_type,
            )

        except Exception as e:
            logger.error(
                LogType.DOC_PROCESSING_FAILED,
                document_id=document_id,
                error=str(e),
                error_type=type(e).__name__,
                file_type=document.file_type,
                exc_info=True,
            )

            # Mark as failed and commit so the FAILED status persists.
            # Rollback first — session may be in a corrupted state (e.g.,
            # 'prepared' or 'another operation in progress') after a
            # mid-transaction failure like a Qdrant timeout.
            try:
                await self.document_repo.session.rollback()
            except Exception:
                pass
            document.fail_processing(str(e))
            try:
                self.document_repo.session.add(document)
                await self.document_repo.session.commit()
            except Exception:
                pass  # Best-effort — don't mask the original error

            # Emit failure event
            self.event_bus.publish(
                DocumentProcessingFailed(
                    document_id=document_id,
                    error=str(e),
                    error_type=type(e).__name__,
                    org_id=org_id,
                )
            )

            raise ProcessingError(
                f"Document processing failed: {e}",
                document_id=document_id,
                stage="processing",
            )

        finally:
            # Clean up temp file ONLY if we created a temp copy
            # For local storage, temp_path points to the original file - DO NOT DELETE
            if is_temp_copy and temp_path and temp_path.exists():
                try:
                    temp_path.unlink()
                except Exception:
                    pass

    @traced("content_extraction")
    async def _extract_content(
        self,
        file_path: Path,
        mime_type: str,
    ) -> ExtractedContent:
        """Extract content from a file using the appropriate processor."""
        import time
        start_time = time.perf_counter()

        logger.info(
            LogType.DOC_TEXT_EXTRACTION_STARTED,
            file_path=str(file_path),
            mime_type=mime_type,
        )

        try:
            processor = self.processor_factory.get_processor(
                file_path=file_path,
                mime_type=mime_type,
            )
            # UniversalDocumentProcessor requires mime_type arg;
            # other processors (TextProcessor, PDFProcessor, etc.) don't accept it
            from app.business.documents.processors.universal_processor import UniversalDocumentProcessor
            if isinstance(processor, UniversalDocumentProcessor):
                extracted = await processor.extract(file_path, mime_type)
            else:
                extracted = await processor.extract(file_path)

            extraction_time_ms = int((time.perf_counter() - start_time) * 1000)

            logger.info(
                LogType.DOC_TEXT_EXTRACTION_COMPLETED,
                extraction_time_ms=extraction_time_ms,
                page_count=extracted.page_count,
                word_count=extracted.word_count,
                text_length=len(extracted.text),
            )

            return extracted

        except Exception as e:
            extraction_time_ms = int((time.perf_counter() - start_time) * 1000)

            logger.error(
                LogType.DOC_TEXT_EXTRACTION_FAILED,
                error=str(e),
                error_type=type(e).__name__,
                extraction_time_ms=extraction_time_ms,
                mime_type=mime_type,
                exc_info=True,
            )
            raise

    async def _apply_vision_captioning(self, extracted: ExtractedContent) -> None:
        """Apply GPT-4o vision captioning to extracted images (in-place).

        Skips if ENABLE_VISION_CAPTIONING is False or no images have bytes.
        """
        settings = get_settings()
        if not settings.ENABLE_VISION_CAPTIONING:
            return

        images_with_bytes = [
            img for img in extracted.images if img.image_bytes
        ]
        if not images_with_bytes:
            return

        # Respect per-document image limit
        max_images = settings.vision_max_images_per_document
        if max_images > 0:
            images_with_bytes = images_with_bytes[:max_images]

        try:
            from app.platform.llm.vision_service import VisionCaptionService

            service = VisionCaptionService(
                api_key=settings.openai_api_key,
                model=settings.vision_model,
                max_tokens=settings.vision_max_tokens,
            )

            batch = [
                (img.image_bytes, img.metadata.get("mime_type", "image/jpeg"))
                for img in images_with_bytes
            ]
            captions = await service.caption_images_batch(batch)

            for img, caption in zip(images_with_bytes, captions):
                img.vision_caption = caption
                img.image_bytes = None  # Free memory after captioning

            logger.info(
                "vision_captioning_completed",
                image_count=len(captions),
                captioned=sum(1 for c in captions if "unavailable" not in c),
            )
        except Exception as e:
            logger.warning(
                "vision_captioning_failed",
                error=str(e),
                image_count=len(images_with_bytes),
            )

    @traced("document_chunking")
    async def _create_chunks(
        self,
        document: Document,
        extracted: ExtractedContent,
        config: ChunkingConfigRequest,
    ) -> List[DocumentChunk]:
        """Create document chunks from extracted content.

        Uses two-stage chunking (V2) when enabled:
        - Parent chunks (1200 chars) stored in PostgreSQL only
        - Child chunks (300 chars) stored in PostgreSQL AND embedded in Qdrant
        """
        import time
        start_time = time.perf_counter()

        settings = get_settings()
        use_two_stage = settings.enable_two_stage_retrieval

        logger.info(
            LogType.DOC_CHUNKING_STARTED,
            document_id=document.id,
            text_length=len(extracted.text),
            strategy=config.strategy.value,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            two_stage=use_two_stage,
        )

        # Delete existing chunks
        await self.chunk_repo.delete_by_document(document.id, document.org_id)

        chunks: List[DocumentChunk] = []

        if use_two_stage:
            # V2: Two-stage parent-child chunking
            # OPTIMIZATION: Two batch inserts (parents then children) instead of N+1 pattern
            # Reduces 44 DB ops → 2 ops. Must insert parents first due to FK constraint.
            chunking_config = ChunkingConfig.from_settings(settings)
            two_stage = TwoStageChunker(chunking_config)
            hierarchies = two_stage.chunk(extracted.get_full_text())

            parent_chunks: List[DocumentChunk] = []
            child_chunks: List[DocumentChunk] = []
            chunk_index = 0

            for hierarchy in hierarchies:
                # Pre-generate UUID for parent chunk so children can reference it immediately
                # NOTE: SQLAlchemy's default=lambda is INSERT-time, not instantiation-time,
                # so we must explicitly provide the ID here.
                parent_id = str(uuid4())
                parent_hash = hashlib.sha256(hierarchy.parent.content.encode()).hexdigest()
                parent_chunk = DocumentChunk(
                    id=parent_id,  # Explicit ID to allow children to reference
                    org_id=document.org_id,
                    document_id=document.id,
                    content=hierarchy.parent.content,
                    content_hash=parent_hash,
                    chunk_index=chunk_index,
                    start_char=hierarchy.parent.start_char,
                    end_char=hierarchy.parent.end_char,
                    chunk_type=hierarchy.parent.metadata.get("chunk_type", "text"),
                    chunking_strategy=config.strategy.value,
                    token_count=hierarchy.parent.token_count,
                    metadata_json=hierarchy.parent.metadata,
                    chunking_version="v2",
                    is_parent=True,
                    child_count=hierarchy.child_count,
                )
                parent_chunks.append(parent_chunk)
                chunks.append(parent_chunk)
                chunk_index += 1

                # Create child chunks (stored in PostgreSQL AND embedded in Qdrant)
                # parent_id is available immediately since we pre-generated it above
                for child_result in hierarchy.children:
                    child_hash = hashlib.sha256(child_result.content.encode()).hexdigest()
                    child_chunk = DocumentChunk(
                        org_id=document.org_id,
                        document_id=document.id,
                        content=child_result.content,
                        content_hash=child_hash,
                        chunk_index=chunk_index,
                        start_char=child_result.start_char,
                        end_char=child_result.end_char,
                        chunk_type=child_result.metadata.get("chunk_type", "text"),
                        chunking_strategy=config.strategy.value,
                        token_count=child_result.token_count,
                        metadata_json=child_result.metadata,
                        chunking_version="v2",
                        is_parent=False,
                        parent_chunk_id=parent_id,  # Use pre-generated parent UUID
                    )
                    child_chunks.append(child_chunk)
                    chunks.append(child_chunk)
                    chunk_index += 1

            # Two batch inserts: parents first (for FK constraint), then children
            # This reduces DB operations from 44 → 2 (still 22x improvement)
            if parent_chunks:
                await self.chunk_repo.create_many(parent_chunks)
            if child_chunks:
                await self.chunk_repo.create_many(child_chunks)

            # Update document chunking version
            document.chunking_version = "v2"

        else:
            # V1: Legacy single-stage chunking
            chunker = self.chunker_factory.get_chunker(config.strategy.value)
            chunk_results = chunker.chunk(
                text=extracted.get_full_text(),
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
            )

            for idx, result in enumerate(chunk_results):
                content_hash = hashlib.sha256(result.content.encode()).hexdigest()
                chunk = DocumentChunk(
                    org_id=document.org_id,
                    document_id=document.id,
                    content=result.content,
                    content_hash=content_hash,
                    chunk_index=idx,
                    start_char=result.start_char,
                    end_char=result.end_char,
                    chunk_type=result.metadata.get("chunk_type", "text"),
                    chunking_strategy=config.strategy.value,
                    token_count=result.token_count,
                    metadata_json=result.metadata,
                    chunking_version="v1",
                )
                chunks.append(chunk)

            if chunks:
                await self.chunk_repo.create_many(chunks)

        chunking_time_ms = int((time.perf_counter() - start_time) * 1000)
        total_tokens = sum(c.token_count for c in chunks)
        avg_tokens = total_tokens / len(chunks) if chunks else 0
        parent_count = sum(1 for c in chunks if c.is_parent)
        child_count = sum(1 for c in chunks if not c.is_parent)

        logger.info(
            LogType.DOC_CHUNKING_COMPLETED,
            document_id=document.id,
            chunk_count=len(chunks),
            parent_count=parent_count,
            child_count=child_count,
            total_tokens=total_tokens,
            avg_tokens_per_chunk=int(avg_tokens),
            chunking_time_ms=chunking_time_ms,
            strategy=config.strategy.value,
            two_stage=use_two_stage,
        )

        return chunks

    def _build_chunk_metadata(
        self,
        chunk: DocumentChunk,
        document: Document,
    ) -> Dict[str, Any]:
        """
        Build rich metadata payload for Qdrant indexing.

        Expands from 6 fields to 30+ fields including chunk position,
        document info, tags, collections, and two-stage chunking fields.
        """
        # Core fields (existing 6)
        metadata: Dict[str, Any] = {
            "chunk_id": str(chunk.id),
            "document_id": str(chunk.document_id),
            "org_id": chunk.org_id,
            "chunk_index": chunk.chunk_index,
            "document_title": document.title,
            "file_type": document.file_type,
        }

        # Chunk position fields (already in PostgreSQL, now in Qdrant)
        metadata["start_page"] = chunk.start_page
        metadata["end_page"] = chunk.end_page
        metadata["start_char"] = chunk.start_char
        metadata["end_char"] = chunk.end_char
        metadata["chunk_type"] = chunk.chunk_type
        metadata["chunking_strategy"] = chunk.chunking_strategy
        metadata["token_count"] = chunk.token_count
        metadata["content_hash"] = chunk.content_hash

        # Document-level fields
        if document.created_at:
            metadata["doc_created_at"] = document.created_at.isoformat()
        # Use "completed" as the status since chunks are only indexed after successful processing.
        # The actual document.status is still "processing" at indexing time but will become "completed"
        # immediately after. Using "completed" here ensures Qdrant metadata reflects final state.
        metadata["doc_status"] = "completed"

        # Tags (eager-loaded via selectin)
        if document.tags:
            metadata["tags"] = [tag.name for tag in document.tags]
            metadata["tag_ids"] = [str(tag.id) for tag in document.tags]
        else:
            metadata["tags"] = []
            metadata["tag_ids"] = []

        # Primary folder (new folder hierarchy model)
        # If folder_id is set, use that as the single folder
        # Otherwise, fall back to collections (many-to-many) for backward compatibility
        if document.folder_id and document.folder:
            # New single-folder model
            metadata["collections"] = [document.folder.name]
            metadata["collection_ids"] = [str(document.folder.id)]
            metadata["folder_owner_id"] = str(document.folder.owner_id) if document.folder.owner_id else None
        elif document.collections:
            # Legacy many-to-many model (backward compatibility)
            metadata["collections"] = [c.name for c in document.collections]
            metadata["collection_ids"] = [str(c.id) for c in document.collections]
            # Use first collection's owner_id for folder_owner_id
            first_collection = document.collections[0]
            metadata["folder_owner_id"] = str(first_collection.owner_id) if first_collection.owner_id else None
        else:
            metadata["collections"] = []
            metadata["collection_ids"] = []
            metadata["folder_owner_id"] = None

        # Two-stage chunking fields
        metadata["is_parent"] = chunk.is_parent
        metadata["parent_chunk_id"] = str(chunk.parent_chunk_id) if chunk.parent_chunk_id else None
        metadata["chunking_version"] = chunk.chunking_version

        # Flatten custom metadata from metadata_json
        if chunk.metadata_json:
            metadata.update(flatten_metadata_json(chunk.metadata_json))

        return metadata

    async def _delete_document_vectors(self, document_id: str, org_id: str = "") -> None:
        """Delete all Qdrant vectors for a document."""
        try:
            from app.business.search.engines.factory import get_search_engine_factory

            factory = get_search_engine_factory()

            if factory._vector_store is None:
                return

            from qdrant_client.models import Filter, FieldCondition, MatchValue, FilterSelector

            # Access underlying Qdrant client through LangChain adapter
            store = factory._vector_store._store  # LangChain QdrantVectorStore
            client = store.client                 # sync Qdrant client

            qdrant_filter = Filter(must=[
                FieldCondition(
                    key="metadata.document_id",
                    match=MatchValue(value=document_id),
                )
            ])

            # Run sync Qdrant client in thread to avoid blocking the event loop
            await asyncio.to_thread(
                client.delete,
                collection_name=store.collection_name,
                points_selector=FilterSelector(filter=qdrant_filter),
            )

            logger.info("document_vectors_deleted", document_id=document_id)

            # Also delete visual vectors if enabled
            settings = get_settings()
            if settings.ENABLE_VISUAL_RETRIEVAL:
                try:
                    from app.platform.visual.qdrant_visual import QdrantVisualStore

                    visual_store = QdrantVisualStore(
                        collection_name=settings.visual_qdrant_collection,
                        qdrant_url=settings.qdrant_url,
                        qdrant_api_key=getattr(settings, "qdrant_api_key", None),
                    )
                    await asyncio.to_thread(
                        visual_store.delete_document,
                        document_id=document_id,
                        org_id=org_id,
                    )
                    logger.info(f"visual_vectors_deleted doc_id={document_id}")
                except Exception as ve:
                    logger.warning(f"visual_vector_deletion_failed doc_id={document_id} error={ve}")
        except Exception as e:
            logger.warning("vector_deletion_failed", document_id=document_id, error=str(e))

    @traced("vector_indexing")
    async def _index_chunks(
        self,
        chunks: List[DocumentChunk],
        document: Document,
    ) -> IndexResult:
        """Index chunks in the vector store for semantic search.

        Phase 1 only: embed + Qdrant upsert → fast COMPLETED.
        Enrichment (NER + YAKE Hybrid + PG + Qdrant merge + KG) runs on Celery worker.

        Returns:
            IndexResult with point_ids and empty enrichment_metadata.
        """
        import time

        try:
            from app.business.search.engines.factory import get_search_engine_factory

            factory = get_search_engine_factory()

            # Check if vector store is configured
            if factory._vector_store is None:
                logger.warning(
                    "Vector store not configured, skipping chunk indexing",
                    document_id=str(document.id),
                )
                return IndexResult()

            # Filter: only index child chunks (not parents) for two-stage retrieval
            indexable_chunks = [c for c in chunks if not c.is_parent]
            if not indexable_chunks:
                logger.info(
                    "no_indexable_chunks",
                    document_id=str(document.id),
                    total_chunks=len(chunks),
                )
                return IndexResult()

            texts = [chunk.content for chunk in indexable_chunks]

            # Pre-compute base metadata before parallel work
            base_metadatas = [
                self._build_chunk_metadata(chunk, document)
                for chunk in indexable_chunks
            ]

            embedding_start = time.perf_counter()
            logger.info(
                LogType.DOC_EMBEDDING_STARTED,
                document_id=str(document.id),
                chunk_count=len(indexable_chunks),
                total_chunks=len(chunks),
                total_chars=sum(len(t) for t in texts),
            )

            settings = get_settings()

            # Phase 1: embed + Qdrant only → fast COMPLETED
            # Enrichment deferred to Celery worker (enrich_document_task)
            t0 = time.perf_counter()
            embeddings = await factory._embedding_service.embed_batch(texts)
            t_embed = time.perf_counter()
            logger.info("index_step_embedding", document_id=str(document.id),
                        elapsed_ms=int((t_embed - t0) * 1000), text_count=len(texts),
                        total_chars=sum(len(t) for t in texts))

            point_ids = await factory._vector_store.add_with_embeddings(
                texts, embeddings, base_metadatas
            )
            t_qdrant = time.perf_counter()

            embedding_time_ms = int((time.perf_counter() - embedding_start) * 1000)
            logger.info(
                "index_chunks_phase1_complete",
                document_id=str(document.id),
                chunk_count=len(indexable_chunks),
                point_count=len(point_ids),
                embed_ms=int((t_embed - t0) * 1000),
                qdrant_ms=int((t_qdrant - t_embed) * 1000),
                total_ms=embedding_time_ms,
            )
            logger.info(
                LogType.DOC_INDEXING_COMPLETED,
                document_id=str(document.id),
                chunk_count=len(indexable_chunks),
                total_time_ms=embedding_time_ms,
            )

            return IndexResult(point_ids=point_ids, enrichment_metadata=[])

        except Exception as e:
            logger.error(
                LogType.DOC_INDEXING_FAILED,
                document_id=str(document.id),
                error=str(e),
                error_type=type(e).__name__,
                chunk_count=len(chunks),
                exc_info=True,
            )
            # Re-raise so outer handler sets document status=FAILED
            raise

    async def _analyze_document_intelligence(
        self,
        document: Document,
        chunks: List[DocumentChunk],
        enrichment_metadata: List[Dict[str, Any]],
    ) -> None:
        """Run LLM document intelligence (summary, vertical, type).

        Feature-flagged via settings.enable_document_summarization.
        Uses asyncio.wait_for for timeout. Writes directly to document model.
        Graceful degradation: logs warning on failure, never crashes pipeline.

        Args:
            document: Document being processed.
            chunks: All document chunks.
            enrichment_metadata: Per-chunk enrichment dicts from _index_chunks().
        """
        settings = get_settings()
        if not getattr(settings, 'enable_document_summarization', False):
            return

        try:
            from app.platform.llm.factory import get_llm_provider
            from app.features.intelligence.document_intelligence import DocumentIntelligenceService

            llm_provider = get_llm_provider(model=settings.document_summary_model)
            service = DocumentIntelligenceService(
                llm_provider=llm_provider,
                timeout_seconds=settings.document_summary_timeout_seconds,
                max_input_chars=settings.document_summary_max_input_chars,
                middle_excerpt_chars=settings.document_summary_middle_excerpt_chars,
            )

            chunk_texts = [c.content for c in chunks]
            result = await service.analyze(
                chunk_texts, enrichment_metadata, doc_id=str(document.id)
            )

            grounded_summary = result.summary

            # Ground summary via LLM judge if enabled
            if getattr(settings, 'enable_summary_grounding', False) and result.summary:
                try:
                    from app.features.intelligence.summary_grounding import SummaryGroundingService

                    grounding_provider = get_llm_provider(
                        model=getattr(settings, 'grounding_model', 'llama-3.1-8b-instant'),
                    )
                    grounding_service = SummaryGroundingService(
                        llm_provider=grounding_provider,
                        grounding_timeout_seconds=getattr(settings, 'grounding_timeout_seconds', 10.0),
                        max_source_chunks=getattr(settings, 'grounding_max_source_chunks', 20),
                        max_tokens=getattr(settings, 'grounding_max_tokens', 300),
                    )
                    grounded_summary = await grounding_service.ground_with_llm(
                        summary=result.summary,
                        chunk_texts=chunk_texts,
                        doc_id=str(document.id),
                    )
                    logger.info(
                        f"summary_grounding_complete doc_id={document.id} "
                        f"original_len={len(result.summary)} "
                        f"grounded_len={len(grounded_summary)}"
                    )
                except Exception as e:
                    logger.warning(
                        f"summary_grounding_failed doc_id={document.id} "
                        f"error={e} — using ungrounded summary"
                    )

            document.auto_summary = grounded_summary
            document.detected_vertical = result.vertical
            document.document_type = result.document_type

        except asyncio.TimeoutError:
            logger.warning(
                f"document_intelligence_timeout doc_id={document.id} "
                f"timeout={settings.document_summary_timeout_seconds}s"
            )
        except Exception as e:
            logger.warning(
                f"document_intelligence_failed doc_id={document.id} "
                f"error={e} error_type={type(e).__name__}"
            )

    def _create_supervised_task(
        self,
        coro: Coroutine,
        *,
        name: str,
        timeout_seconds: int = 300,
    ) -> asyncio.Task:
        """Create a background task with error logging and timeout.

        Wraps fire-and-forget ``asyncio.create_task`` calls so that
        unhandled exceptions and runaway tasks are caught and logged
        instead of silently swallowed.

        Args:
            coro: The coroutine to run in the background.
            name: Human-readable task name for logging.
            timeout_seconds: Max execution time before cancellation.

        Returns:
            The created asyncio.Task.
        """

        async def _supervised() -> None:
            try:
                await asyncio.wait_for(coro, timeout=timeout_seconds)
            except asyncio.TimeoutError:
                logger.error(
                    f"background_task_timeout name={name} "
                    f"timeout_seconds={timeout_seconds}"
                )
            except asyncio.CancelledError:
                logger.info(f"background_task_cancelled name={name}")
            except Exception as e:
                logger.error(
                    f"background_task_failed name={name} "
                    f"error={type(e).__name__}: {e}"
                )

        return asyncio.create_task(_supervised(), name=name)

    async def _run_intelligence_background(
        self,
        document_id: str,
        org_id: str,
    ) -> None:
        """Run document intelligence in a background task with isolated session.

        Decoupled from the main processing pipeline so the document reaches
        "completed" status without waiting for the LLM call (5-15s).

        Args:
            document_id: Document to analyze.
            org_id: Organization ID for tenant isolation.
        """
        try:
            from app.platform.database.connection import get_async_db_context
            from sqlalchemy import select

            async with get_async_db_context() as session:
                result = await session.execute(
                    select(Document).where(
                        Document.id == document_id,
                        Document.org_id == org_id,
                    )
                )
                doc = result.scalar_one_or_none()
                if not doc:
                    return

                # Load chunks for this document
                result = await session.execute(
                    select(DocumentChunk).where(
                        DocumentChunk.document_id == document_id,
                        DocumentChunk.org_id == org_id,
                    )
                )
                chunks = list(result.scalars().all())
                if not chunks:
                    return

                await self._analyze_document_intelligence(
                    doc, chunks, [{}] * len(chunks)
                )
                await session.commit()

        except Exception as e:
            logger.warning(
                f"background_intelligence_failed doc_id={document_id} "
                f"error={e} error_type={type(e).__name__}"
            )

    async def _index_visual_embeddings(self, doc, org_id: str) -> None:
        """Render PDF pages and send to visual service for ColPali embedding.

        Renders pages at 150 DPI via PyMuPDF, base64 encodes, sends to visual
        service in batches, upserts response patches to QdrantVisualStore.
        Pattern follows vision_ocr_service.py:_render_page_sync().

        Args:
            doc: Document model instance (must have storage_path and file_type="pdf").
            org_id: Organization identifier.
        """
        import asyncio
        import base64
        import time as _time

        settings = get_settings()
        _t0 = _time.perf_counter()

        logger.info(f"visual_indexing_started doc_id={doc.id} org_id={org_id}")

        # Download PDF to temp file
        temp_path, is_temp_copy = await self.storage_manager.get_temp_path(
            doc.storage_path
        )

        try:
            # Render pages with PyMuPDF
            import fitz  # PyMuPDF

            pdf_doc = fitz.open(str(temp_path))
            pages_data = []
            for page_num in range(len(pdf_doc)):
                page = pdf_doc[page_num]
                pixmap = page.get_pixmap(dpi=150)
                png_bytes = pixmap.tobytes("png")
                b64 = base64.b64encode(png_bytes).decode()
                pages_data.append({"page_number": page_num, "image_base64": b64})
            pdf_doc.close()

            logger.debug(f"visual_pages_rendered doc_id={doc.id} pages={len(pages_data)}")

            if not pages_data:
                return

            # Send to Modal GPU in batches of 50
            from app.platform.visual.modal_client import ModalVisualClient, VisualServiceError
            from app.platform.visual.qdrant_visual import QdrantVisualStore

            embed_client = ModalVisualClient(
                app_name=settings.MODAL_APP_NAME,
                function_name=settings.MODAL_FUNCTION_NAME,
                timeout=settings.MODAL_EMBED_TIMEOUT,
            )
            store = QdrantVisualStore(
                collection_name=settings.visual_qdrant_collection,
                qdrant_url=settings.qdrant_url,
                qdrant_api_key=getattr(settings, "qdrant_api_key", None),
                timeout=settings.MODAL_EMBED_TIMEOUT,
            )

            # Ensure collection exists (safety net for parallel Phase 3)
            await asyncio.to_thread(store.ensure_collection)

            batch_size = 50
            total_patches = 0
            for i in range(0, len(pages_data), batch_size):
                batch = pages_data[i : i + batch_size]

                response = await embed_client.embed_pages(
                    pages=batch,
                    document_id=str(doc.id),
                    org_id=org_id,
                )

                patches = response.get("patches", [])
                if patches:
                    await asyncio.to_thread(
                        store.upsert_patches,
                        patches=patches,
                        document_id=str(doc.id),
                        org_id=org_id,
                    )
                    total_patches += len(patches)

            _elapsed = int((_time.perf_counter() - _t0) * 1000)
            logger.info(
                f"visual_indexing_completed doc_id={doc.id} "
                f"pages={len(pages_data)} patches={total_patches} "
                f"elapsed_ms={_elapsed}"
            )
        except (asyncio.TimeoutError, ConnectionError, OSError, VisualServiceError) as e:
            _elapsed = int((_time.perf_counter() - _t0) * 1000)
            logger.warning(
                f"visual_indexing_failed doc_id={doc.id} "
                f"error={type(e).__name__}: {e} elapsed_ms={_elapsed}"
            )
        finally:
            # Clean up temp file (only if it's a temp copy from cloud storage)
            if is_temp_copy:
                import os
                try:
                    os.unlink(str(temp_path))
                except OSError:
                    pass

    async def _auto_classify_document(
        self,
        document: Document,
        chunks: List[DocumentChunk],
    ) -> None:
        """Auto-classify document using FastFit during upload pipeline.

        Runs after chunk indexing, before DB commit. Feature-flagged via
        ENABLE_AUTO_CLASSIFICATION + ENABLE_FASTFIT_CLASSIFICATION.
        Graceful degradation: logs warning and continues on any failure.

        Args:
            document: The document being processed.
            chunks: Document chunks (first ~5 used for classification sample).
        """
        settings = get_settings()
        if not (getattr(settings, 'ENABLE_AUTO_CLASSIFICATION', False)
                and getattr(settings, 'ENABLE_FASTFIT_CLASSIFICATION', False)):
            return

        try:
            from app.features.intelligence.extractors.fastfit_classifier import get_fastfit_classifier
            classifier = get_fastfit_classifier()
            if classifier is None:
                return

            # Use first ~2000 chars from first few chunks for classification
            sample_text = " ".join(c.content for c in chunks[:5])[:getattr(settings, 'FASTFIT_MAX_CHARS', 2000)]
            import asyncio
            result = await asyncio.to_thread(classifier.classify, sample_text)

            if result.confidence >= getattr(settings, 'FASTFIT_CONFIDENCE_THRESHOLD', 0.7):
                from app.platform.database.connection import get_async_db_context

                async with get_async_db_context() as db:
                    from app.features.intelligence.repository import ClassificationRepository
                    repo = ClassificationRepository(db)
                    await repo.create(
                        org_id=document.org_id,
                        user_id=document.created_by_id or "",
                        document_id=str(document.id),
                        category=result.category,
                        confidence=result.confidence,
                        classifier_type="fastfit_auto",
                        reasoning=f"Auto-classified during upload: {result.category} ({result.confidence:.2f})",
                    )
                logger.info(
                    f"auto_classification_complete doc_id={document.id} "
                    f"category={result.category} confidence={result.confidence:.2f}"
                )
            else:
                logger.info(
                    f"auto_classification_skipped doc_id={document.id} "
                    f"confidence={result.confidence:.2f} below_threshold=true"
                )
        except Exception as e:
            logger.warning(f"auto_classification_failed doc_id={document.id} error={e}")

    async def _classify_early(
        self,
        chunks: List[DocumentChunk],
    ) -> Optional[ClassifyResult]:
        """Run FastFit on first 5 chunks to determine document category for NER routing.

        Returns ClassifyResult or None. Never raises — graceful degradation.
        Does NOT write to DB (deferred to _save_classification later).

        Args:
            chunks: Document chunks (first ~5 used for classification sample).

        Returns:
            ClassifyResult with category and confidence, or None.
        """
        import asyncio

        settings = get_settings()
        if not (getattr(settings, 'ENABLE_AUTO_CLASSIFICATION', False)
                and getattr(settings, 'ENABLE_FASTFIT_CLASSIFICATION', False)):
            return None

        try:
            from app.features.intelligence.extractors.fastfit_classifier import get_fastfit_classifier
            classifier = get_fastfit_classifier()
            if classifier is None:
                return None

            sample_text = " ".join(c.content for c in chunks[:5])[:getattr(settings, 'FASTFIT_MAX_CHARS', 2000)]
            result = await asyncio.to_thread(classifier.classify, sample_text)

            if result.confidence >= getattr(settings, 'FASTFIT_CONFIDENCE_THRESHOLD', 0.7):
                logger.info(
                    f"classify_early_result category={result.category} "
                    f"confidence={result.confidence:.2f}"
                )
                return ClassifyResult(category=result.category, confidence=result.confidence)
            return None
        except Exception as e:
            logger.warning(f"classify_early_failed error={e}")
            return None

    async def _save_classification(
        self,
        document: Document,
        category: str,
        confidence: float,
    ) -> None:
        """Write a pre-computed classification result to the DB.

        Used by deferred enrichment to persist the _classify_early result
        without re-running FastFit.

        Args:
            document: The classified document.
            category: Classification category string.
            confidence: Classification confidence score.
        """
        try:
            from app.platform.database.connection import get_async_db_context
            from app.features.intelligence.repository import ClassificationRepository

            async with get_async_db_context() as db:
                repo = ClassificationRepository(db)
                await repo.create(
                    org_id=document.org_id,
                    user_id=document.created_by_id or "",
                    document_id=str(document.id),
                    category=category,
                    confidence=confidence,
                    classifier_type="fastfit_auto",
                    reasoning=f"Auto-classified during upload: {category} ({confidence:.2f})",
                )
            logger.info(
                f"classification_saved doc_id={document.id} "
                f"category={category} confidence={confidence:.2f}"
            )
        except Exception as e:
            logger.warning(f"classification_save_failed doc_id={document.id} error={e}")

    async def reprocess(
        self,
        document_id: str,
        request: ReprocessRequest,
        user_id: str,
        org_id: str,
    ) -> None:
        """Reprocess a document with new configuration."""
        document = await self.document_repo.get_by_id(document_id, org_id)

        if not document:
            raise NotFoundError(resource="Document", id=document_id)

        # Check if reprocessing is allowed
        if document.is_processed and not request.force:
            raise ValidationError(
                "Document is already processed. Use force=true to reprocess.",
            )

        if document.is_processing:
            raise ValidationError("Document is currently being processed.")

        # Get previous chunk count
        previous_chunk_count = await self.chunk_repo.count_by_document(document_id, org_id)

        # Reset for reprocessing
        document.reset_for_reprocessing()
        await self.document_repo.update(document)

        # Expire all session objects to clear stale chunk references
        # Without this, delete_by_document in _create_chunks fails because
        # the session still holds references to chunk objects loaded earlier
        self.document_repo.session.expire_all()

        # Process with new config
        await self.process(document_id, request.chunking_config, org_id)

        # Get new chunk count
        new_chunk_count = await self.chunk_repo.count_by_document(document_id, org_id)

        # Emit reprocessed event
        self.event_bus.publish(
            DocumentReprocessed(
                document_id=document_id,
                previous_chunk_count=previous_chunk_count,
                new_chunk_count=new_chunk_count,
                reason="manual" if request.force else "config_change",
                org_id=org_id,
                user_id=user_id,
            )
        )

    async def get_chunks(
        self,
        document_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 50,
    ) -> Tuple[List[DocumentChunk], int]:
        """Get document chunks with pagination."""
        # Verify document exists
        document = await self.document_repo.get_by_id(document_id, org_id)
        if not document:
            raise NotFoundError(resource="Document", id=document_id)

        return await self.chunk_repo.get_by_document(
            document_id, org_id, page, page_size
        )

    async def get_processing_status(
        self,
        document_id: str,
        org_id: str,
    ) -> ProcessingStatusResponse:
        """Get document processing status."""
        document = await self.document_repo.get_by_id(document_id, org_id)

        if not document:
            raise NotFoundError(resource="Document", id=document_id)

        # Calculate progress
        progress = 0
        current_step = "Waiting"

        if document.status == DocumentStatus.PENDING:
            progress = 0
            current_step = "Queued"
        elif document.status == DocumentStatus.PROCESSING:
            progress = 50
            current_step = "Processing"
        elif document.status == DocumentStatus.COMPLETED:
            progress = 100
            current_step = "Complete"
        elif document.status == DocumentStatus.FAILED:
            progress = 0
            current_step = "Failed"

        return ProcessingStatusResponse(
            document_id=document_id,
            status=DocumentStatusEnum(document.status),
            progress_percent=progress,
            current_step=current_step,
            error=document.processing_error,
            started_at=document.processing_started_at,
            completed_at=document.processing_completed_at,
            processing_time_ms=document.processing_time_ms,
        )

    async def get_stats(self, org_id: str) -> DocumentStatsResponse:
        """Get document statistics for an organization."""
        stats = await self.document_repo.get_stats(org_id)

        return DocumentStatsResponse(
            total_documents=stats["total_documents"],
            total_chunks=stats["total_chunks"],
            total_size_bytes=stats["total_size_bytes"],
            by_status=stats["by_status"],
            by_file_type=stats["by_file_type"],
            processing_queue_size=stats["processing_queue_size"],
            avg_chunks_per_document=stats["avg_chunks_per_document"],
        )

    async def bulk_delete(
        self,
        document_ids: List[str],
        user_id: str,
        org_id: str,
    ) -> int:
        """Bulk delete multiple documents with full resource cleanup."""
        # Clean up each document's resources before soft-deleting
        for doc_id in document_ids:
            try:
                doc = await self.document_repo.get_by_id(doc_id, org_id)
                if doc:
                    await self._delete_document_vectors(doc_id, org_id)
                    await self.chunk_repo.delete_by_document(doc_id, org_id)
                    if doc.storage_path:
                        try:
                            await self.storage_manager.delete_file(doc.storage_path)
                        except Exception as e:
                            logger.warning("bulk_delete_storage_failed", document_id=doc_id, storage_path=doc.storage_path, error=str(e))
            except Exception as e:
                logger.warning("bulk_delete_cleanup_failed", document_id=doc_id, error=str(e))

        deleted_count = await self.document_repo.bulk_soft_delete(
            document_ids, org_id, user_id
        )

        if deleted_count > 0:
            self.event_bus.publish(
                BulkDocumentsDeleted(
                    document_ids=document_ids[:deleted_count],
                    count=deleted_count,
                    org_id=org_id,
                    user_id=user_id,
                )
            )

        logger.info(
            "Bulk delete complete",
            requested=len(document_ids),
            deleted=deleted_count,
        )

        return deleted_count

    async def delete_all(
        self,
        user_id: str,
        org_id: str,
    ) -> int:
        """Delete all documents for an organization."""
        deleted_count = await self.document_repo.bulk_soft_delete_all(
            org_id, user_id
        )

        if deleted_count > 0:
            self.event_bus.publish(
                BulkDocumentsDeleted(
                    document_ids=[],  # Empty list for "all"
                    count=deleted_count,
                    org_id=org_id,
                    user_id=user_id,
                )
            )

        logger.info(
            "Delete all complete",
            deleted=deleted_count,
            org_id=org_id,
        )

        return deleted_count

    async def get_download_url(
        self,
        document_id: str,
        org_id: str,
        expires_in: int = 3600,
    ) -> str:
        """Get a download URL for a document."""
        document = await self.document_repo.get_by_id(document_id, org_id)

        if not document:
            raise NotFoundError(resource="Document", id=document_id)

        return await self.storage_manager.get_download_url(
            document.storage_path, expires_in
        )

    async def read_file(
        self,
        document_id: str,
        org_id: str,
    ) -> tuple[bytes, str, str]:
        """
        Read document file content.

        Returns:
            Tuple of (content, filename, content_type)
        """
        document = await self.document_repo.get_by_id(document_id, org_id)

        if not document:
            raise NotFoundError(resource="Document", id=document_id)

        content = await self.storage_manager.read_file(document.storage_path)

        return content, document.filename, document.mime_type

    # =========================================================================
    # Collection Operations
    # =========================================================================

    async def create_collection(
        self,
        request: CollectionCreateRequest,
        user_id: str,
        org_id: str,
    ) -> DocumentCollection:
        """Create a new document collection/folder with optional hierarchy."""
        from app.business.documents.models import FolderType

        # Check for duplicate name
        existing = await self.collection_repo.get_by_name(request.name, org_id)
        if existing:
            raise ConflictError(
                f"Collection with name '{request.name}' already exists",
                resource="Collection",
                conflict_field="name",
            )

        # Calculate path and depth from parent
        path = ""
        depth = 0
        parent_id = request.parent_id

        if parent_id:
            parent = await self.collection_repo.get_by_id(parent_id, org_id)
            if not parent:
                raise NotFoundError(resource="Folder", id=parent_id)

            path = f"{parent.path}/{parent.id}" if parent.path else parent.id
            depth = parent.depth + 1

        collection = DocumentCollection(
            org_id=org_id,
            created_by_id=user_id,
            owner_id=user_id,
            name=request.name,
            description=request.description,
            color=request.color,
            icon=request.icon,
            folder_type=FolderType.CUSTOM,
            parent_id=parent_id,
            path=path,
            depth=depth,
        )

        created = await self.collection_repo.create(collection)

        self.event_bus.publish(
            FolderCreated(
                folder_id=created.id,
                name=created.name,
                parent_id=parent_id,
                owner_id=user_id,
                folder_type=FolderType.CUSTOM,
                org_id=org_id,
                user_id=user_id,
            )
        )

        logger.info(
            "folder_created",
            folder_id=created.id,
            name=request.name,
            parent_id=parent_id,
            depth=depth,
            user_id=user_id,
            org_id=org_id,
        )

        return created

    async def get_collection(
        self,
        collection_id: str,
        org_id: str,
    ) -> DocumentCollection:
        """Get a collection by ID."""
        collection = await self.collection_repo.get_by_id(collection_id, org_id)

        if not collection:
            raise NotFoundError(resource="Collection", id=collection_id)

        return collection

    async def list_collections(
        self,
        org_id: str,
        page: int = 1,
        page_size: int = 50,
    ) -> Tuple[List[DocumentCollection], int]:
        """List collections for an organization."""
        return await self.collection_repo.list(org_id, page, page_size)

    async def update_collection(
        self,
        collection_id: str,
        request: CollectionUpdateRequest,
        user_id: str,
        org_id: str,
    ) -> DocumentCollection:
        """Update a collection."""
        collection = await self.collection_repo.get_by_id(collection_id, org_id)

        if not collection:
            raise NotFoundError(resource="Collection", id=collection_id)

        if request.name is not None:
            # Check for duplicate name
            existing = await self.collection_repo.get_by_name(request.name, org_id)
            if existing and existing.id != collection_id:
                raise ConflictError(
                    f"Collection with name '{request.name}' already exists",
                    resource="Collection",
                    conflict_field="name",
                )
            collection.name = request.name

        if request.description is not None:
            collection.description = request.description
        if request.color is not None:
            collection.color = request.color
        if request.icon is not None:
            collection.icon = request.icon

        return await self.collection_repo.update(collection)

    async def delete_collection(
        self,
        collection_id: str,
        user_id: str,
        org_id: str,
    ) -> None:
        """Delete a collection."""
        collection = await self.collection_repo.get_by_id(collection_id, org_id)

        if not collection:
            raise NotFoundError(resource="Collection", id=collection_id)

        name = collection.name
        doc_count = collection.document_count

        deleted = await self.collection_repo.soft_delete(collection_id, org_id, user_id)

        if deleted:
            self.event_bus.publish(
                CollectionDeleted(
                    collection_id=collection_id,
                    name=name,
                    document_count=doc_count,
                    org_id=org_id,
                    user_id=user_id,
                )
            )

    async def add_documents_to_collection(
        self,
        collection_id: str,
        document_ids: List[str],
        user_id: str,
        org_id: str,
    ) -> int:
        """Add documents to a collection."""
        collection = await self.collection_repo.get_by_id(collection_id, org_id)

        if not collection:
            raise NotFoundError(resource="Collection", id=collection_id)

        added = await self.collection_repo.add_documents(
            collection_id, document_ids, user_id
        )

        for doc_id in document_ids[:added]:
            self.event_bus.publish(
                DocumentAddedToCollection(
                    document_id=doc_id,
                    collection_id=collection_id,
                    collection_name=collection.name,
                    org_id=org_id,
                    user_id=user_id,
                )
            )

        return added

    async def remove_documents_from_collection(
        self,
        collection_id: str,
        document_ids: List[str],
        user_id: str,
        org_id: str,
    ) -> int:
        """Remove documents from a collection."""
        collection = await self.collection_repo.get_by_id(collection_id, org_id)

        if not collection:
            raise NotFoundError(resource="Collection", id=collection_id)

        removed = await self.collection_repo.remove_documents(
            collection_id, document_ids
        )

        for doc_id in document_ids[:removed]:
            self.event_bus.publish(
                DocumentRemovedFromCollection(
                    document_id=doc_id,
                    collection_id=collection_id,
                    collection_name=collection.name,
                    org_id=org_id,
                    user_id=user_id,
                )
            )

        return removed

    # =========================================================================
    # Tag Operations
    # =========================================================================

    async def create_tag(
        self,
        request: TagCreateRequest,
        user_id: str,
        org_id: str,
    ) -> DocumentTag:
        """Create a new tag."""
        # Check for duplicate
        existing = await self.tag_repo.get_by_name(request.name, org_id)
        if existing:
            raise ConflictError(
                f"Tag with name '{request.name}' already exists",
                resource="Tag",
                conflict_field="name",
            )

        tag = DocumentTag(
            org_id=org_id,
            created_by_id=user_id,
            name=request.name,
            color=request.color,
        )

        created = await self.tag_repo.create(tag)

        self.event_bus.publish(
            TagCreated(
                tag_id=created.id,
                name=created.name,
                org_id=org_id,
                user_id=user_id,
            )
        )

        return created

    async def list_tags(self, org_id: str) -> List[DocumentTag]:
        """List all tags for an organization."""
        return await self.tag_repo.list(org_id)

    async def delete_tag(
        self,
        tag_id: str,
        user_id: str,
        org_id: str,
    ) -> None:
        """Delete a tag."""
        tag = await self.tag_repo.get_by_id(tag_id, org_id)

        if not tag:
            raise NotFoundError(resource="Tag", id=tag_id)

        name = tag.name

        deleted = await self.tag_repo.delete(tag_id, org_id)

        if deleted:
            self.event_bus.publish(
                TagDeleted(
                    tag_id=tag_id,
                    name=name,
                    org_id=org_id,
                    user_id=user_id,
                )
            )

    # =========================================================================
    # Folder Hierarchy Operations
    # =========================================================================

    async def get_or_create_personal_folder(
        self,
        user_id: str,
        org_id: str,
    ) -> DocumentCollection:
        """
        Get or create the user's personal folder.

        Each user has one personal folder per organization that cannot
        be deleted or moved.
        """
        from app.business.documents.models import FolderType

        # Try to find existing personal folder
        existing = await self.collection_repo.get_by_type_and_owner(
            folder_type=FolderType.PERSONAL,
            owner_id=user_id,
            org_id=org_id,
        )

        if existing:
            return existing

        # Create personal folder
        folder = DocumentCollection(
            name="Personal",
            description="Your personal documents",
            folder_type=FolderType.PERSONAL,
            owner_id=user_id,
            org_id=org_id,
            created_by_id=user_id,
            path="",
            depth=0,
        )

        created = await self.collection_repo.create(folder)

        self.event_bus.publish(
            FolderCreated(
                folder_id=created.id,
                name=created.name,
                parent_id=None,
                owner_id=user_id,
                folder_type=FolderType.PERSONAL,
                org_id=org_id,
                user_id=user_id,
            )
        )

        logger.info(
            "personal_folder_created",
            folder_id=created.id,
            user_id=user_id,
            org_id=org_id,
        )

        return created

    async def get_folder_tree(
        self,
        user_id: str,
        org_id: str,
    ) -> List[DocumentCollection]:
        """
        Get the full folder tree for a user.

        Returns all folders the user owns (root folders only,
        with children eager-loaded).
        """
        return await self.collection_repo.get_tree_by_owner(user_id, org_id)

    async def get_folder_children(
        self,
        folder_id: str,
        user_id: str,
        org_id: str,
    ) -> List[DocumentCollection]:
        """Get direct child folders of a folder."""
        folder = await self.collection_repo.get_by_id(folder_id, org_id)
        if not folder:
            raise NotFoundError(resource="Folder", id=folder_id)

        return await self.collection_repo.get_children(folder_id, org_id)

    async def get_folder_ancestors(
        self,
        folder_id: str,
        org_id: str,
    ) -> List[DocumentCollection]:
        """
        Get ancestor chain for breadcrumb navigation.

        Returns ancestors from root to immediate parent.
        """
        folder = await self.collection_repo.get_by_id(folder_id, org_id)
        if not folder:
            raise NotFoundError(resource="Folder", id=folder_id)

        if not folder.path:
            return []

        # Parse path to get ancestor IDs
        ancestor_ids = [id for id in folder.path.split("/") if id]
        if not ancestor_ids:
            return []

        ancestors = []
        for ancestor_id in ancestor_ids:
            ancestor = await self.collection_repo.get_by_id(ancestor_id, org_id)
            if ancestor:
                ancestors.append(ancestor)

        return ancestors

    async def move_folder(
        self,
        folder_id: str,
        new_parent_id: Optional[str],
        user_id: str,
        org_id: str,
    ) -> DocumentCollection:
        """
        Move a folder to a new parent.

        Updates materialized paths for the folder and all descendants.
        """
        from app.business.documents.models import FolderType

        folder = await self.collection_repo.get_by_id(folder_id, org_id)
        if not folder:
            raise NotFoundError(resource="Folder", id=folder_id)

        # Cannot move folders you don't own
        if folder.owner_id != user_id:
            raise ValidationError("Only folder owner can move folders", field="folder_id")

        # Cannot move personal folder
        if folder.folder_type == FolderType.PERSONAL:
            raise ValidationError("Cannot move personal folder", field="folder_id")

        old_parent_id = folder.parent_id
        old_path = folder.path

        # Calculate new path and depth
        if new_parent_id:
            new_parent = await self.collection_repo.get_by_id(new_parent_id, org_id)
            if not new_parent:
                raise NotFoundError(resource="Folder", id=new_parent_id)

            # Cannot move to own descendant (circular reference)
            if new_parent.path and folder_id in new_parent.path.split("/"):
                raise ValidationError(
                    "Cannot move folder to its own descendant",
                    field="new_parent_id",
                )

            new_path = f"{new_parent.path}/{new_parent.id}" if new_parent.path else new_parent.id
            new_depth = new_parent.depth + 1
        else:
            new_path = ""
            new_depth = 0

        # Update folder
        folder.parent_id = new_parent_id
        folder.path = new_path
        folder.depth = new_depth

        # Update all descendants' paths
        descendants = await self.collection_repo.get_descendants(folder_id, org_id)
        for desc in descendants:
            if old_path:
                desc.path = desc.path.replace(old_path, new_path, 1) if desc.path else new_path
            else:
                # Folder was at root, prepend new path
                desc.path = f"{new_path}/{folder_id}/{desc.path}" if desc.path else f"{new_path}/{folder_id}"
            desc.depth = desc.path.count("/") + 1 if desc.path else 0

        updated = await self.collection_repo.update(folder)

        self.event_bus.publish(
            FolderMoved(
                folder_id=folder_id,
                old_parent_id=old_parent_id,
                new_parent_id=new_parent_id,
                org_id=org_id,
                user_id=user_id,
            )
        )

        logger.info(
            "folder_moved",
            folder_id=folder_id,
            old_parent_id=old_parent_id,
            new_parent_id=new_parent_id,
            new_depth=new_depth,
            user_id=user_id,
            org_id=org_id,
        )

        return updated

    async def move_document_to_folder(
        self,
        document_id: str,
        new_folder_id: Optional[str],
        user_id: str,
        org_id: str,
    ) -> Document:
        """
        Move a document to a different folder, or to root (folder_id=None).

        Updates both PostgreSQL (folder_id) and Qdrant metadata
        (collection_ids, collections, folder_owner_id).
        """
        # Get document with chunks
        document = await self.document_repo.get_by_id(document_id, org_id)
        if not document:
            raise NotFoundError(resource="Document", id=document_id)

        new_folder = None
        if new_folder_id is not None:
            # Get new folder
            new_folder = await self.collection_repo.get_by_id(new_folder_id, org_id)
            if not new_folder:
                raise NotFoundError(resource="Folder", id=new_folder_id)

        old_folder_id = document.folder_id

        # Update document
        document.folder_id = new_folder_id
        updated = await self.document_repo.update(document)

        # Update Qdrant metadata for all chunks
        chunk_list, _total = await self.chunk_repo.get_by_document(document_id, org_id, page_size=10000)
        chunk_ids = [
            chunk.embedding_id
            for chunk in chunk_list
            if chunk.embedding_id and not chunk.is_parent
        ]

        if chunk_ids:
            try:
                from app.platform.vector import get_vector_store
                vector_store = get_vector_store()

                qdrant_metadata = {
                    "collection_ids": [new_folder_id] if new_folder_id else [],
                    "collections": [new_folder.name] if new_folder else [],
                    "folder_owner_id": str(new_folder.owner_id) if new_folder and new_folder.owner_id else None,
                }

                await vector_store.update_metadata(
                    ids=chunk_ids,
                    metadata=qdrant_metadata,
                )

                logger.info(
                    "qdrant_metadata_updated",
                    document_id=document_id,
                    chunk_count=len(chunk_ids),
                    new_folder_id=new_folder_id,
                )
            except Exception as e:
                logger.error(
                    "qdrant_metadata_update_failed",
                    document_id=document_id,
                    error=str(e),
                )
                # Don't fail the whole operation - metadata can be fixed later

        self.event_bus.publish(
            DocumentMoved(
                document_id=document_id,
                old_folder_id=old_folder_id,
                new_folder_id=new_folder_id,
                new_folder_name=new_folder.name if new_folder else None,
                org_id=org_id,
                user_id=user_id,
            )
        )

        logger.info(
            "document_moved",
            document_id=document_id,
            old_folder_id=old_folder_id,
            new_folder_id=new_folder_id,
            user_id=user_id,
            org_id=org_id,
        )

        return updated

    async def bulk_move_documents(
        self,
        document_ids: List[str],
        folder_id: Optional[str],
        user_id: str,
        org_id: str,
    ) -> int:
        """
        Move multiple documents to a folder (or root if folder_id=None).

        Skips documents that don't exist or belong to a different org.
        Returns the count of successfully moved documents.
        """
        if folder_id is not None:
            folder = await self.collection_repo.get_by_id(folder_id, org_id)
            if not folder:
                raise NotFoundError(resource="Folder", id=folder_id)

        moved_count = 0
        for doc_id in document_ids:
            document = await self.document_repo.get_by_id(doc_id, org_id)
            if not document:
                logger.warning(f"bulk_move_skip doc_id={doc_id} reason=not_found")
                continue

            old_folder_id = document.folder_id
            document.folder_id = folder_id
            await self.document_repo.update(document)

            # Update Qdrant metadata
            chunk_list, _total = await self.chunk_repo.get_by_document(doc_id, org_id, page_size=10000)
            chunk_ids = [
                chunk.embedding_id
                for chunk in chunk_list
                if chunk.embedding_id and not chunk.is_parent
            ]

            if chunk_ids:
                try:
                    from app.platform.vector import get_vector_store
                    vector_store = get_vector_store()

                    if folder_id is not None:
                        folder_obj = await self.collection_repo.get_by_id(folder_id, org_id)
                        qdrant_metadata = {
                            "collection_ids": [folder_id],
                            "collections": [folder_obj.name] if folder_obj else [],
                            "folder_owner_id": str(folder_obj.owner_id) if folder_obj and folder_obj.owner_id else None,
                        }
                    else:
                        qdrant_metadata = {
                            "collection_ids": [],
                            "collections": [],
                            "folder_owner_id": None,
                        }

                    await vector_store.update_metadata(
                        ids=chunk_ids,
                        metadata=qdrant_metadata,
                    )
                except Exception as e:
                    logger.error(f"bulk_move_qdrant_failed doc_id={doc_id} error={e}")

            moved_count += 1

        logger.info(
            f"bulk_move_completed count={moved_count} total={len(document_ids)} "
            f"folder_id={folder_id} org_id={org_id}"
        )
        return moved_count
