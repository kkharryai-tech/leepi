"""
Documents module for Leepi.ai.

This module provides complete document management functionality:
- Document upload and storage
- Content extraction (PDF, Office, text, images)
- Text chunking for RAG
- Collections and tags for organization
- Processing status and statistics

Usage:
    from app.business.documents import (
        DocumentService,
        Document,
        DocumentChunk,
        DocumentUploadRequest,
        DocumentResponse,
    )
"""

# Models
from app.business.documents.models import (
    Document,
    DocumentChunk,
    DocumentCollection,
    DocumentTag,
    DocumentStatus,
    ChunkType,
)

# Schemas
from app.business.documents.schemas import (
    DocumentUploadRequest,
    DocumentUpdateRequest,
    DocumentListRequest,
    ChunkingConfigRequest,
    ReprocessRequest,
    BulkDeleteRequest,
    CollectionCreateRequest,
    CollectionUpdateRequest,
    CollectionDocumentsRequest,
    TagCreateRequest,
    DocumentResponse,
    DocumentChunkResponse,
    DocumentListResponse,
    ChunkListResponse,
    ProcessingStatusResponse,
    DocumentStatsResponse,
    UploadResponse,
    BulkDeleteResponse,
    CollectionResponse,
    CollectionListResponse,
    TagResponse,
    TagListResponse,
    MessageResponse,
    DocumentStatusEnum,
    ChunkingStrategyEnum,
)

# Service
from app.business.documents.service import (
    IDocumentService,
    DocumentService,
)

# Repository interfaces
from app.business.documents.repository import (
    IDocumentRepository,
    IDocumentChunkRepository,
    IDocumentCollectionRepository,
    IDocumentTagRepository,
    DocumentRepository,
    DocumentChunkRepository,
    DocumentCollectionRepository,
    DocumentTagRepository,
)

# Events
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
    DocumentTagged,
    DocumentUntagged,
    BulkDocumentsDeleted,
)

# Router
from app.business.documents.router import router

# Dependencies
from app.business.documents.dependencies import (
    get_document_service,
    get_document_repository,
    get_chunk_repository,
    get_collection_repository,
    get_tag_repository,
    get_storage_manager,
)

# Processors
from app.business.documents.processors import (
    ProcessorFactory,
    IDocumentProcessor,
    ExtractedContent,
    TextProcessor,
    PDFProcessor,
    OfficeProcessor,
    ImageProcessor,
)

# Chunking
from app.business.documents.chunking import (
    ChunkerFactory,
    IChunker,
    ChunkResult,
    RecursiveChunker,
    SemanticChunker,
)

# Storage
from app.business.documents.storage import DocumentStorageManager

__all__ = [
    # Models
    "Document",
    "DocumentChunk",
    "DocumentCollection",
    "DocumentTag",
    "DocumentStatus",
    "ChunkType",
    # Schemas - Requests
    "DocumentUploadRequest",
    "DocumentUpdateRequest",
    "DocumentListRequest",
    "ChunkingConfigRequest",
    "ReprocessRequest",
    "BulkDeleteRequest",
    "CollectionCreateRequest",
    "CollectionUpdateRequest",
    "CollectionDocumentsRequest",
    "TagCreateRequest",
    # Schemas - Responses
    "DocumentResponse",
    "DocumentChunkResponse",
    "DocumentListResponse",
    "ChunkListResponse",
    "ProcessingStatusResponse",
    "DocumentStatsResponse",
    "UploadResponse",
    "BulkDeleteResponse",
    "CollectionResponse",
    "CollectionListResponse",
    "TagResponse",
    "TagListResponse",
    "MessageResponse",
    # Schemas - Enums
    "DocumentStatusEnum",
    "ChunkingStrategyEnum",
    # Service
    "IDocumentService",
    "DocumentService",
    # Repositories
    "IDocumentRepository",
    "IDocumentChunkRepository",
    "IDocumentCollectionRepository",
    "IDocumentTagRepository",
    "DocumentRepository",
    "DocumentChunkRepository",
    "DocumentCollectionRepository",
    "DocumentTagRepository",
    # Events
    "DocumentUploaded",
    "DocumentProcessingStarted",
    "DocumentProcessed",
    "DocumentProcessingFailed",
    "DocumentDeleted",
    "DocumentReprocessed",
    "ChunksGenerated",
    "CollectionCreated",
    "CollectionDeleted",
    "DocumentAddedToCollection",
    "DocumentRemovedFromCollection",
    "TagCreated",
    "TagDeleted",
    "DocumentTagged",
    "DocumentUntagged",
    "BulkDocumentsDeleted",
    # Router
    "router",
    # Dependencies
    "get_document_service",
    "get_document_repository",
    "get_chunk_repository",
    "get_collection_repository",
    "get_tag_repository",
    "get_storage_manager",
    # Processors
    "ProcessorFactory",
    "IDocumentProcessor",
    "ExtractedContent",
    "TextProcessor",
    "PDFProcessor",
    "OfficeProcessor",
    "ImageProcessor",
    # Chunking
    "ChunkerFactory",
    "IChunker",
    "ChunkResult",
    "RecursiveChunker",
    "SemanticChunker",
    # Storage
    "DocumentStorageManager",
]
