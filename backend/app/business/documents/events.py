"""
Domain events for the documents module.

These events are emitted when significant document-related actions occur
and can be consumed by other modules for cross-domain communication.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any, List

from app.platform.events import DomainEvent


@dataclass
class DocumentUploaded(DomainEvent):
    """
    Emitted when a document is uploaded.

    Subscribers might:
    - Trigger document processing
    - Update storage quotas
    - Track upload analytics
    """
    document_id: str = ""
    filename: str = ""
    file_type: str = ""
    file_size: int = 0
    mime_type: str = ""

    @property
    def event_type(self) -> str:
        return "document.uploaded"


@dataclass
class DocumentProcessingStarted(DomainEvent):
    """
    Emitted when document processing begins.

    Subscribers might:
    - Update processing queue metrics
    - Start processing timer
    """
    document_id: str = ""
    processor_type: str = ""

    @property
    def event_type(self) -> str:
        return "document.processing_started"


@dataclass
class DocumentProcessed(DomainEvent):
    """
    Emitted when document processing completes successfully.

    Subscribers might:
    - Trigger vector embedding generation
    - Update search index
    - Send notification to user
    - Track processing analytics
    """
    document_id: str = ""
    chunk_count: int = 0
    processing_time_ms: int = 0
    page_count: Optional[int] = None
    word_count: Optional[int] = None

    @property
    def event_type(self) -> str:
        return "document.processed"


@dataclass
class DocumentProcessingFailed(DomainEvent):
    """
    Emitted when document processing fails.

    Subscribers might:
    - Send error notification
    - Track failure analytics
    - Trigger retry logic
    """
    document_id: str = ""
    error: str = ""
    error_type: str = ""
    retry_count: int = 0

    @property
    def event_type(self) -> str:
        return "document.processing_failed"


@dataclass
class DocumentDeleted(DomainEvent):
    """
    Emitted when a document is deleted (soft delete).

    Subscribers might:
    - Remove from search index
    - Update storage quotas
    - Clean up vector embeddings
    """
    document_id: str = ""
    filename: str = ""
    was_processed: bool = False

    @property
    def event_type(self) -> str:
        return "document.deleted"


@dataclass
class DocumentReprocessed(DomainEvent):
    """
    Emitted when a document is reprocessed.

    Subscribers might:
    - Update search index
    - Regenerate embeddings
    """
    document_id: str = ""
    previous_chunk_count: int = 0
    new_chunk_count: int = 0
    reason: str = ""  # "config_change", "manual", "error_recovery"

    @property
    def event_type(self) -> str:
        return "document.reprocessed"


@dataclass
class ChunksGenerated(DomainEvent):
    """
    Emitted when chunks are created from a document.

    Subscribers might:
    - Trigger embedding generation
    - Update analytics
    """
    document_id: str = ""
    chunk_count: int = 0
    strategy: str = ""  # "recursive", "semantic"
    avg_tokens_per_chunk: float = 0.0
    total_tokens: int = 0

    @property
    def event_type(self) -> str:
        return "chunks.generated"


@dataclass
class CollectionCreated(DomainEvent):
    """
    Emitted when a document collection is created.

    Subscribers might:
    - Create default settings
    - Track organization analytics
    """
    collection_id: str = ""
    name: str = ""

    @property
    def event_type(self) -> str:
        return "collection.created"


@dataclass
class CollectionDeleted(DomainEvent):
    """
    Emitted when a document collection is deleted.
    """
    collection_id: str = ""
    name: str = ""
    document_count: int = 0

    @property
    def event_type(self) -> str:
        return "collection.deleted"


@dataclass
class DocumentAddedToCollection(DomainEvent):
    """
    Emitted when a document is added to a collection.
    """
    document_id: str = ""
    collection_id: str = ""
    collection_name: str = ""

    @property
    def event_type(self) -> str:
        return "document.added_to_collection"


@dataclass
class DocumentRemovedFromCollection(DomainEvent):
    """
    Emitted when a document is removed from a collection.
    """
    document_id: str = ""
    collection_id: str = ""
    collection_name: str = ""

    @property
    def event_type(self) -> str:
        return "document.removed_from_collection"


@dataclass
class TagCreated(DomainEvent):
    """
    Emitted when a document tag is created.
    """
    tag_id: str = ""
    name: str = ""

    @property
    def event_type(self) -> str:
        return "tag.created"


@dataclass
class TagDeleted(DomainEvent):
    """
    Emitted when a document tag is deleted.
    """
    tag_id: str = ""
    name: str = ""

    @property
    def event_type(self) -> str:
        return "tag.deleted"


@dataclass
class DocumentTagged(DomainEvent):
    """
    Emitted when a tag is added to a document.
    """
    document_id: str = ""
    tag_id: str = ""
    tag_name: str = ""

    @property
    def event_type(self) -> str:
        return "document.tagged"


@dataclass
class DocumentUntagged(DomainEvent):
    """
    Emitted when a tag is removed from a document.
    """
    document_id: str = ""
    tag_id: str = ""
    tag_name: str = ""

    @property
    def event_type(self) -> str:
        return "document.untagged"


@dataclass
class BulkDocumentsDeleted(DomainEvent):
    """
    Emitted when multiple documents are deleted at once.
    """
    document_ids: List[str] = field(default_factory=list)
    count: int = 0

    @property
    def event_type(self) -> str:
        return "documents.bulk_deleted"


@dataclass
class DocumentMoved(DomainEvent):
    """
    Emitted when a document is moved to a different folder.

    Subscribers might:
    - Update search index metadata
    - Track analytics for document organization
    - Update access permissions cache
    """
    document_id: str = ""
    old_folder_id: Optional[str] = None
    new_folder_id: str = ""
    new_folder_name: str = ""

    @property
    def event_type(self) -> str:
        return "document.moved"


@dataclass
class FolderCreated(DomainEvent):
    """
    Emitted when a folder (DocumentCollection) is created.

    Subscribers might:
    - Create default permissions
    - Track folder quota usage
    """
    folder_id: str = ""
    name: str = ""
    parent_id: Optional[str] = None
    owner_id: str = ""
    folder_type: str = ""

    @property
    def event_type(self) -> str:
        return "folder.created"


@dataclass
class FolderMoved(DomainEvent):
    """
    Emitted when a folder is moved to a different parent.

    Subscribers might:
    - Update materialized paths
    - Recalculate access permissions
    """
    folder_id: str = ""
    old_parent_id: Optional[str] = None
    new_parent_id: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "folder.moved"


@dataclass
class FolderDeleted(DomainEvent):
    """
    Emitted when a folder is deleted.

    Subscribers might:
    - Clean up child folders and documents
    - Update quota usage
    """
    folder_id: str = ""
    name: str = ""
    document_count: int = 0

    @property
    def event_type(self) -> str:
        return "folder.deleted"
