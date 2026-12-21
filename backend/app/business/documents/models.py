"""
SQLAlchemy models for the documents module.

Models:
- Document: Main document entity with processing status
- DocumentChunk: Text chunks extracted from documents
- DocumentCollection: Collections for organizing documents
- DocumentTag: Tags for categorizing documents
- DocumentCollectionMember: Association table for document-collection relationship
- DocumentTagAssociation: Association table for document-tag relationship
"""

from datetime import datetime
from typing import Any, Dict, Optional, List
from uuid import uuid4

from sqlalchemy import (
    String,
    Text,
    Integer,
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    UniqueConstraint,
    Table,
    Column,
    JSON,
)
from sqlalchemy.orm import relationship, Mapped, mapped_column
from sqlalchemy.sql import func

from app.platform.database.base_model import (
    BaseModel,
    TenantAwareMixin,
    SoftDeleteMixin,
    AuditMixin,
    TimestampMixin,
)
from app.platform.database.connection import Base


# Association table for document-collection many-to-many relationship
document_collection_members = Table(
    "document_collection_members",
    Base.metadata,
    Column("id", String(36), primary_key=True, default=lambda: str(uuid4())),
    Column(
        "document_id",
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    ),
    Column(
        "collection_id",
        String(36),
        ForeignKey("document_collections.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    ),
    Column(
        "added_at",
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    ),
    Column(
        "added_by_id",
        String(36),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    ),
    UniqueConstraint("document_id", "collection_id", name="uq_doc_collection"),
)


# Association table for document-tag many-to-many relationship
document_tag_associations = Table(
    "document_tag_associations",
    Base.metadata,
    Column("id", String(36), primary_key=True, default=lambda: str(uuid4())),
    Column(
        "document_id",
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    ),
    Column(
        "tag_id",
        String(36),
        ForeignKey("document_tags.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    ),
    Column(
        "added_at",
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    ),
    UniqueConstraint("document_id", "tag_id", name="uq_doc_tag"),
)


class DocumentStatus:
    """Document processing status constants."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class Document(BaseModel, TenantAwareMixin, SoftDeleteMixin, AuditMixin):
    """
    Document model for storing uploaded files and their metadata.

    Attributes:
        title: Display title for the document
        filename: Original filename of the uploaded file
        file_type: File extension (pdf, docx, txt, etc.)
        file_size: File size in bytes
        mime_type: MIME type of the file
        storage_path: Path to the file in storage (S3/local)
        storage_provider: Storage backend (local, s3)
        status: Processing status (pending, processing, completed, failed)
        processing_error: Error message if processing failed
        processing_started_at: When processing began
        processing_completed_at: When processing finished
        page_count: Number of pages (for PDFs, etc.)
        word_count: Approximate word count
        language: Detected language code (ISO 639-1)
        metadata_json: Additional extracted metadata
    """

    __tablename__ = "documents"

    # Core fields
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    filename: Mapped[str] = mapped_column(String(500), nullable=False)
    file_type: Mapped[str] = mapped_column(String(50), nullable=False)
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    mime_type: Mapped[str] = mapped_column(String(100), nullable=False)

    # Storage
    storage_path: Mapped[str] = mapped_column(String(1000), nullable=False)
    storage_provider: Mapped[str] = mapped_column(String(50), default="local", nullable=False)

    # Source tracking (file upload, URL, or YouTube)
    source_type: Mapped[str] = mapped_column(String(20), default="file", nullable=False)
    source_url: Mapped[Optional[str]] = mapped_column(String(2000), nullable=True)

    # Processing status
    status: Mapped[str] = mapped_column(
        String(50),
        default=DocumentStatus.PENDING,
        nullable=False,
    )
    processing_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    processing_started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    processing_completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Metadata
    page_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    word_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    language: Mapped[Optional[str]] = mapped_column(String(10), nullable=True)
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    # Chunking version (v1=legacy 1000/200, v2=two-stage 1200+300)
    chunking_version: Mapped[str] = mapped_column(String(10), default="v2", nullable=False)

    # Document intelligence (LLM-generated during upload)
    auto_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    detected_vertical: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    document_type: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)

    # Content hash for deduplication (SHA-256, 64 hex chars)
    content_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)

    # Primary folder (NEW: for folder hierarchy/sharing)
    # This is the ONE folder where the document lives
    # The many-to-many `collections` relationship is kept for backward compatibility
    folder_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("document_collections.id", ondelete="RESTRICT"),
        nullable=True,  # Nullable during migration, then populated
        index=True,
    )

    # Relationships - using selectin for async compatibility
    folder: Mapped[Optional["DocumentCollection"]] = relationship(
        "DocumentCollection",
        foreign_keys="[Document.folder_id]",
        lazy="selectin",
    )
    chunks: Mapped[List["DocumentChunk"]] = relationship(
        "DocumentChunk",
        back_populates="document",
        cascade="all, delete-orphan",
        lazy="selectin",
    )
    collections: Mapped[List["DocumentCollection"]] = relationship(
        "DocumentCollection",
        secondary=document_collection_members,
        back_populates="documents",
        lazy="selectin",
    )
    tags: Mapped[List["DocumentTag"]] = relationship(
        "DocumentTag",
        secondary=document_tag_associations,
        back_populates="documents",
        lazy="selectin",
    )

    # Additional indexes
    __table_args__ = (
        Index("idx_documents_org_status", "org_id", "status"),
        Index("idx_documents_org_file_type", "org_id", "file_type"),
        Index("idx_documents_org_created", "org_id", "created_at"),
        Index("idx_documents_title_search", "org_id", "title"),
        Index("idx_documents_org_user", "org_id", "created_by_id"),
    )

    @property
    def is_processed(self) -> bool:
        """Check if document has been processed."""
        return self.status == DocumentStatus.COMPLETED

    @property
    def is_processing(self) -> bool:
        """Check if document is currently being processed."""
        return self.status == DocumentStatus.PROCESSING

    @property
    def is_failed(self) -> bool:
        """Check if document processing failed."""
        return self.status == DocumentStatus.FAILED

    @property
    def chunk_count(self) -> int:
        """Get the number of chunks for this document."""
        return len(self.chunks) if self.chunks else 0

    @property
    def processing_time_ms(self) -> Optional[int]:
        """Calculate processing time in milliseconds."""
        if self.processing_started_at and self.processing_completed_at:
            delta = self.processing_completed_at - self.processing_started_at
            return int(delta.total_seconds() * 1000)
        return None

    def start_processing(self) -> None:
        """Mark document as processing."""
        self.status = DocumentStatus.PROCESSING
        self.processing_started_at = datetime.utcnow()
        self.processing_error = None

    def complete_processing(
        self,
        page_count: Optional[int] = None,
        word_count: Optional[int] = None,
        language: Optional[str] = None,
    ) -> None:
        """Mark document as successfully processed."""
        self.status = DocumentStatus.COMPLETED
        self.processing_completed_at = datetime.utcnow()
        if page_count is not None:
            self.page_count = page_count
        if word_count is not None:
            self.word_count = word_count
        if language is not None:
            self.language = language

    def fail_processing(self, error: str) -> None:
        """Mark document as failed processing."""
        self.status = DocumentStatus.FAILED
        self.processing_error = error
        self.processing_completed_at = datetime.utcnow()

    def reset_for_reprocessing(self) -> None:
        """Reset document for reprocessing."""
        self.status = DocumentStatus.PENDING
        self.processing_error = None
        self.processing_started_at = None
        self.processing_completed_at = None


class ChunkType:
    """Chunk type constants."""
    TEXT = "text"
    TABLE = "table"
    IMAGE_CAPTION = "image_caption"
    HEADING = "heading"
    CODE = "code"
    SUMMARY = "summary"


class DocumentChunk(BaseModel, TenantAwareMixin):
    """
    Document chunk model for storing text segments.

    Each chunk represents a segment of the document that can be
    independently embedded and retrieved during search.

    Attributes:
        document_id: Reference to parent document
        content: Text content of the chunk
        content_hash: SHA256 hash for deduplication
        chunk_index: Order of chunk within document
        start_page: Starting page number (if applicable)
        end_page: Ending page number (if applicable)
        start_char: Starting character position in original text
        end_char: Ending character position in original text
        chunk_type: Type of content (text, table, image_caption, etc.)
        chunking_strategy: Strategy used (recursive, semantic)
        token_count: Number of tokens in the chunk
        embedding_id: ID in vector store
        embedding_model: Model used for embedding
    """

    __tablename__ = "document_chunks"

    # Parent reference
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Content
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)

    # Position within document
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    start_page: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    end_page: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    start_char: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    end_char: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Chunking metadata
    chunk_type: Mapped[str] = mapped_column(String(50), default=ChunkType.TEXT, nullable=False)
    chunking_strategy: Mapped[str] = mapped_column(String(50), nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)

    # Vector embedding reference
    embedding_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    embedding_model: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    # Additional metadata
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    # Two-stage chunking (V2)
    chunking_version: Mapped[str] = mapped_column(String(10), default="v1", nullable=False)
    is_parent: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    parent_chunk_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("document_chunks.id", ondelete="CASCADE"),
        nullable=True,
    )
    child_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    # Relationships
    document: Mapped["Document"] = relationship(
        "Document",
        back_populates="chunks",
    )
    children: Mapped[List["DocumentChunk"]] = relationship(
        "DocumentChunk",
        back_populates="parent",
        foreign_keys="[DocumentChunk.parent_chunk_id]",
        lazy="selectin",
    )
    parent: Mapped[Optional["DocumentChunk"]] = relationship(
        "DocumentChunk",
        back_populates="children",
        remote_side="DocumentChunk.id",
        foreign_keys="[DocumentChunk.parent_chunk_id]",
        lazy="selectin",
    )

    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "chunk_index",
            name="uq_chunk_document_index",
        ),
        Index("idx_chunks_org_embedding", "org_id", "embedding_id"),
        Index("idx_chunks_parent", "parent_chunk_id"),
    )

    @property
    def has_embedding(self) -> bool:
        """Check if chunk has been embedded."""
        return self.embedding_id is not None


class FolderType:
    """Folder type constants."""
    PERSONAL = "personal"  # User's personal folder (one per user)
    CUSTOM = "custom"      # User-created folders


class DocumentCollection(BaseModel, TenantAwareMixin, SoftDeleteMixin):
    """
    Collection/Folder model for organizing documents.

    Collections allow users to group related documents together
    for easier management and filtered queries. Supports hierarchical
    nesting with materialized path pattern.

    Attributes:
        name: Display name of the collection
        description: Optional description
        color: Hex color code for UI display
        icon: Icon identifier for UI display
        is_default: Whether this is the default collection
        parent_id: Reference to parent folder (None for root folders)
        owner_id: User who owns this folder
        folder_type: "personal" or "custom"
        path: Materialized path e.g. "/root-id/child-id/grandchild-id"
        depth: Pre-computed nesting depth for quota checks
    """

    __tablename__ = "document_collections"

    # Core fields
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    color: Mapped[Optional[str]] = mapped_column(String(7), nullable=True)  # Hex color like #FF5733
    icon: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)  # Icon name/id
    is_default: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # Folder hierarchy fields (NEW)
    parent_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("document_collections.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    owner_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True,  # Nullable during migration, will be populated
        index=True,
    )
    folder_type: Mapped[str] = mapped_column(
        String(20),
        default=FolderType.CUSTOM,
        nullable=False,
    )
    path: Mapped[str] = mapped_column(
        Text,
        default="",
        nullable=False,
    )
    depth: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )

    # Relationships - using selectin for async compatibility
    documents: Mapped[List["Document"]] = relationship(
        "Document",
        secondary=document_collection_members,
        back_populates="collections",
        lazy="selectin",
    )

    # Folder hierarchy relationships
    children: Mapped[List["DocumentCollection"]] = relationship(
        "DocumentCollection",
        back_populates="parent_folder",
        foreign_keys="[DocumentCollection.parent_id]",
        lazy="selectin",
    )
    parent_folder: Mapped[Optional["DocumentCollection"]] = relationship(
        "DocumentCollection",
        back_populates="children",
        remote_side="DocumentCollection.id",
        foreign_keys="[DocumentCollection.parent_id]",
    )

    __table_args__ = (
        Index("idx_collections_org_name", "org_id", "name"),
        UniqueConstraint("org_id", "parent_id", "name", "owner_id", name="uq_folder_parent_name_owner"),
        Index("idx_collections_path", "path"),
        Index("idx_collections_type", "org_id", "folder_type"),
    )

    @property
    def document_count(self) -> int:
        """Get number of documents in collection."""
        return len(self.documents) if self.documents else 0

    @property
    def is_root(self) -> bool:
        """Check if this folder is a root folder (no parent)."""
        return self.parent_id is None

    @property
    def is_personal(self) -> bool:
        """Check if this is a personal folder."""
        return self.folder_type == FolderType.PERSONAL

    def get_ancestors_from_path(self) -> List[str]:
        """Parse materialized path to get ancestor folder IDs."""
        if not self.path:
            return []
        return [id for id in self.path.split("/") if id]


class DocumentTag(BaseModel, TenantAwareMixin):
    """
    Tag model for categorizing documents.

    Tags provide a flexible labeling system for documents,
    allowing cross-cutting categorization.

    Attributes:
        name: Tag name (unique per organization)
        color: Hex color code for UI display
    """

    __tablename__ = "document_tags"

    # Core fields
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    color: Mapped[Optional[str]] = mapped_column(String(7), nullable=True)  # Hex color like #FF5733

    # Relationships - using selectin for async compatibility
    documents: Mapped[List["Document"]] = relationship(
        "Document",
        secondary=document_tag_associations,
        back_populates="tags",
        lazy="selectin",
    )

    __table_args__ = (
        UniqueConstraint("org_id", "name", name="uq_tag_org_name"),
    )

    @property
    def document_count(self) -> int:
        """Get number of documents with this tag."""
        return len(self.documents) if self.documents else 0
