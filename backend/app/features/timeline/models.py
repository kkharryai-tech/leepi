"""
SQLAlchemy models for the timeline module.

Models:
- DocumentVersion: Stores document content at specific points in time
- DocumentSnapshot: Named snapshots for important document states
- TimelineEntry: Activity log entries for document changes
"""

from datetime import datetime
from typing import Optional, List, Dict, Any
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
    JSON,
)
from sqlalchemy.orm import relationship, Mapped, mapped_column
from sqlalchemy.sql import func

from app.platform.database.base_model import (
    BaseModel,
    TenantAwareMixin,
    SoftDeleteMixin,
    AuditMixin,
)
from app.platform.database.connection import Base


class VersionType:
    """Version type constants."""
    AUTO = "auto"           # Automatic version on content change
    MANUAL = "manual"       # Manual save/checkpoint
    RESTORE = "restore"     # Created when restoring to previous version
    IMPORT = "import"       # Version from import/migration


class SnapshotType:
    """Snapshot type constants."""
    MANUAL = "manual"       # User-created snapshot
    AUTO = "auto"           # Automatic snapshot (e.g., daily backup)
    MILESTONE = "milestone" # Significant milestone snapshot


class TimelineEntryType:
    """Timeline entry type constants."""
    CREATED = "created"
    UPDATED = "updated"
    SNAPSHOT = "snapshot"
    RESTORED = "restored"
    DELETED = "deleted"
    REPROCESSED = "reprocessed"
    TAGGED = "tagged"
    MOVED = "moved"


class DocumentVersion(BaseModel, TenantAwareMixin, SoftDeleteMixin):
    """
    Document version model for storing document content at specific points in time.

    Each version represents the complete document state at that moment,
    enabling time travel and version comparison.

    Attributes:
        document_id: Reference to parent document
        version_number: Sequential version number (1, 2, 3, ...)
        version_type: Type of version (auto, manual, restore, import)
        content: Full text content of the document at this version
        content_hash: SHA256 hash for integrity and deduplication
        title: Document title at this version
        file_size: File size in bytes at this version
        word_count: Word count at this version
        page_count: Page count at this version (if applicable)
        change_summary: Brief description of what changed
        metadata_json: Additional metadata at this version
        is_current: Whether this is the current/active version
    """

    __tablename__ = "document_versions"

    # Parent reference
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Version identification
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    version_type: Mapped[str] = mapped_column(
        String(50),
        default=VersionType.AUTO,
        nullable=False,
    )

    # Content
    content: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # Full text content
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)

    # Document state at this version
    title: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    file_size: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    word_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    page_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Change tracking
    change_summary: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)

    # Additional metadata
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    # Status
    is_current: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # Relationships
    snapshots: Mapped[List["DocumentSnapshot"]] = relationship(
        "DocumentSnapshot",
        back_populates="version",
        cascade="all, delete-orphan",
    )
    timeline_entries: Mapped[List["TimelineEntry"]] = relationship(
        "TimelineEntry",
        back_populates="version",
        foreign_keys="TimelineEntry.version_id",
    )

    __table_args__ = (
        Index("idx_versions_document_number", "document_id", "version_number"),
        UniqueConstraint(
            "document_id",
            "version_number",
            name="uq_version_document_number",
        ),
        Index("idx_versions_org_document", "org_id", "document_id"),
        Index("idx_versions_content_hash", "org_id", "content_hash"),
        Index("idx_versions_current", "document_id", "is_current"),
    )

    @property
    def is_auto_version(self) -> bool:
        """Check if this is an automatic version."""
        return self.version_type == VersionType.AUTO

    @property
    def is_manual_version(self) -> bool:
        """Check if this is a manual version."""
        return self.version_type == VersionType.MANUAL

    @property
    def is_restore_version(self) -> bool:
        """Check if this version was created from a restore operation."""
        return self.version_type == VersionType.RESTORE

    def mark_as_current(self) -> None:
        """Mark this version as the current version."""
        self.is_current = True

    def mark_as_superseded(self) -> None:
        """Mark this version as superseded (no longer current)."""
        self.is_current = False


class DocumentSnapshot(BaseModel, TenantAwareMixin, SoftDeleteMixin):
    """
    Document snapshot model for named checkpoints.

    Snapshots are user-friendly named versions that can be easily
    restored. They reference a specific version.

    Attributes:
        document_id: Reference to parent document
        version_id: Reference to the version this snapshot captures
        name: User-friendly name for the snapshot
        description: Optional description
        snapshot_type: Type (manual, auto, milestone)
        is_protected: Whether this snapshot is protected from retention
    """

    __tablename__ = "document_snapshots"

    # Parent references
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    version_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("document_versions.id", ondelete="SET NULL"),
        nullable=True,  # Allow null if version is deleted
        index=True,
    )

    # Snapshot details
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    snapshot_type: Mapped[str] = mapped_column(
        String(50),
        default=SnapshotType.MANUAL,
        nullable=False,
    )

    # Protection from retention policies
    is_protected: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # Metadata
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    # Relationships
    version: Mapped[Optional["DocumentVersion"]] = relationship(
        "DocumentVersion",
        back_populates="snapshots",
    )

    __table_args__ = (
        Index("idx_snapshots_org_document", "org_id", "document_id"),
        UniqueConstraint(
            "document_id",
            "name",
            name="uq_snapshot_document_name",
        ),
    )

    @property
    def is_manual(self) -> bool:
        """Check if this is a manual snapshot."""
        return self.snapshot_type == SnapshotType.MANUAL

    @property
    def is_auto(self) -> bool:
        """Check if this is an automatic snapshot."""
        return self.snapshot_type == SnapshotType.AUTO

    @property
    def is_milestone(self) -> bool:
        """Check if this is a milestone snapshot."""
        return self.snapshot_type == SnapshotType.MILESTONE

    def protect(self) -> None:
        """Protect this snapshot from retention policies."""
        self.is_protected = True

    def unprotect(self) -> None:
        """Remove protection from this snapshot."""
        self.is_protected = False


class TimelineEntry(BaseModel, TenantAwareMixin):
    """
    Timeline entry model for document activity history.

    Tracks all significant events related to a document for
    the activity timeline display.

    Attributes:
        document_id: Reference to parent document
        entry_type: Type of entry (created, updated, snapshot, etc.)
        description: Human-readable description
        version_id: Reference to version (if applicable)
        snapshot_id: Reference to snapshot (if applicable)
        user_name: Name of user who performed the action
        user_avatar: Avatar URL of user
        metadata_json: Additional event metadata
    """

    __tablename__ = "timeline_entries"

    # Parent reference
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Entry type and description
    entry_type: Mapped[str] = mapped_column(String(50), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)

    # Related version/snapshot (optional)
    version_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("document_versions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    snapshot_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("document_snapshots.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    # User information for display
    user_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    user_avatar: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)

    # Additional metadata
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    # Relationships
    version: Mapped[Optional["DocumentVersion"]] = relationship(
        "DocumentVersion",
        back_populates="timeline_entries",
        foreign_keys=[version_id],
    )

    __table_args__ = (
        Index("idx_timeline_document_created", "document_id", "created_at"),
        Index("idx_timeline_org_document", "org_id", "document_id"),
        Index("idx_timeline_type", "document_id", "entry_type"),
    )

    @property
    def has_version(self) -> bool:
        """Check if this entry has an associated version."""
        return self.version_id is not None

    @property
    def has_snapshot(self) -> bool:
        """Check if this entry has an associated snapshot."""
        return self.snapshot_id is not None
