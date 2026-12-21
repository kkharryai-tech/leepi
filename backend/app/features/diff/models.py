"""
SQLAlchemy models for the Diff module.

Models for storing diff results, sessions, and snapshots.
"""

from typing import Any, Dict, List, Optional

from sqlalchemy import (
    String,
    Text,
    Integer,
    Float,
    ForeignKey,
    Index,
    JSON,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.platform.database.base_model import (
    BaseModel,
    TenantBaseModel,
    TenantAwareMixin,
    SoftDeleteMixin,
    TimestampMixin,
)
from app.platform.database.connection import Base


class DiffResult(BaseModel, TenantAwareMixin):
    """
    Stores the result of a diff comparison.

    Tracks diff operations including:
    - Raw text comparisons
    - Document comparisons
    - Version comparisons
    """

    __tablename__ = "diff_results"

    # Diff type: text, semantic, structured
    diff_type: Mapped[str] = mapped_column(String(50), nullable=False)

    # Source type: raw, document, version
    source_type: Mapped[str] = mapped_column(String(50), nullable=False)

    # Original content
    original_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    original_document_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        nullable=True,
        index=True,
    )
    original_version: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Modified content
    modified_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    modified_document_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        nullable=True,
        index=True,
    )
    modified_version: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Diff output
    diff_format: Mapped[str] = mapped_column(String(50), default="unified")  # unified, side_by_side, html
    diff_output: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # The actual diff content

    # Statistics
    additions: Mapped[int] = mapped_column(Integer, default=0)
    deletions: Mapped[int] = mapped_column(Integer, default=0)
    modifications: Mapped[int] = mapped_column(Integer, default=0)
    similarity_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)  # 0.0 to 1.0

    # Options used
    options: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)

    # Session reference (optional)
    session_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("diff_sessions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    __table_args__ = (
        Index("idx_diff_results_org_type", "org_id", "diff_type"),
        Index("idx_diff_results_org_created", "org_id", "created_at"),
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "id": self.id,
            "diff_type": self.diff_type,
            "source_type": self.source_type,
            "diff_format": self.diff_format,
            "additions": self.additions,
            "deletions": self.deletions,
            "modifications": self.modifications,
            "similarity_score": self.similarity_score,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class DiffSession(TenantBaseModel):
    """
    Groups multiple diff operations together.

    Useful for comparing multiple documents or tracking
    a series of related comparisons.
    """

    __tablename__ = "diff_sessions"

    # Session metadata
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Documents in this session
    document_ids: Mapped[List[Any]] = mapped_column(JSON, default=list)  # List of document IDs

    # Results in this session
    results = relationship(
        "DiffResult",
        backref="session",
        foreign_keys="DiffResult.session_id",
        lazy="selectin",
    )

    __table_args__ = (
        Index("idx_diff_sessions_org_name", "org_id", "name"),
    )


class DiffSnapshot(BaseModel, TenantAwareMixin):
    """
    Stores a snapshot of content for diff comparison.

    Used to capture content at a specific point in time
    for later comparison.
    """

    __tablename__ = "diff_snapshots"

    # Source reference (document_id is a soft reference, no FK constraint)
    document_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        nullable=True,
    )
    source_type: Mapped[str] = mapped_column(String(50), nullable=False)  # document, raw

    # Content
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)  # SHA-256 hash

    # Metadata
    version: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    label: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    __table_args__ = (
        Index("idx_diff_snapshots_org_doc", "org_id", "document_id"),
    )
