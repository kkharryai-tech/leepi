"""
SQLAlchemy models for the sharing module.

Models:
- FolderShare: Represents a folder shared with a user
"""

from typing import Optional, TYPE_CHECKING
from sqlalchemy import (
    String,
    ForeignKey,
    Index,
    UniqueConstraint,
    CheckConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.platform.database.base_model import (
    BaseModel,
    TenantAwareMixin,
    SoftDeleteMixin,
)

if TYPE_CHECKING:
    from app.business.documents.models import DocumentCollection
    from app.identity.users.models import User


class SharePermission:
    """Share permission level constants."""
    VIEWER = "viewer"   # Can view folder and documents
    EDITOR = "editor"   # Can add/remove documents, create subfolders


class FolderShare(BaseModel, TenantAwareMixin, SoftDeleteMixin):
    """
    Represents a folder shared with a user.

    This model tracks sharing relationships between folders and users,
    including who shared it, with what permission level, and audit trail
    for revocation.

    Timestamps available:
    - created_at (BaseModel): When share was created
    - updated_at (BaseModel): When permission was last changed
    - deleted_at (SoftDeleteMixin): When share was revoked

    Attributes:
        folder_id: Reference to the shared folder (DocumentCollection)
        shared_with_user_id: User who received access
        shared_by_user_id: User who granted access (folder owner)
        permission: Access level ("viewer" or "editor")
        revoked_by_user_id: User who revoked access (for audit)
    """

    __tablename__ = "folder_shares"

    # Core fields
    folder_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("document_collections.id", ondelete="CASCADE"),
        nullable=False,
    )
    shared_with_user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    shared_by_user_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,  # Nullable if sharer is deleted
        index=True,
    )
    permission: Mapped[str] = mapped_column(
        String(20),
        default=SharePermission.VIEWER,
        nullable=False,
    )

    # Audit trail for revocation
    revoked_by_user_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )

    # Relationships
    folder: Mapped["DocumentCollection"] = relationship(
        "DocumentCollection",
        foreign_keys="[FolderShare.folder_id]",
        lazy="selectin",
    )
    shared_with: Mapped["User"] = relationship(
        "User",
        foreign_keys="[FolderShare.shared_with_user_id]",
        lazy="selectin",
    )
    shared_by: Mapped[Optional["User"]] = relationship(
        "User",
        foreign_keys="[FolderShare.shared_by_user_id]",
        lazy="selectin",
    )
    revoked_by: Mapped[Optional["User"]] = relationship(
        "User",
        foreign_keys="[FolderShare.revoked_by_user_id]",
        lazy="selectin",
    )

    __table_args__ = (
        # One active share per folder-user pair (soft delete allows reactivation)
        UniqueConstraint(
            "folder_id",
            "shared_with_user_id",
            name="uq_folder_share_active",
        ),
        # Ensure valid permission values
        CheckConstraint(
            "permission IN ('viewer', 'editor')",
            name="ck_folder_share_permission",
        ),
    )

    @property
    def is_viewer(self) -> bool:
        """Check if share grants viewer access."""
        return self.permission == SharePermission.VIEWER

    @property
    def is_editor(self) -> bool:
        """Check if share grants editor access."""
        return self.permission == SharePermission.EDITOR

    @property
    def is_revoked(self) -> bool:
        """Check if share has been revoked (soft deleted)."""
        return self.is_deleted
