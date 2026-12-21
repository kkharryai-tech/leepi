"""
Base model mixins for SQLAlchemy models.

Provides reusable mixins for common patterns:
- TenantAwareMixin: Multi-tenancy support with org_id isolation
- SoftDeleteMixin: Soft delete support (never hard delete user data)
- AuditMixin: Track who modified records
- TimestampMixin: Created/updated timestamps
"""

from datetime import datetime
from typing import Optional
from uuid import uuid4

from sqlalchemy import String, DateTime, Boolean, Integer, ForeignKey, Index
from sqlalchemy.sql import func
from sqlalchemy.ext.declarative import declared_attr
from sqlalchemy.orm import Mapped, mapped_column

from app.platform.database.connection import Base


class TimestampMixin:
    """Mixin for created_at and updated_at timestamps."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=True,
    )


class TenantAwareMixin:
    """
    Multi-tenancy mixin for organization-scoped models.

    All business models must inherit this for proper data isolation.
    The org_id column is indexed and required for all queries.
    """

    @declared_attr
    def org_id(cls) -> Mapped[str]:
        return mapped_column(
            String(36),
            ForeignKey("organizations.id", ondelete="CASCADE"),
            nullable=False,
        )

    @declared_attr
    def created_by_id(cls) -> Mapped[Optional[str]]:
        return mapped_column(
            String(36),
            ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        )

    # NOTE: The mixin's __table_args__ was removed because every child
    # class defines its own __table_args__ which silently overrides the
    # mixin's @declared_attr. Each model explicitly declares its own
    # composite indexes in its __table_args__.


class SoftDeleteMixin:
    """
    Soft delete mixin - never hard delete user data.

    Records are marked as deleted but remain in the database.
    All queries should filter by is_deleted=False.
    """

    is_deleted: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )
    deleted_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    @declared_attr
    def deleted_by_id(cls) -> Mapped[Optional[str]]:
        return mapped_column(
            String(36),
            ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        )

    def soft_delete(self, user_id: Optional[str] = None) -> None:
        """Mark this record as deleted."""
        self.is_deleted = True
        self.deleted_at = datetime.utcnow()
        if user_id:
            self.deleted_by_id = user_id

    def restore(self) -> None:
        """Restore a soft-deleted record."""
        self.is_deleted = False
        self.deleted_at = None
        self.deleted_by_id = None


class AuditMixin:
    """
    Audit mixin for tracking modifications.

    Tracks who last updated the record and maintains a version counter.
    """

    @declared_attr
    def updated_by_id(cls) -> Mapped[Optional[str]]:
        return mapped_column(
            String(36),
            ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        )

    version: Mapped[int] = mapped_column(
        Integer,
        default=1,
        nullable=False,
    )

    def increment_version(self, user_id: Optional[str] = None) -> None:
        """Increment the version counter and set updated_by."""
        self.version += 1
        if user_id:
            self.updated_by_id = user_id


class BaseModel(Base, TimestampMixin):
    """
    Abstract base model with ID and timestamps.

    All models should inherit from this or its extended versions.
    """

    __abstract__ = True

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )


class TenantBaseModel(BaseModel, TenantAwareMixin, SoftDeleteMixin, AuditMixin):
    """
    Full-featured base model for tenant-aware entities.

    Includes: ID, timestamps, multi-tenancy, soft delete, and auditing.
    Use this for most business domain models.
    """

    __abstract__ = True
