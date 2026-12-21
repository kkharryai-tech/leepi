"""
Template models for the templates module.

Defines the database models for templates, versions, and categories.
"""

from datetime import datetime
from typing import Optional, List, Any, Dict
from uuid import uuid4

from sqlalchemy import (
    String,
    Text,
    Boolean,
    Integer,
    DateTime,
    ForeignKey,
    Index,
    JSON,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship, Mapped, mapped_column
from sqlalchemy.sql import func

from app.platform.database.connection import Base
from app.platform.database.base_model import (
    TimestampMixin,
    TenantAwareMixin,
    SoftDeleteMixin,
    AuditMixin,
)


class Template(Base, TimestampMixin, TenantAwareMixin, SoftDeleteMixin, AuditMixin):
    """
    Template model for storing reusable prompt templates.

    Templates support Jinja2 syntax for variable interpolation and can be
    organized into categories. They support versioning for change tracking.
    """

    __tablename__ = "templates"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )

    # Core fields
    name: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )
    description: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )
    content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    # Organization
    category_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("template_categories.id", ondelete="SET NULL"),
        nullable=True,
    )

    # Sharing
    is_public: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )

    # Template configuration (JSON fields)
    variables: Mapped[List[Any]] = mapped_column(
        JSON,
        default=list,
        nullable=False,
    )
    tags: Mapped[List[Any]] = mapped_column(
        JSON,
        default=list,
        nullable=False,
    )
    metadata_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        JSON,
        default=dict,
        nullable=True,
    )

    # Relationships
    category: Mapped[Optional["TemplateCategory"]] = relationship(
        "TemplateCategory",
        back_populates="templates",
        lazy="joined",
    )
    versions: Mapped[List["TemplateVersion"]] = relationship(
        "TemplateVersion",
        back_populates="template",
        lazy="selectin",
        order_by="desc(TemplateVersion.version_number)",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        Index("ix_templates_org_public", "org_id", "is_public"),
        Index("ix_templates_org_category", "org_id", "category_id"),
        Index("ix_templates_org_created", "org_id", "created_at"),
        UniqueConstraint("org_id", "name", name="uq_template_org_name"),
    )

    def __str__(self) -> str:
        """String representation."""
        return f"Template(id={self.id}, name={self.name})"

    def __repr__(self) -> str:
        """Detailed representation."""
        return f"<Template(id={self.id}, name={self.name}, org_id={self.org_id})>"

    @property
    def variable_names(self) -> List[str]:
        """Get list of variable names."""
        if not self.variables:
            return []
        return [v.get("name", "") for v in self.variables if v.get("name")]

    @property
    def required_variables(self) -> List[str]:
        """Get list of required variable names."""
        if not self.variables:
            return []
        return [
            v.get("name", "")
            for v in self.variables
            if v.get("required", False) and v.get("name")
        ]


class TemplateVersion(Base, TimestampMixin):
    """
    Template version for tracking template history.

    Each time a template is updated, a new version is created to preserve
    the history and allow rollback.
    """

    __tablename__ = "template_versions"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )

    # Tenant isolation
    org_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # Parent template
    template_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("templates.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Creator
    created_by_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )

    # Version info
    version_number: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    # Snapshot of content at this version
    content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )
    variables: Mapped[List[Any]] = mapped_column(
        JSON,
        default=list,
        nullable=False,
    )

    # Change tracking
    change_summary: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
    )

    # Relationship to parent template
    template: Mapped["Template"] = relationship(
        "Template",
        back_populates="versions",
    )

    __table_args__ = (
        UniqueConstraint(
            "template_id", "version_number", name="uq_template_version_number"
        ),
    )

    def __str__(self) -> str:
        """String representation."""
        return f"TemplateVersion(template_id={self.template_id}, version={self.version_number})"

    def __repr__(self) -> str:
        """Detailed representation."""
        return f"<TemplateVersion(id={self.id}, template_id={self.template_id}, version={self.version_number})>"


class TemplateCategory(Base, TimestampMixin, TenantAwareMixin, SoftDeleteMixin):
    """
    Template category for organizing templates.

    Categories help users organize their templates into logical groups.
    """

    __tablename__ = "template_categories"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )

    # Core fields
    name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )
    description: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )

    # Visual customization
    color: Mapped[str] = mapped_column(
        String(7),  # Hex color like #FF5733
        default="#6B7280",
        nullable=False,
    )
    icon: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
    )

    # Ordering
    sort_order: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )

    # Relationships
    templates: Mapped[List["Template"]] = relationship(
        "Template",
        back_populates="category",
        lazy="dynamic",
    )

    __table_args__ = (
        Index("ix_template_categories_org_sort", "org_id", "sort_order"),
        UniqueConstraint("org_id", "name", name="uq_category_org_name"),
    )

    def __str__(self) -> str:
        """String representation."""
        return f"TemplateCategory(id={self.id}, name={self.name})"

    def __repr__(self) -> str:
        """Detailed representation."""
        return f"<TemplateCategory(id={self.id}, name={self.name}, org_id={self.org_id})>"
