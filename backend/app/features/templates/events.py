"""
Domain events for the templates module.

Defines events emitted during template operations.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any

from app.platform.events.base import DomainEvent


@dataclass
class TemplateCreated(DomainEvent):
    """Emitted when a new template is created."""

    template_id: str = ""
    name: str = ""
    category_id: Optional[str] = None
    has_variables: bool = False
    variable_count: int = 0

    @property
    def event_type(self) -> str:
        return "template.created"


@dataclass
class TemplateUpdated(DomainEvent):
    """Emitted when a template is updated."""

    template_id: str = ""
    changes: Dict[str, Any] = field(default_factory=dict)
    new_version: int = 0
    content_changed: bool = False

    @property
    def event_type(self) -> str:
        return "template.updated"


@dataclass
class TemplateDeleted(DomainEvent):
    """Emitted when a template is deleted."""

    template_id: str = ""
    name: str = ""

    @property
    def event_type(self) -> str:
        return "template.deleted"


@dataclass
class TemplateRendered(DomainEvent):
    """Emitted when a template is rendered."""

    template_id: str = ""
    variables_used: List[str] = field(default_factory=list)
    render_time_ms: int = 0
    success: bool = True
    error_message: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "template.rendered"


@dataclass
class TemplateVersionCreated(DomainEvent):
    """Emitted when a new template version is created."""

    template_id: str = ""
    version_number: int = 0
    change_summary: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "template.version_created"


@dataclass
class TemplateShared(DomainEvent):
    """Emitted when a template is shared (published/unpublished)."""

    template_id: str = ""
    is_public: bool = False

    @property
    def event_type(self) -> str:
        return "template.shared"


@dataclass
class TemplateCloned(DomainEvent):
    """Emitted when a template is cloned."""

    source_template_id: str = ""
    new_template_id: str = ""
    source_org_id: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "template.cloned"


@dataclass
class TemplateVersionRestored(DomainEvent):
    """Emitted when a template is restored to a previous version."""

    template_id: str = ""
    restored_version: int = 0
    new_version: int = 0

    @property
    def event_type(self) -> str:
        return "template.version_restored"


@dataclass
class CategoryCreated(DomainEvent):
    """Emitted when a template category is created."""

    category_id: str = ""
    name: str = ""

    @property
    def event_type(self) -> str:
        return "template.category_created"


@dataclass
class CategoryDeleted(DomainEvent):
    """Emitted when a template category is deleted."""

    category_id: str = ""
    name: str = ""

    @property
    def event_type(self) -> str:
        return "template.category_deleted"
