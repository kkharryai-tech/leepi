"""
Domain events for the Diff module.

Events are emitted during diff operations for:
- Cross-module communication
- Analytics tracking
- Audit logging
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any
from uuid import UUID

from app.platform.events import DomainEvent


@dataclass
class DiffCreated(DomainEvent):
    """
    Emitted when a diff operation is completed.

    Used for:
    - Analytics tracking
    - Audit logging
    - Notification triggers
    """

    diff_id: str = ""
    diff_type: str = ""  # text, semantic, structured
    source_type: str = ""  # raw, document, version
    additions: int = 0
    deletions: int = 0
    modifications: int = 0
    similarity_score: Optional[float] = None

    @property
    def event_type(self) -> str:
        return "diff.created"


@dataclass
class DocumentsCompared(DomainEvent):
    """
    Emitted when two documents are compared.

    Used for:
    - Document relationship tracking
    - Version history
    """

    diff_id: str = ""
    original_document_id: str = ""
    modified_document_id: str = ""
    diff_type: str = ""
    similarity_score: Optional[float] = None
    changes_count: int = 0

    @property
    def event_type(self) -> str:
        return "diff.documents_compared"


@dataclass
class VersionsCompared(DomainEvent):
    """
    Emitted when two versions of a document are compared.

    Used for:
    - Version history tracking
    - Change analytics
    """

    diff_id: str = ""
    document_id: str = ""
    version_1: int = 0
    version_2: int = 0
    diff_type: str = ""
    changes_count: int = 0

    @property
    def event_type(self) -> str:
        return "diff.versions_compared"


@dataclass
class DiffSessionCreated(DomainEvent):
    """
    Emitted when a diff session is created.
    """

    session_id: str = ""
    name: str = ""
    document_count: int = 0

    @property
    def event_type(self) -> str:
        return "diff.session_created"


@dataclass
class DiffSessionUpdated(DomainEvent):
    """
    Emitted when a diff session is updated.
    """

    session_id: str = ""
    changes: Dict[str, Any] = field(default_factory=dict)

    @property
    def event_type(self) -> str:
        return "diff.session_updated"


@dataclass
class DiffSessionDeleted(DomainEvent):
    """
    Emitted when a diff session is deleted.
    """

    session_id: str = ""
    name: str = ""

    @property
    def event_type(self) -> str:
        return "diff.session_deleted"


@dataclass
class DiffHistoryCleared(DomainEvent):
    """
    Emitted when a user's diff history is cleared.
    """

    deleted_count: int = 0

    @property
    def event_type(self) -> str:
        return "diff.history_cleared"
