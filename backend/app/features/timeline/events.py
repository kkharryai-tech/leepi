"""
Domain events for the timeline module.

These events are emitted when significant timeline-related actions occur
and can be consumed by other modules for cross-domain communication.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List

from app.platform.events import DomainEvent


@dataclass
class VersionCreated(DomainEvent):
    """
    Emitted when a document version is created.

    Subscribers might:
    - Update version analytics
    - Trigger notifications for collaborators
    - Log audit trail
    """
    version_id: str = ""
    document_id: str = ""
    version_number: int = 0
    version_type: str = ""  # 'auto', 'manual', 'restore', 'import'
    content_hash: str = ""
    change_summary: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "version.created"


@dataclass
class SnapshotTaken(DomainEvent):
    """
    Emitted when a document snapshot is created.

    Subscribers might:
    - Send notification to document owner
    - Update snapshot analytics
    - Trigger backup processes
    """
    snapshot_id: str = ""
    document_id: str = ""
    version_id: str = ""
    version_number: int = 0
    snapshot_type: str = ""  # 'manual', 'auto', 'milestone'
    name: str = ""
    is_protected: bool = False

    @property
    def event_type(self) -> str:
        return "snapshot.taken"


@dataclass
class DocumentRestored(DomainEvent):
    """
    Emitted when a document is restored to a previous version.

    Subscribers might:
    - Notify document collaborators
    - Update search index with restored content
    - Reprocess document embeddings
    - Log audit trail
    """
    document_id: str = ""
    restored_to_version_id: str = ""
    restored_to_version_number: int = 0
    new_version_id: str = ""
    new_version_number: int = 0
    reason: Optional[str] = None
    pre_restore_snapshot_id: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "document.restored"


@dataclass
class VersionDeleted(DomainEvent):
    """
    Emitted when a document version is deleted.

    Subscribers might:
    - Clean up associated snapshots
    - Update analytics
    - Log audit trail
    """
    version_id: str = ""
    document_id: str = ""
    version_number: int = 0
    deleted_by: str = ""  # 'retention_policy' or user_id

    @property
    def event_type(self) -> str:
        return "version.deleted"


@dataclass
class SnapshotDeleted(DomainEvent):
    """
    Emitted when a snapshot is deleted.

    Subscribers might:
    - Update snapshot counts
    - Log audit trail
    """
    snapshot_id: str = ""
    document_id: str = ""
    name: str = ""
    was_protected: bool = False

    @property
    def event_type(self) -> str:
        return "snapshot.deleted"


@dataclass
class RetentionPolicyApplied(DomainEvent):
    """
    Emitted when a retention policy is applied to a document.

    Subscribers might:
    - Send summary notification
    - Update storage metrics
    - Log compliance audit
    """
    document_id: str = ""
    versions_deleted: int = 0
    versions_retained: int = 0
    protected_snapshots_count: int = 0
    deleted_version_ids: List[str] = field(default_factory=list)
    policy_type: str = ""  # 'count_based', 'time_based', 'hybrid'

    @property
    def event_type(self) -> str:
        return "retention_policy.applied"


@dataclass
class VersionCompared(DomainEvent):
    """
    Emitted when two versions are compared.

    Subscribers might:
    - Track comparison analytics
    - Update user activity
    """
    document_id: str = ""
    version_a_id: str = ""
    version_a_number: int = 0
    version_b_id: str = ""
    version_b_number: int = 0
    additions: int = 0
    deletions: int = 0
    modifications: int = 0

    @property
    def event_type(self) -> str:
        return "version.compared"


@dataclass
class TimelineEntryCreated(DomainEvent):
    """
    Emitted when a timeline entry is created.

    Subscribers might:
    - Update real-time activity feeds
    - Send notifications
    """
    entry_id: str = ""
    document_id: str = ""
    entry_type: str = ""
    description: str = ""

    @property
    def event_type(self) -> str:
        return "timeline_entry.created"
