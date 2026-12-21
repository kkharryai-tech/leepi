"""
Timeline module for Leepi.ai.

Provides document version management, snapshots, and time travel functionality.
"""

# Models
from app.features.timeline.models import (
    DocumentVersion,
    DocumentSnapshot,
    TimelineEntry,
    VersionType,
    SnapshotType,
    TimelineEntryType,
)

# Schemas - Requests
from app.features.timeline.schemas import (
    CreateSnapshotRequest,
    RestoreVersionRequest,
    CompareVersionsRequest,
)

# Schemas - Responses
from app.features.timeline.schemas import (
    DocumentVersionResponse,
    DocumentSnapshotResponse,
    TimelineEntryResponse,
    TimelineResponse,
    VersionComparisonResponse,
    TimelineStatsResponse,
)

# Service
from app.features.timeline.service import (
    ITimelineService,
    TimelineService,
)

# Repositories
from app.features.timeline.repository import (
    IVersionRepository,
    ISnapshotRepository,
    ITimelineEntryRepository,
    VersionRepository,
    SnapshotRepository,
    TimelineEntryRepository,
)

# Events
from app.features.timeline.events import (
    VersionCreated,
    SnapshotTaken,
    DocumentRestored,
    VersionDeleted,
    SnapshotDeleted,
    RetentionPolicyApplied,
)

# Router
from app.features.timeline.router import router

# Dependencies
from app.features.timeline.dependencies import (
    get_timeline_service,
    get_version_repository,
    get_snapshot_repository,
)

__all__ = [
    # Models
    "DocumentVersion",
    "DocumentSnapshot",
    "TimelineEntry",
    "VersionType",
    "SnapshotType",
    "TimelineEntryType",
    # Request Schemas
    "CreateSnapshotRequest",
    "RestoreVersionRequest",
    "CompareVersionsRequest",
    # Response Schemas
    "DocumentVersionResponse",
    "DocumentSnapshotResponse",
    "TimelineEntryResponse",
    "TimelineResponse",
    "VersionComparisonResponse",
    "TimelineStatsResponse",
    # Service
    "ITimelineService",
    "TimelineService",
    # Repositories
    "IVersionRepository",
    "ISnapshotRepository",
    "ITimelineEntryRepository",
    "VersionRepository",
    "SnapshotRepository",
    "TimelineEntryRepository",
    # Events
    "VersionCreated",
    "SnapshotTaken",
    "DocumentRestored",
    "VersionDeleted",
    "SnapshotDeleted",
    "RetentionPolicyApplied",
    # Router
    "router",
    # Dependencies
    "get_timeline_service",
    "get_version_repository",
    "get_snapshot_repository",
]
