"""Domain events for Knowledge Graph module.

Published by KnowledgeGraphService. Consumed by analytics/timeline.
Follows EventBus pattern from platform/events/bus.py.
"""

from dataclasses import dataclass
from typing import Optional

from app.platform.events import DomainEvent


@dataclass
class GraphUpdated(DomainEvent):
    """Emitted when the knowledge graph is updated (build or incremental).

    Subscribers might:
    - Invalidate graph query caches
    - Update analytics dashboards
    - Log timeline entries
    """

    entity_count: int = 0
    edge_count: int = 0
    build_type: str = ""  # "full" or "incremental"

    @property
    def event_type(self) -> str:
        return "graph.updated"


@dataclass
class EntitiesResolved(DomainEvent):
    """Emitted after entity resolution completes for a document.

    Subscribers might:
    - Update entity analytics
    - Log resolution statistics
    """

    resolved_count: int = 0
    new_count: int = 0
    document_id: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "entities.resolved"
