"""Exception hierarchy for Knowledge Graph module.

Follows RAGError pattern from backend/app/business/rag/exceptions.py.
"""


class KGError(Exception):
    """Base exception for Knowledge Graph operations."""


class NodeNotFoundError(KGError):
    """Entity or edge not found (404)."""


class EntityResolutionError(KGError):
    """Entity resolution failed (422)."""


class GraphStoreError(KGError):
    """Graph store operation failed (503)."""


class Neo4jConnectionError(GraphStoreError):
    """Neo4j connection or query failed."""
