"""Factory for graph store selection with circuit breaker.

Primary: Neo4j Aura Pro (15-50ms). Fallback: PostgreSQL (1-5ms).
Circuit breaker: N failures -> skip Neo4j for T seconds -> probe.
"""

import time

from app.features.knowledge_graph.exceptions import Neo4jConnectionError
from app.features.knowledge_graph.graph_store.neo4j_store import (
    Neo4jGraphStore,
)
from app.features.knowledge_graph.graph_store.postgres_store import (
    PostgresGraphStore,
)
from app.platform.logging import get_logger

logger = get_logger(__name__)


class GraphStoreFactory:
    """Manages dual-store routing with circuit breaker fallback.

    Attributes:
        postgres_store: PostgreSQL store (source of truth).
        neo4j_store: Neo4j store (graph queries).
    """

    def __init__(
        self,
        postgres_store: PostgresGraphStore,
        neo4j_store: Neo4jGraphStore,
        circuit_breaker_threshold: int = 3,
        circuit_breaker_timeout_seconds: int = 60,
    ) -> None:
        self.postgres_store = postgres_store
        self.neo4j_store = neo4j_store
        self._failure_count = 0
        self._circuit_open_until = 0.0
        self._threshold = circuit_breaker_threshold
        self._timeout = circuit_breaker_timeout_seconds

    def _is_circuit_open(self) -> bool:
        """Check if circuit breaker is open (Neo4j should be skipped).

        Returns:
            True if Neo4j should be skipped.
        """
        if self._failure_count >= self._threshold:
            if time.time() < self._circuit_open_until:
                return True
            # Probe: reset count and try again
            self._failure_count = 0
        return False

    def _record_failure(self) -> None:
        """Record a Neo4j failure, potentially opening the circuit."""
        self._failure_count += 1
        if self._failure_count >= self._threshold:
            self._circuit_open_until = time.time() + self._timeout
            logger.warning(
                f"neo4j_circuit_opened failures={self._failure_count} "
                f"timeout_seconds={self._timeout}"
            )

    def get_query_store(self) -> object:
        """Get the best available store for queries.

        Returns:
            Neo4j store if available, PostgreSQL fallback otherwise.
        """
        if self.neo4j_store is None or self._is_circuit_open():
            if self.neo4j_store is None:
                logger.debug("neo4j_store_none using_pg_fallback=true")
            else:
                logger.info("neo4j_circuit_open using_pg_fallback=true")
            return self.postgres_store
        return self.neo4j_store

    def record_neo4j_failure(self) -> None:
        """Record a Neo4j failure from external callers."""
        self._record_failure()

    def reset_circuit(self) -> None:
        """Reset the circuit breaker (e.g., after successful probe)."""
        self._failure_count = 0
        self._circuit_open_until = 0.0
