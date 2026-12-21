"""Vector store circuit breaker — prevents cascading failures when Qdrant is degraded.

Same 3-state FSM as LLMCircuitBreaker (backend/app/features/agents/orchestrator/circuit_breaker.py).
Thread-safe via threading.Lock.

States:
    - CLOSED: Normal operation, requests pass through.
    - OPEN: Failures exceeded threshold, requests rejected immediately.
    - HALF_OPEN: Recovery period elapsed, allows one probe request.
"""

import logging
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)


class VectorStoreCircuitBreaker:
    """Circuit breaker for Qdrant vector store operations.

    Args:
        failure_threshold: Consecutive failures before opening. Default 3.
        recovery_seconds: Seconds before probing after open. Default 30.
    """

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_seconds: int = 30,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._recovery_seconds = recovery_seconds
        self._failure_count = 0
        self._state = "closed"
        self._last_failure_time: Optional[float] = None
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        """Current circuit breaker state."""
        with self._lock:
            return self._state

    @property
    def is_open(self) -> bool:
        """Whether the circuit breaker is currently open (rejecting requests)."""
        with self._lock:
            return self._state == "open"

    def should_allow_request(self) -> bool:
        """Check if a request should be allowed through.

        Returns:
            True if circuit is closed or half-open (probe), False if open.
        """
        with self._lock:
            if self._state == "closed":
                return True

            if self._state == "open":
                if self._last_failure_time and (
                    time.time() - self._last_failure_time >= self._recovery_seconds
                ):
                    self._state = "half_open"
                    logger.info(
                        f"vector_circuit_breaker_half_open "
                        f"recovery_seconds={self._recovery_seconds}"
                    )
                    return True
                return False

            # half_open — allow the probe
            return True

    def record_success(self) -> None:
        """Record a successful operation. Resets failure count and closes circuit."""
        with self._lock:
            self._failure_count = 0
            if self._state in ("half_open", "open"):
                logger.info(
                    f"vector_circuit_breaker_closed previous_state={self._state}"
                )
            self._state = "closed"

    def record_failure(self) -> None:
        """Record a failed operation. May open the circuit if threshold reached."""
        with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.time()

            if self._state == "half_open":
                self._state = "open"
                logger.warning(
                    f"vector_circuit_breaker_reopened probe_failed "
                    f"failure_count={self._failure_count}"
                )
            elif self._failure_count >= self._failure_threshold:
                self._state = "open"
                logger.warning(
                    f"vector_circuit_breaker_opened "
                    f"failure_count={self._failure_count} "
                    f"threshold={self._failure_threshold}"
                )
