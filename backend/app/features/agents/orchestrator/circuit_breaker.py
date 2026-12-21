"""LLM Circuit Breaker — shared across all agent LLM calls.

Prevents burning through all workflow steps when the LLM provider
(Groq) is down. Opens after consecutive failures, waits, then probes.

Follows the same pattern as KG's Neo4j circuit breaker
(backend/app/features/knowledge_graph/neo4j/circuit_breaker.py).
"""

import logging
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)


class LLMCircuitBreaker:
    """Circuit breaker with three states: CLOSED, OPEN, HALF_OPEN.

    - CLOSED: Normal operation, requests pass through.
    - OPEN: Failures exceeded threshold, requests are rejected.
    - HALF_OPEN: Recovery period elapsed, allows one probe request.

    Thread-safe via threading.Lock.

    Attributes:
        _failure_threshold: Consecutive failures before opening.
        _recovery_seconds: Seconds to wait before probing after open.
        _failure_count: Current consecutive failure count.
        _state: Current state (closed, open, half_open).
        _last_failure_time: Timestamp of the last failure.
    """

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_seconds: int = 60,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._recovery_seconds = recovery_seconds
        self._failure_count = 0
        self._state = "closed"
        self._last_failure_time: Optional[float] = None
        self._lock = threading.Lock()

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
                # Check if recovery period has elapsed
                if self._last_failure_time and (
                    time.time() - self._last_failure_time >= self._recovery_seconds
                ):
                    self._state = "half_open"
                    logger.info(
                        f"circuit_breaker_half_open recovery_seconds={self._recovery_seconds}"
                    )
                    return True  # Allow probe request
                return False

            # half_open — allow the probe
            return True

    def record_success(self) -> None:
        """Record a successful LLM call. Resets failure count and closes circuit."""
        with self._lock:
            self._failure_count = 0
            if self._state in ("half_open", "open"):
                logger.info(f"circuit_breaker_closed previous_state={self._state}")
            self._state = "closed"

    def record_failure(self) -> None:
        """Record a failed LLM call. May open the circuit if threshold reached."""
        with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.time()

            if self._state == "half_open":
                # Probe failed — reopen
                self._state = "open"
                logger.warning(
                    f"circuit_breaker_reopened probe_failed "
                    f"failure_count={self._failure_count}"
                )
            elif self._failure_count >= self._failure_threshold:
                self._state = "open"
                logger.warning(
                    f"circuit_breaker_opened failure_count={self._failure_count} "
                    f"threshold={self._failure_threshold}"
                )
