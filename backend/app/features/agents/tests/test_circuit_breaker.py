"""Tests for LLMCircuitBreaker — state transitions, config, reset.

RED phase: All tests written first, all should FAIL until implementation.
"""

import time
import pytest
from unittest.mock import patch


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def circuit_breaker():
    from app.features.agents.orchestrator.circuit_breaker import LLMCircuitBreaker
    return LLMCircuitBreaker(failure_threshold=3, recovery_seconds=60)


# ---------------------------------------------------------------------------
# State transition tests
# ---------------------------------------------------------------------------

class TestCircuitBreakerTransitions:
    """Tests for circuit breaker state machine transitions."""

    def test_circuit_breaker_starts_closed(self, circuit_breaker):
        assert circuit_breaker.is_open is False
        assert circuit_breaker.should_allow_request() is True

    def test_circuit_breaker_stays_closed_under_threshold(self, circuit_breaker):
        circuit_breaker.record_failure()
        circuit_breaker.record_failure()
        # 2 failures, threshold is 3 — still closed
        assert circuit_breaker.is_open is False
        assert circuit_breaker.should_allow_request() is True

    def test_circuit_breaker_opens_after_threshold_failures(self, circuit_breaker):
        for _ in range(3):
            circuit_breaker.record_failure()
        assert circuit_breaker.is_open is True

    def test_circuit_breaker_rejects_requests_when_open(self, circuit_breaker):
        for _ in range(3):
            circuit_breaker.record_failure()
        assert circuit_breaker.should_allow_request() is False

    def test_circuit_breaker_transitions_to_half_open_after_recovery(self, circuit_breaker):
        for _ in range(3):
            circuit_breaker.record_failure()
        assert circuit_breaker.is_open is True

        # Simulate recovery period elapsed
        circuit_breaker._last_failure_time = time.time() - 61
        assert circuit_breaker.should_allow_request() is True  # Half-open probe

    def test_circuit_breaker_closes_on_successful_probe(self, circuit_breaker):
        for _ in range(3):
            circuit_breaker.record_failure()

        # Simulate recovery period elapsed
        circuit_breaker._last_failure_time = time.time() - 61
        circuit_breaker.should_allow_request()  # Transition to half-open

        # Successful probe closes the circuit
        circuit_breaker.record_success()
        assert circuit_breaker.is_open is False
        assert circuit_breaker.should_allow_request() is True

    def test_circuit_breaker_reopens_on_failed_probe(self, circuit_breaker):
        for _ in range(3):
            circuit_breaker.record_failure()

        # Simulate recovery period elapsed
        circuit_breaker._last_failure_time = time.time() - 61
        circuit_breaker.should_allow_request()  # Transition to half-open

        # Failed probe reopens the circuit
        circuit_breaker.record_failure()
        assert circuit_breaker.is_open is True


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------

class TestCircuitBreakerConfig:
    """Tests for configurable thresholds."""

    def test_circuit_breaker_failure_threshold_configurable(self):
        from app.features.agents.orchestrator.circuit_breaker import LLMCircuitBreaker
        cb = LLMCircuitBreaker(failure_threshold=5, recovery_seconds=60)
        for _ in range(4):
            cb.record_failure()
        assert cb.is_open is False  # 4 < 5
        cb.record_failure()
        assert cb.is_open is True  # 5 >= 5

    def test_circuit_breaker_recovery_seconds_configurable(self):
        from app.features.agents.orchestrator.circuit_breaker import LLMCircuitBreaker
        cb = LLMCircuitBreaker(failure_threshold=1, recovery_seconds=10)
        cb.record_failure()
        assert cb.is_open is True

        # Not yet recovered (5s < 10s)
        cb._last_failure_time = time.time() - 5
        assert cb.should_allow_request() is False

        # Recovered (11s > 10s)
        cb._last_failure_time = time.time() - 11
        assert cb.should_allow_request() is True


# ---------------------------------------------------------------------------
# Reset tests
# ---------------------------------------------------------------------------

class TestCircuitBreakerReset:
    """Tests for success resetting failure count."""

    def test_circuit_breaker_success_resets_failure_count(self, circuit_breaker):
        circuit_breaker.record_failure()
        circuit_breaker.record_failure()
        assert circuit_breaker._failure_count == 2

        circuit_breaker.record_success()
        assert circuit_breaker._failure_count == 0
