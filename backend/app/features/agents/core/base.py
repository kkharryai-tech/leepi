"""BaseAgent ABC — shared execute/validate/log pattern for all core agents.

Provides the execute() wrapper with timing, logging, prompt guard integration,
and error handling. Subclasses implement _execute_impl() with agent-specific logic.

LLM calls use tenacity for retry with exponential backoff + jitter to handle
transient failures (rate limits, timeouts) without thundering herd.
"""

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Optional

from tenacity import (
    retry,
    wait_exponential_jitter,
    stop_after_attempt,
    retry_if_exception_type,
    before_sleep_log,
)

from app.features.agents.exceptions import (
    AgentConfigError,
    AgentExecutionError,
    AgentTimeoutError,
    LLMRateLimitError,
    WorkflowValidationError,
)

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Abstract base for all core agents (A1-A5).

    Provides:
    - execute() wrapper with timing, logging, prompt guard, error handling
    - _call_llm_with_retry() with tenacity backoff + jitter + circuit breaker
    - validate_config() for step configuration validation

    Subclasses must implement:
    - name property
    - _execute_impl() with agent-specific logic

    Attributes:
        REQUIRED_CONFIG_KEYS: Override in subclass to enforce required config keys.
    """

    REQUIRED_CONFIG_KEYS: list[str] = []

    def __init__(
        self,
        llm_provider: Any,
        circuit_breaker: Any,
        prompt_guard: Optional[Any] = None,
        llm_timeout: int = 30,
        step_timeout: Optional[int] = None,
    ):
        """Initialize base agent.

        Args:
            llm_provider: LLM provider implementing ILLMProvider.
            circuit_breaker: Shared LLM circuit breaker.
            prompt_guard: Optional prompt injection detector.
            llm_timeout: Timeout in seconds for individual LLM calls.
            step_timeout: Timeout in seconds for the entire step execution.
        """
        self._llm = llm_provider
        self._circuit_breaker = circuit_breaker
        self._prompt_guard = prompt_guard
        self._llm_timeout = llm_timeout
        self._step_timeout = step_timeout

    @property
    @abstractmethod
    def name(self) -> str:
        """Agent name used for registry lookup and logging."""
        ...

    @abstractmethod
    async def _execute_impl(
        self,
        config: dict[str, Any],
        state: dict[str, Any],
        org_id: str,
    ) -> dict[str, Any]:
        """Agent-specific execution logic.

        Args:
            config: Step configuration from YAML workflow definition.
            state: Accumulated workflow state from previous steps.
            org_id: Organization ID for multi-tenant isolation.

        Returns:
            Result dict to be merged into workflow state.
        """
        ...

    async def execute(
        self,
        config: dict[str, Any],
        state: dict[str, Any],
        org_id: str,
    ) -> dict[str, Any]:
        """Execute the agent step with timing, logging, and error handling.

        Runs prompt guard on query, then delegates to _execute_impl().
        Wraps unexpected errors in AgentExecutionError but lets
        AgentConfigError and WorkflowValidationError propagate unwrapped.

        Args:
            config: Step configuration from YAML workflow definition.
            state: Accumulated workflow state from previous steps.
            org_id: Organization ID for multi-tenant isolation.

        Returns:
            Result dict to be merged into workflow state.

        Raises:
            AgentConfigError: If configuration is invalid (propagated unwrapped).
            WorkflowValidationError: If validation fails (propagated unwrapped).
            AgentExecutionError: If execution fails for any other reason.
            AgentTimeoutError: If execution exceeds step_timeout.
        """
        start = time.time()
        logger.info(f"agent_step_started agent={self.name} org_id={org_id}")

        try:
            # Run prompt guard on query if present in state
            state = self._run_prompt_guard(state)

            # Execute with optional timeout
            if self._step_timeout:
                result = await asyncio.wait_for(
                    self._execute_impl(config, state, org_id),
                    timeout=self._step_timeout,
                )
            else:
                result = await self._execute_impl(config, state, org_id)

            elapsed_ms = int((time.time() - start) * 1000)
            logger.info(
                f"agent_step_completed agent={self.name} org_id={org_id} latency_ms={elapsed_ms}"
            )
            return result

        except asyncio.TimeoutError:
            elapsed_ms = int((time.time() - start) * 1000)
            logger.error(
                f"agent_step_timeout agent={self.name} org_id={org_id} "
                f"timeout_s={self._step_timeout} latency_ms={elapsed_ms}"
            )
            raise AgentTimeoutError(
                f"Agent {self.name} timed out after {self._step_timeout}s"
            )
        except (AgentConfigError, WorkflowValidationError):
            # Propagate unwrapped — preserves correct HTTP status codes (422)
            raise
        except AgentExecutionError:
            # Already wrapped — re-raise
            raise
        except Exception as e:
            elapsed_ms = int((time.time() - start) * 1000)
            logger.error(
                f"agent_step_failed agent={self.name} org_id={org_id} "
                f"error={e} latency_ms={elapsed_ms}"
            )
            raise AgentExecutionError(
                f"Agent {self.name} failed: {e}"
            ) from e

    def _run_prompt_guard(self, state: dict[str, Any]) -> dict[str, Any]:
        """Run prompt injection detection on query in state.

        Args:
            state: Workflow state containing 'query' key.

        Returns:
            State with sanitized query if needed.

        Raises:
            AgentExecutionError: If prompt injection is detected and should block.
        """
        if not self._prompt_guard:
            return state

        query = state.get("query", "")
        if not query:
            return state

        result = self._prompt_guard.detect(query)

        if result.should_block:
            logger.error(
                f"prompt_injection_blocked agent={self.name} "
                f"threat_level={result.threat_level} "
                f"patterns={result.detected_patterns}"
            )
            raise AgentExecutionError(
                f"prompt_injection_blocked threat_level={result.threat_level}"
            )

        if result.is_suspicious and result.sanitized_input:
            logger.warning(
                f"prompt_sanitized agent={self.name} "
                f"threat_level={result.threat_level}"
            )
            state = {**state, "query": result.sanitized_input}

        return state

    async def validate_config(self, config: dict[str, Any]) -> None:
        """Validate step configuration against required keys.

        Args:
            config: Step configuration to validate.

        Raises:
            AgentConfigError: If required keys are missing.
        """
        missing = [k for k in self.REQUIRED_CONFIG_KEYS if k not in config]
        if missing:
            raise AgentConfigError(
                f"Agent {self.name} missing required config keys: {missing}"
            )

    @retry(
        wait=wait_exponential_jitter(initial=1, max=10, jitter=2),
        stop=stop_after_attempt(4),
        retry=retry_if_exception_type((LLMRateLimitError, asyncio.TimeoutError)),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    async def _call_llm_with_retry(self, messages: list, **kwargs) -> Any:
        """Call LLM with retry for transient failures.

        Retries on: 429 (rate limit), network timeouts.
        Does NOT retry: 400 (bad request), 401 (auth), malformed response.
        Uses tenacity with exponential backoff + jitter to prevent thundering herd.

        After all retries exhausted, records failure on circuit breaker.
        On success, records success on circuit breaker.

        Args:
            messages: List of message dicts for the LLM.
            **kwargs: Additional kwargs for LLM generate.

        Returns:
            LLMResponse from the provider.

        Raises:
            LLMRateLimitError: If all retries exhausted on rate limit.
            asyncio.TimeoutError: If all retries exhausted on timeout.
        """
        try:
            result = await asyncio.wait_for(
                self._llm.generate(messages, **kwargs),
                timeout=self._llm_timeout,
            )
            self._circuit_breaker.record_success()
            return result
        except (asyncio.TimeoutError, LLMRateLimitError):
            self._circuit_breaker.record_failure()
            raise
