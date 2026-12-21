"""
Base classes for guardrails.

Defines the interface for response validation guardrails.
"""

from typing import Protocol, List, Optional, Dict, Any
from dataclasses import dataclass, field
from enum import Enum


class GuardrailAction(str, Enum):
    """Actions that can be taken by guardrails."""

    PASS = "pass"  # Response is acceptable
    WARN = "warn"  # Response has issues but is usable
    MODIFY = "modify"  # Response was modified
    BLOCK = "block"  # Response is blocked


class GuardrailSeverity(str, Enum):
    """Severity levels for guardrail issues."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class GuardrailCheckResult:
    """Result from a guardrail check."""

    guardrail_type: str
    passed: bool
    action: GuardrailAction
    severity: GuardrailSeverity = GuardrailSeverity.LOW
    details: Dict[str, Any] = field(default_factory=dict)
    message: Optional[str] = None
    modified_response: Optional[str] = None
    confidence: float = 1.0  # Confidence in the check result


class IGuardrail(Protocol):
    """Protocol for guardrails."""

    @property
    def name(self) -> str:
        """Guardrail name."""
        ...

    @property
    def guardrail_type(self) -> str:
        """Guardrail type (hallucination, relevance, toxicity)."""
        ...

    async def check(
        self,
        query: str,
        response: str,
        context: str,
        citations: Optional[List[Any]] = None,
    ) -> GuardrailCheckResult:
        """
        Check response against guardrail rules.

        Args:
            query: The user's question
            response: The generated response
            context: The context used for generation
            citations: Optional list of citations

        Returns:
            GuardrailCheckResult with pass/fail and details
        """
        ...


class BaseGuardrail:
    """Base implementation for guardrails."""

    def __init__(
        self,
        name: str,
        guardrail_type: str,
        enabled: bool = True,
    ):
        """
        Initialize a guardrail.

        Args:
            name: Guardrail name
            guardrail_type: Type of guardrail
            enabled: Whether the guardrail is enabled
        """
        self._name = name
        self._guardrail_type = guardrail_type
        self._enabled = enabled

    @property
    def name(self) -> str:
        return self._name

    @property
    def guardrail_type(self) -> str:
        return self._guardrail_type

    @property
    def enabled(self) -> bool:
        return self._enabled

    def enable(self) -> None:
        """Enable the guardrail."""
        self._enabled = True

    def disable(self) -> None:
        """Disable the guardrail."""
        self._enabled = False

    async def check(
        self,
        query: str,
        response: str,
        context: str,
        citations: Optional[List[Any]] = None,
    ) -> GuardrailCheckResult:
        """Check response against guardrail rules."""
        if not self._enabled:
            return GuardrailCheckResult(
                guardrail_type=self._guardrail_type,
                passed=True,
                action=GuardrailAction.PASS,
                message="Guardrail disabled",
            )

        return await self._perform_check(query, response, context, citations)

    async def _perform_check(
        self,
        query: str,
        response: str,
        context: str,
        citations: Optional[List[Any]] = None,
    ) -> GuardrailCheckResult:
        """Override this method to implement check logic."""
        raise NotImplementedError("Subclasses must implement _perform_check")
