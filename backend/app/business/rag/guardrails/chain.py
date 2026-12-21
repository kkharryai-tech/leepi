"""
Guardrail chain for orchestrating multiple guardrails.

Provides a unified interface for running multiple guardrails
with configurable execution order and failure handling.
"""

from typing import List, Optional, Any, Dict
from dataclasses import dataclass, field
from enum import Enum

from app.platform.logging import get_logger
from app.business.rag.guardrails.base import (
    IGuardrail,
    GuardrailCheckResult,
    GuardrailAction,
    GuardrailSeverity,
)
from app.platform.llm import ILLMProvider

logger = get_logger(__name__)


class ChainExecutionMode(str, Enum):
    """How to execute guardrails in the chain."""

    ALL = "all"  # Run all guardrails regardless of results
    FAIL_FAST = "fail_fast"  # Stop on first block
    WARN_CONTINUE = "warn_continue"  # Continue on warns, stop on blocks


@dataclass
class ChainResult:
    """Result from running a guardrail chain."""

    passed: bool
    action: GuardrailAction
    overall_severity: GuardrailSeverity
    results: List[GuardrailCheckResult]
    blocked_by: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    execution_time_ms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "passed": self.passed,
            "action": self.action.value,
            "overall_severity": self.overall_severity.value,
            "blocked_by": self.blocked_by,
            "warnings": self.warnings,
            "execution_time_ms": self.execution_time_ms,
            "results": [
                {
                    "guardrail_type": r.guardrail_type,
                    "passed": r.passed,
                    "action": r.action.value,
                    "severity": r.severity.value,
                    "message": r.message,
                    "confidence": r.confidence,
                }
                for r in self.results
            ],
        }


class GuardrailChain:
    """
    Chain of guardrails for comprehensive response validation.

    Executes multiple guardrails in sequence with configurable
    behavior on warnings and failures.
    """

    def __init__(
        self,
        guardrails: Optional[List[IGuardrail]] = None,
        execution_mode: ChainExecutionMode = ChainExecutionMode.FAIL_FAST,
    ):
        """
        Initialize the guardrail chain.

        Args:
            guardrails: List of guardrails to execute
            execution_mode: How to handle failures during execution
        """
        self._guardrails: List[IGuardrail] = guardrails or []
        self._execution_mode = execution_mode

    def add_guardrail(self, guardrail: IGuardrail) -> "GuardrailChain":
        """
        Add a guardrail to the chain.

        Args:
            guardrail: Guardrail to add

        Returns:
            Self for method chaining
        """
        self._guardrails.append(guardrail)
        return self

    def remove_guardrail(self, guardrail_type: str) -> bool:
        """
        Remove a guardrail by type.

        Args:
            guardrail_type: Type of guardrail to remove

        Returns:
            True if removed, False if not found
        """
        initial_length = len(self._guardrails)
        self._guardrails = [
            g for g in self._guardrails
            if g.guardrail_type != guardrail_type
        ]
        return len(self._guardrails) < initial_length

    async def check(
        self,
        query: str,
        response: str,
        context: str,
        citations: Optional[List[Any]] = None,
    ) -> ChainResult:
        """
        Run all guardrails in the chain.

        Args:
            query: Original user query
            response: Generated response to check
            context: Retrieved context used
            citations: List of citations in the response

        Returns:
            Combined result from all guardrails
        """
        import time

        start_time = time.time()
        results: List[GuardrailCheckResult] = []
        warnings: List[str] = []
        blocked_by: Optional[str] = None
        overall_severity = GuardrailSeverity.LOW

        logger.info(
            "guardrail_chain_started",
            guardrail_count=len(self._guardrails),
            execution_mode=self._execution_mode.value,
        )

        for guardrail in self._guardrails:
            try:
                result = await guardrail.check(
                    query=query,
                    response=response,
                    context=context,
                    citations=citations,
                )
                results.append(result)

                # Track severity
                overall_severity = max(overall_severity, result.severity)

                # Handle warnings
                if result.action == GuardrailAction.WARN:
                    warnings.append(
                        f"{result.guardrail_type}: {result.message}"
                    )

                # Handle blocks
                if result.action == GuardrailAction.BLOCK:
                    blocked_by = result.guardrail_type

                    if self._execution_mode == ChainExecutionMode.FAIL_FAST:
                        logger.info(
                            "guardrail_chain_blocked",
                            blocked_by=blocked_by,
                            message=result.message,
                        )
                        break

                # Warn continue mode - stop on blocks but continue on warns
                if (
                    self._execution_mode == ChainExecutionMode.WARN_CONTINUE
                    and result.action == GuardrailAction.BLOCK
                ):
                    break

            except Exception as e:
                logger.error(
                    "guardrail_check_failed",
                    guardrail_type=guardrail.guardrail_type,
                    error=str(e),
                    exc_info=True,
                )
                # Create a failed result
                results.append(
                    GuardrailCheckResult(
                        guardrail_type=guardrail.guardrail_type,
                        passed=False,
                        action=GuardrailAction.WARN,
                        severity=GuardrailSeverity.LOW,
                        details={"error": str(e)},
                        message=f"Guardrail check failed: {str(e)}",
                        confidence=0.0,
                    )
                )

        # Determine overall result
        passed = blocked_by is None
        if blocked_by:
            action = GuardrailAction.BLOCK
        elif warnings:
            action = GuardrailAction.WARN
        else:
            action = GuardrailAction.PASS

        execution_time_ms = int((time.time() - start_time) * 1000)

        logger.info(
            "guardrail_chain_completed",
            passed=passed,
            action=action.value,
            warnings_count=len(warnings),
            blocked_by=blocked_by,
            execution_time_ms=execution_time_ms,
        )

        return ChainResult(
            passed=passed,
            action=action,
            overall_severity=overall_severity,
            results=results,
            blocked_by=blocked_by,
            warnings=warnings,
            execution_time_ms=execution_time_ms,
        )

    @property
    def guardrails(self) -> List[IGuardrail]:
        """Get the list of guardrails in the chain."""
        return self._guardrails.copy()

    @property
    def execution_mode(self) -> ChainExecutionMode:
        """Get the current execution mode."""
        return self._execution_mode

    def set_execution_mode(self, mode: ChainExecutionMode) -> None:
        """Set the execution mode."""
        self._execution_mode = mode


class GuardrailChainBuilder:
    """Builder for constructing guardrail chains."""

    def __init__(self):
        """Initialize the builder."""
        self._guardrails: List[IGuardrail] = []
        self._execution_mode = ChainExecutionMode.FAIL_FAST

    def with_hallucination_check(
        self,
        min_citation_coverage: float = 0.3,
        use_llm_verification: bool = False,
        llm_provider: Optional[ILLMProvider] = None,
        words_per_citation: int = 120,
        context_preview_chars: int = 3000,
        response_preview_chars: int = 1000,
        verify_max_tokens: int = 200,
    ) -> "GuardrailChainBuilder":
        """
        Add hallucination guardrail.

        Args:
            min_citation_coverage: Minimum citation coverage ratio
            use_llm_verification: Whether to use LLM for verification
            words_per_citation: Expected words per citation for coverage calc
            context_preview_chars: Max chars of context for LLM verification
            response_preview_chars: Max chars of response for LLM verification
            verify_max_tokens: Max tokens for LLM verification call

        Returns:
            Self for method chaining
        """
        from app.business.rag.guardrails.hallucination import HallucinationGuardrail

        guardrail = HallucinationGuardrail(
            min_citation_coverage=min_citation_coverage,
            use_llm_verification=use_llm_verification,
            llm_provider=llm_provider,
            words_per_citation=words_per_citation,
            context_preview_chars=context_preview_chars,
            response_preview_chars=response_preview_chars,
            verify_max_tokens=verify_max_tokens,
        )
        self._guardrails.append(guardrail)
        return self

    def with_relevance_check(
        self,
        min_keyword_overlap: float = 0.2,
        min_response_length: int = 50,
    ) -> "GuardrailChainBuilder":
        """
        Add relevance guardrail.

        Args:
            min_keyword_overlap: Minimum keyword overlap ratio
            min_response_length: Minimum response length

        Returns:
            Self for method chaining
        """
        from app.business.rag.guardrails.relevance import RelevanceGuardrail

        guardrail = RelevanceGuardrail(
            min_keyword_overlap=min_keyword_overlap,
            min_response_length=min_response_length,
        )
        self._guardrails.append(guardrail)
        return self

    def with_toxicity_check(
        self,
        check_pii: bool = True,
        max_pii_allowed: int = 0,
        custom_blocklist: Optional[set] = None,
    ) -> "GuardrailChainBuilder":
        """
        Add toxicity guardrail.

        Args:
            check_pii: Whether to check for PII
            max_pii_allowed: Maximum PII allowed
            custom_blocklist: Custom terms to block

        Returns:
            Self for method chaining
        """
        from app.business.rag.guardrails.toxicity import ToxicityGuardrail

        guardrail = ToxicityGuardrail(
            check_pii=check_pii,
            max_pii_allowed=max_pii_allowed,
            custom_blocklist=custom_blocklist,
        )
        self._guardrails.append(guardrail)
        return self

    def with_content_safety_check(
        self,
        require_disclaimers: bool = True,
        check_pii: bool = True,
    ) -> "GuardrailChainBuilder":
        """
        Add content safety guardrail.

        Args:
            require_disclaimers: Whether to require disclaimers
            check_pii: Whether to check for PII

        Returns:
            Self for method chaining
        """
        from app.business.rag.guardrails.toxicity import ContentSafetyGuardrail

        guardrail = ContentSafetyGuardrail(
            require_disclaimers=require_disclaimers,
            check_pii=check_pii,
        )
        self._guardrails.append(guardrail)
        return self

    def with_custom_guardrail(
        self,
        guardrail: IGuardrail,
    ) -> "GuardrailChainBuilder":
        """
        Add a custom guardrail.

        Args:
            guardrail: Custom guardrail implementation

        Returns:
            Self for method chaining
        """
        self._guardrails.append(guardrail)
        return self

    def with_execution_mode(
        self,
        mode: ChainExecutionMode,
    ) -> "GuardrailChainBuilder":
        """
        Set the execution mode.

        Args:
            mode: Execution mode

        Returns:
            Self for method chaining
        """
        self._execution_mode = mode
        return self

    def build(self) -> GuardrailChain:
        """
        Build the guardrail chain.

        Returns:
            Configured GuardrailChain
        """
        return GuardrailChain(
            guardrails=self._guardrails.copy(),
            execution_mode=self._execution_mode,
        )


def create_default_chain(
    llm_provider: Optional[ILLMProvider] = None,
    enable_hallucination: bool = True,
    enable_relevance: bool = True,
    enable_toxicity: bool = True,
) -> GuardrailChain:
    """
    Create a default guardrail chain with settings from config.

    Args:
        llm_provider: LLM provider for verification
        enable_hallucination: Enable hallucination check
        enable_relevance: Enable relevance check
        enable_toxicity: Enable toxicity check

    Returns:
        Configured GuardrailChain
    """
    from app.platform.config import get_settings
    settings = get_settings()

    builder = GuardrailChainBuilder()

    if enable_hallucination:
        builder.with_hallucination_check(
            llm_provider=llm_provider,
            use_llm_verification=True if llm_provider else False,
            min_citation_coverage=settings.rag_guardrail_min_citation_coverage,
            words_per_citation=settings.rag_hallucination_words_per_citation,
            context_preview_chars=settings.rag_hallucination_context_preview_chars,
            response_preview_chars=settings.rag_hallucination_response_preview_chars,
            verify_max_tokens=settings.rag_hallucination_verify_max_tokens,
        )

    if enable_relevance:
        builder.with_relevance_check(
            min_keyword_overlap=settings.rag_guardrail_min_keyword_overlap,
        )

    if enable_toxicity:
        builder.with_toxicity_check()

    return builder.build()
