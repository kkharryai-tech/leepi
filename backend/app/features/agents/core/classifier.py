"""A1 Document Classifier Agent — wraps IntelligenceService.classify_document().

Does NOT call LLM directly. Delegates classification to the existing
IntelligenceService (1,364 lines of tested code). Only adds:
1. Reads detected_vertical from workflow state (populated during upload).
2. Short-lived TTL cache keyed by (doc_id, org_id) to skip redundant calls.

Typical usage:
    classifier = DocumentClassifierAgent(
        intelligence_service=intel_svc,
        llm_provider=llm,
        circuit_breaker=cb,
    )
    result = await classifier.execute(config={"document_id": "doc-1"}, state={...}, org_id="org-1")
    # result = {"type": "medical", "confidence": 0.94, "vertical": "healthcare", "reasoning": "..."}
"""

import logging
from typing import Any, Optional

from cachetools import TTLCache

from app.features.agents.core.base import BaseAgent
from app.features.intelligence.schemas import ClassificationRequest
from app.platform.config.verticals import DEFAULT_VERTICAL

logger = logging.getLogger(__name__)


class DocumentClassifierAgent(BaseAgent):
    """A1 — classifies documents via IntelligenceService and maps to workflow verticals.

    Wraps IntelligenceService.classify_document() (not a new LLM call).
    Maps the resulting DocumentCategory to a workflow vertical string.
    Caches results by (doc_id, org_id) for configurable TTL.

    Attributes:
        _intelligence_service: Injected IntelligenceService for classification.
        _max_chars: Max characters to send for classification.
        _cache: TTLCache keyed by (doc_id, org_id).
    """

    REQUIRED_CONFIG_KEYS: list[str] = ["document_id"]

    def __init__(
        self,
        intelligence_service: Any,
        llm_provider: Any,
        circuit_breaker: Any,
        prompt_guard: Optional[Any] = None,
        max_chars: int = 2000,
        llm_timeout: int = 15,
        step_timeout: Optional[int] = None,
        cache_ttl_seconds: int = 300,
        cache_maxsize: int = 256,
    ):
        """Initialize A1 Document Classifier Agent.

        Args:
            intelligence_service: IntelligenceService implementing classify_document().
            llm_provider: LLM provider (passed to BaseAgent, not used directly by A1).
            circuit_breaker: Shared LLM circuit breaker.
            prompt_guard: Optional prompt injection detector.
            max_chars: Max characters to send for classification.
            llm_timeout: Timeout for LLM calls (inherited, not used by A1).
            step_timeout: Timeout for the entire step execution.
            cache_ttl_seconds: TTL in seconds for classification cache.
            cache_maxsize: Max entries in classification cache.
        """
        super().__init__(
            llm_provider=llm_provider,
            circuit_breaker=circuit_breaker,
            prompt_guard=prompt_guard,
            llm_timeout=llm_timeout,
            step_timeout=step_timeout,
        )
        self._intelligence_service = intelligence_service
        self._max_chars = max_chars
        self._cache: TTLCache = TTLCache(maxsize=cache_maxsize, ttl=cache_ttl_seconds)

    @property
    def name(self) -> str:
        """Agent name used for registry lookup and logging."""
        return "classifier"

    async def _execute_impl(
        self,
        config: dict[str, Any],
        state: dict[str, Any],
        org_id: str,
    ) -> dict[str, Any]:
        """Classify document and map category to workflow vertical.

        Args:
            config: Must contain 'document_id'. Optional: 'classifier' (default "auto").
            state: Workflow state — expects 'user_id' key.
            org_id: Organization ID for multi-tenant isolation.

        Returns:
            Dict with type, confidence, vertical, reasoning, and sub_type.
        """
        document_id = config.get("document_id", "")
        user_id = state.get("user_id", "")

        # Check cache
        cache_key = (document_id, org_id)
        if cache_key in self._cache:
            logger.info(f"classifier_cache_hit doc_id={document_id} org_id={org_id}")
            return self._cache[cache_key]

        # Delegate to IntelligenceService
        try:
            request = ClassificationRequest(
                document_id=document_id,
                classifier=config.get("classifier", "auto"),
            )
            response = await self._intelligence_service.classify_document(
                request=request,
                org_id=org_id,
                user_id=user_id,
            )

            category_value = response.primary_category.value if hasattr(response.primary_category, "value") else str(response.primary_category)
            vertical = state.get("detected_vertical", DEFAULT_VERTICAL)

            result = {
                "type": category_value,
                "confidence": response.confidence,
                "vertical": vertical,
                "reasoning": response.reasoning,
                "sub_type": category_value,
            }

        except Exception as e:
            # Graceful degradation: return unknown/0.0/general on failure
            logger.warning(f"classifier_fallback doc_id={document_id} org_id={org_id} error={e}")
            result = {
                "type": "unknown",
                "confidence": 0.0,
                "vertical": DEFAULT_VERTICAL,
                "reasoning": None,
                "sub_type": "unknown",
            }

        # Cache result
        self._cache[cache_key] = result
        return result
