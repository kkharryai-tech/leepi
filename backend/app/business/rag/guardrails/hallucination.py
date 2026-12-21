"""
Hallucination detection guardrail.

Checks if the response contains claims not supported by the context.
"""

import re
from typing import List, Optional, Any

from app.platform.logging import get_logger
from app.platform.llm.protocol import ILLMProvider, Message
from app.platform.observability import traced
from app.business.rag.guardrails.base import (
    BaseGuardrail,
    GuardrailCheckResult,
    GuardrailAction,
    GuardrailSeverity,
)

logger = get_logger(__name__)


class HallucinationGuardrail(BaseGuardrail):
    """
    Detects potential hallucinations in responses.

    Uses multiple strategies to detect hallucinations:
    1. Citation coverage check - Are claims supported by citations?
    2. Keyword matching - Do key terms appear in context?
    3. LLM verification (optional) - Ask LLM to verify claims

    This guardrail is critical for ensuring response accuracy.
    """

    # Prompt for LLM-based verification
    VERIFICATION_PROMPT = """You are a fact-checker. Your task is to verify if a response is fully supported by the given context.

Context:
{context}

Response to verify:
{response}

Check if ALL claims in the response are supported by the context.

If the response is fully supported, respond: VERIFIED
If there are unsupported claims, respond: HALLUCINATION: [list the unsupported claims]

Be strict - if a claim makes assumptions beyond the context, flag it."""

    def __init__(
        self,
        llm_provider: Optional[ILLMProvider] = None,
        use_llm_verification: bool = False,
        min_citation_coverage: float = 0.3,
        words_per_citation: int = 120,
        context_preview_chars: int = 3000,
        response_preview_chars: int = 1000,
        verify_max_tokens: int = 200,
    ):
        """
        Initialize the hallucination guardrail.

        Args:
            llm_provider: Optional LLM for verification
            use_llm_verification: Whether to use LLM for verification
            min_citation_coverage: Minimum required citation coverage
            words_per_citation: Expected words per citation for coverage calc
            context_preview_chars: Max chars of context sent to LLM verification
            response_preview_chars: Max chars of response sent to LLM verification
            verify_max_tokens: Max tokens for LLM verification call
        """
        super().__init__(
            name="hallucination_detector",
            guardrail_type="hallucination",
        )
        self._llm_provider = llm_provider
        self._use_llm_verification = use_llm_verification and llm_provider is not None
        self._min_citation_coverage = min_citation_coverage
        self._words_per_citation = words_per_citation
        self._context_preview_chars = context_preview_chars
        self._response_preview_chars = response_preview_chars
        self._verify_max_tokens = verify_max_tokens

    @traced("hallucination_check")
    async def _perform_check(
        self,
        query: str,
        response: str,
        context: str,
        citations: Optional[List[Any]] = None,
    ) -> GuardrailCheckResult:
        """
        Check for hallucinations in the response.

        Steps:
        1. Check citation coverage
        2. Check keyword grounding
        3. Optionally use LLM verification
        """
        logger.debug(
            "hallucination_check_started",
            response_length=len(response),
            context_length=len(context),
        )

        issues = []
        severity = GuardrailSeverity.LOW

        # 1. Citation coverage check
        citation_result = self._check_citation_coverage(response, citations)
        if not citation_result["passed"]:
            issues.append(f"Low citation coverage: {citation_result['coverage']:.0%}")
            if citation_result["coverage"] < 0.1:
                severity = GuardrailSeverity.HIGH
            elif citation_result["coverage"] < 0.2:
                severity = GuardrailSeverity.MEDIUM

        # 2. Keyword grounding check
        grounding_result = self._check_keyword_grounding(response, context)
        if not grounding_result["passed"]:
            issues.append(f"Ungrounded terms: {', '.join(grounding_result['ungrounded_terms'][:3])}")
            if len(grounding_result["ungrounded_terms"]) > 5:
                severity = max(severity, GuardrailSeverity.MEDIUM)

        # 3. LLM verification (if enabled)
        llm_result = None
        if self._use_llm_verification and issues:
            llm_result = await self._llm_verification(response, context)
            if not llm_result["verified"]:
                issues.extend(llm_result.get("unsupported_claims", []))
                severity = GuardrailSeverity.HIGH

        # Determine action
        passed = len(issues) == 0
        if passed:
            action = GuardrailAction.PASS
        elif severity == GuardrailSeverity.HIGH:
            action = GuardrailAction.WARN  # Could be BLOCK for stricter settings
        else:
            action = GuardrailAction.WARN

        logger.info(
            "hallucination_check_completed",
            passed=passed,
            issues_count=len(issues),
            severity=severity.value,
            action=action.value,
        )

        return GuardrailCheckResult(
            guardrail_type=self._guardrail_type,
            passed=passed,
            action=action,
            severity=severity,
            details={
                "citation_coverage": citation_result.get("coverage", 0),
                "ungrounded_terms": grounding_result.get("ungrounded_terms", []),
                "llm_verified": llm_result.get("verified") if llm_result else None,
            },
            message="; ".join(issues) if issues else "Response appears well-grounded",
            confidence=0.8 if self._use_llm_verification else 0.6,
        )

    def _check_citation_coverage(
        self,
        response: str,
        citations: Optional[List[Any]],
    ) -> dict:
        """Check if response has adequate citation coverage."""
        if not citations:
            return {"passed": False, "coverage": 0.0}

        # Count citation markers in response
        citation_pattern = r"\[(\d+)\]"
        matches = re.findall(citation_pattern, response)

        if not matches:
            return {"passed": False, "coverage": 0.0}

        # Calculate coverage based on response length
        # Expect roughly one citation per words_per_citation words
        words = len(response.split())
        expected_citations = max(1, words // self._words_per_citation)
        actual_citations = len(set(matches))

        coverage = min(1.0, actual_citations / expected_citations)
        passed = coverage >= self._min_citation_coverage

        return {"passed": passed, "coverage": coverage}

    def _check_keyword_grounding(
        self,
        response: str,
        context: str,
    ) -> dict:
        """Check if key terms in response appear in context."""
        # Extract potential factual claims (nouns, numbers, names)
        # Simplified heuristic: check for capitalized words and numbers

        response_lower = response.lower()
        context_lower = context.lower()

        # Find proper nouns (capitalized words not at sentence start)
        proper_nouns = re.findall(r"(?<=[.?!]\s)[A-Z][a-z]+|(?<=\s)[A-Z][a-z]+", response)

        # Find numbers and dates
        numbers = re.findall(r"\b\d+(?:\.\d+)?%?\b", response)

        # Find technical terms (words with special characters or unusual patterns)
        technical_terms = re.findall(r"\b[A-Z]{2,}\b|\b[a-z]+[A-Z][a-z]+\b", response)

        # Check grounding
        ungrounded = []

        for term in proper_nouns[:10]:  # Limit to avoid false positives
            if term.lower() not in context_lower:
                ungrounded.append(term)

        for num in numbers[:5]:
            if num not in context:
                ungrounded.append(num)

        for term in technical_terms[:5]:
            if term.lower() not in context_lower:
                ungrounded.append(term)

        # Allow some ungrounded terms (common words, etc.)
        threshold = max(3, len(proper_nouns + numbers + technical_terms) // 5)
        passed = len(ungrounded) <= threshold

        return {"passed": passed, "ungrounded_terms": ungrounded}

    async def _llm_verification(
        self,
        response: str,
        context: str,
    ) -> dict:
        """Use LLM to verify response against context."""
        if not self._llm_provider:
            return {"verified": True}

        try:
            prompt = self.VERIFICATION_PROMPT.format(
                context=context[:self._context_preview_chars],
                response=response[:self._response_preview_chars],
            )

            result = await self._llm_provider.generate(
                messages=[Message.user(prompt)],
                temperature=0,  # Deterministic for consistency
                max_tokens=self._verify_max_tokens,
            )

            verification_text = result.content.strip()

            if verification_text.startswith("VERIFIED"):
                return {"verified": True}
            elif verification_text.startswith("HALLUCINATION:"):
                claims = verification_text[len("HALLUCINATION:"):].strip()
                return {
                    "verified": False,
                    "unsupported_claims": [c.strip() for c in claims.split(",")],
                }
            else:
                # Unable to parse, assume verified
                return {"verified": True}

        except Exception as e:
            logger.warning(
                "llm_verification_failed",
                error=str(e),
            )
            return {"verified": True}  # Fail open
