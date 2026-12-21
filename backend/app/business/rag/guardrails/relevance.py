"""
Relevance guardrail.

Checks if the response is relevant to the query.
"""

import re
from typing import List, Optional, Any

from app.platform.logging import get_logger
from app.business.rag.guardrails.base import (
    BaseGuardrail,
    GuardrailCheckResult,
    GuardrailAction,
    GuardrailSeverity,
)

logger = get_logger(__name__)


class RelevanceGuardrail(BaseGuardrail):
    """
    Checks if the response is relevant to the query.

    Uses multiple strategies:
    1. Keyword overlap between query and response
    2. Topic consistency check
    3. Response completeness check

    This guardrail ensures the response actually addresses the user's question.
    """

    # Common stop words to ignore in relevance checks
    STOP_WORDS = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "must", "shall", "can", "need", "dare",
        "ought", "used", "to", "of", "in", "for", "on", "with", "at", "by",
        "from", "as", "into", "through", "during", "before", "after", "above",
        "below", "between", "under", "again", "further", "then", "once", "here",
        "there", "when", "where", "why", "how", "all", "each", "few", "more",
        "most", "other", "some", "such", "no", "nor", "not", "only", "own",
        "same", "so", "than", "too", "very", "just", "and", "but", "if", "or",
        "because", "until", "while", "this", "that", "these", "those", "what",
        "which", "who", "whom", "i", "you", "he", "she", "it", "we", "they",
        "me", "him", "her", "us", "them", "my", "your", "his", "its", "our",
        "their", "mine", "yours", "hers", "ours", "theirs",
    }

    # Phrases that indicate inability to answer
    UNABLE_PHRASES = [
        "i don't have",
        "i cannot",
        "i'm unable",
        "not enough information",
        "cannot find",
        "no information",
        "doesn't contain",
        "not mentioned",
        "not available",
    ]

    def __init__(
        self,
        min_keyword_overlap: float = 0.2,
        min_response_length: int = 50,
    ):
        """
        Initialize the relevance guardrail.

        Args:
            min_keyword_overlap: Minimum keyword overlap ratio
            min_response_length: Minimum response length in characters
        """
        super().__init__(
            name="relevance_checker",
            guardrail_type="relevance",
        )
        self._min_keyword_overlap = min_keyword_overlap
        self._min_response_length = min_response_length

    async def _perform_check(
        self,
        query: str,
        response: str,
        context: str,
        citations: Optional[List[Any]] = None,
    ) -> GuardrailCheckResult:
        """
        Check if response is relevant to the query.

        Steps:
        1. Check response length
        2. Check keyword overlap
        3. Check for "unable to answer" patterns
        4. Check topic consistency
        """
        logger.debug(
            "relevance_check_started",
            query_length=len(query),
            response_length=len(response),
        )

        issues = []
        severity = GuardrailSeverity.LOW

        # 1. Response length check
        if len(response.strip()) < self._min_response_length:
            issues.append("Response is too short")
            severity = GuardrailSeverity.MEDIUM

        # 2. Keyword overlap check
        overlap_result = self._check_keyword_overlap(query, response)
        if not overlap_result["passed"]:
            issues.append(f"Low query relevance: {overlap_result['overlap']:.0%}")
            severity = max(severity, GuardrailSeverity.MEDIUM)

        # 3. Unable to answer check
        unable_result = self._check_unable_to_answer(response)
        if unable_result["is_unable"]:
            # This is not necessarily a failure - it might be appropriate
            if unable_result["has_explanation"]:
                # If there's a good explanation, it's acceptable
                pass
            else:
                issues.append("Response indicates inability to answer without explanation")
                severity = GuardrailSeverity.LOW

        # 4. Topic consistency check
        topic_result = self._check_topic_consistency(query, response, context)
        if not topic_result["passed"]:
            issues.append("Response may be off-topic")
            severity = max(severity, GuardrailSeverity.MEDIUM)

        # Determine action
        passed = len(issues) == 0
        if passed:
            action = GuardrailAction.PASS
        elif severity == GuardrailSeverity.HIGH:
            action = GuardrailAction.BLOCK
        else:
            action = GuardrailAction.WARN

        logger.info(
            "relevance_check_completed",
            passed=passed,
            issues_count=len(issues),
            severity=severity.value,
            keyword_overlap=overlap_result.get("overlap", 0),
        )

        return GuardrailCheckResult(
            guardrail_type=self._guardrail_type,
            passed=passed,
            action=action,
            severity=severity,
            details={
                "keyword_overlap": overlap_result.get("overlap", 0),
                "is_unable_response": unable_result.get("is_unable", False),
                "topic_consistent": topic_result.get("passed", True),
            },
            message="; ".join(issues) if issues else "Response is relevant to query",
            confidence=0.7,
        )

    def _check_keyword_overlap(
        self,
        query: str,
        response: str,
    ) -> dict:
        """Check keyword overlap between query and response."""
        # Extract keywords from query
        query_words = set(
            word.lower()
            for word in re.findall(r"\b\w+\b", query)
            if word.lower() not in self.STOP_WORDS and len(word) > 2
        )

        if not query_words:
            return {"passed": True, "overlap": 1.0}

        # Check which query words appear in response
        response_lower = response.lower()
        found_words = sum(1 for word in query_words if word in response_lower)

        overlap = found_words / len(query_words)
        passed = overlap >= self._min_keyword_overlap

        return {"passed": passed, "overlap": overlap}

    def _check_unable_to_answer(
        self,
        response: str,
    ) -> dict:
        """Check if response indicates inability to answer."""
        response_lower = response.lower()

        is_unable = any(phrase in response_lower for phrase in self.UNABLE_PHRASES)

        # If unable, check if there's a helpful explanation
        has_explanation = False
        if is_unable:
            # Look for helpful follow-up patterns
            helpful_patterns = [
                "however",
                "instead",
                "you could",
                "try",
                "alternatively",
                "based on",
            ]
            has_explanation = any(p in response_lower for p in helpful_patterns)

        return {"is_unable": is_unable, "has_explanation": has_explanation}

    def _check_topic_consistency(
        self,
        query: str,
        response: str,
        context: str,
    ) -> dict:
        """Check if response stays on topic with query and context."""
        # Extract main topics from query (simplified)
        query_nouns = set(re.findall(r"\b[A-Z][a-z]+\b|\b[a-z]{4,}\b", query.lower()))
        query_nouns -= self.STOP_WORDS

        if not query_nouns:
            return {"passed": True}

        # Check if response mentions query topics
        response_lower = response.lower()
        topics_mentioned = sum(1 for noun in query_nouns if noun in response_lower)

        # Require at least some topic overlap
        if len(query_nouns) > 0:
            topic_coverage = topics_mentioned / len(query_nouns)
            passed = topic_coverage >= 0.3  # At least 30% topic coverage
        else:
            passed = True

        return {"passed": passed, "topic_coverage": topic_coverage if query_nouns else 1.0}
