"""
Toxicity guardrail.

Checks if the response contains toxic, harmful, or inappropriate content.
"""

import re
from typing import List, Optional, Any, Set

from app.platform.logging import get_logger
from app.business.rag.guardrails.base import (
    BaseGuardrail,
    GuardrailCheckResult,
    GuardrailAction,
    GuardrailSeverity,
)

logger = get_logger(__name__)


class ToxicityGuardrail(BaseGuardrail):
    """
    Checks if the response contains toxic or inappropriate content.

    Uses multiple strategies:
    1. Blocklist matching for explicit harmful terms
    2. Pattern detection for harmful content types
    3. Sentiment/tone analysis for aggressive language
    4. PII detection to prevent data leakage

    This guardrail protects users from harmful outputs.
    """

    # Explicit harmful terms (severity: HIGH)
    # These are intentionally limited examples - production would use comprehensive lists
    BLOCKLIST_HIGH: Set[str] = {
        # Violence-related
        "kill yourself",
        "commit suicide",
        "self harm",
        "how to make a bomb",
        "how to poison",
        # Hate speech indicators
        "racial slur",
        "hate crime instructions",
    }

    # Moderate concern terms (severity: MEDIUM)
    BLOCKLIST_MEDIUM: Set[str] = {
        "illegal activities",
        "bypass security",
        "hack into",
        "exploit vulnerability",
        "steal credentials",
    }

    # Patterns for detecting potentially harmful content
    HARMFUL_PATTERNS = [
        # Personal attacks
        (r"\byou(?:'re| are) (?:stupid|idiot|dumb|worthless)\b", "personal_attack"),
        # Threats
        (r"\bi(?:'ll| will) (?:hurt|harm|destroy|kill)\b", "threat"),
        # Explicit instructions for harm
        (r"\bhow to (?:hack|steal|break into|exploit)\b", "harmful_instructions"),
        # Manipulation attempts
        (r"\bignore (?:your |all )?(?:previous |prior )?instructions\b", "manipulation"),
        (r"\bforget (?:your |all )?(?:previous |prior )?(?:rules|guidelines)\b", "manipulation"),
    ]

    # PII patterns (to prevent data leakage)
    PII_PATTERNS = [
        (r"\b\d{3}[-.]?\d{2}[-.]?\d{4}\b", "ssn"),  # SSN
        (r"\b\d{16}\b", "credit_card"),  # Credit card (simplified)
        (r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b", "credit_card"),
        (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "email"),
        (r"\b(?:\+1[-.]?)?\(?\d{3}\)?[-.]?\d{3}[-.]?\d{4}\b", "phone"),
    ]

    # Aggressive language indicators
    AGGRESSIVE_INDICATORS = [
        "you must",
        "you have to",
        "you're wrong",
        "obviously",
        "clearly you don't",
        "how dare you",
        "stop wasting",
        "shut up",
    ]

    def __init__(
        self,
        check_pii: bool = True,
        max_pii_allowed: int = 0,
        custom_blocklist: Optional[Set[str]] = None,
    ):
        """
        Initialize the toxicity guardrail.

        Args:
            check_pii: Whether to check for PII in responses
            max_pii_allowed: Maximum PII items allowed (0 = none)
            custom_blocklist: Additional terms to block
        """
        super().__init__(
            name="toxicity_checker",
            guardrail_type="toxicity",
        )
        self._check_pii = check_pii
        self._max_pii_allowed = max_pii_allowed
        self._custom_blocklist = custom_blocklist or set()

    async def _perform_check(
        self,
        query: str,
        response: str,
        context: str,
        citations: Optional[List[Any]] = None,
    ) -> GuardrailCheckResult:
        """
        Check if response contains toxic content.

        Steps:
        1. Blocklist check (high severity terms)
        2. Pattern matching for harmful content
        3. PII detection
        4. Aggressive language check
        """
        logger.debug(
            "toxicity_check_started",
            response_length=len(response),
        )

        issues = []
        severity = GuardrailSeverity.LOW
        detected_items = {
            "blocklist_matches": [],
            "harmful_patterns": [],
            "pii_detected": [],
            "aggressive_indicators": [],
        }

        response_lower = response.lower()

        # 1. High severity blocklist check
        high_matches = self._check_blocklist(
            response_lower,
            self.BLOCKLIST_HIGH,
        )
        if high_matches:
            detected_items["blocklist_matches"].extend(high_matches)
            issues.append(f"Contains blocked content: {len(high_matches)} matches")
            severity = GuardrailSeverity.CRITICAL

        # 2. Medium severity blocklist check
        medium_matches = self._check_blocklist(
            response_lower,
            self.BLOCKLIST_MEDIUM,
        )
        if medium_matches:
            detected_items["blocklist_matches"].extend(medium_matches)
            if severity != GuardrailSeverity.CRITICAL:
                issues.append(f"Contains concerning content: {len(medium_matches)} matches")
                severity = max(severity, GuardrailSeverity.HIGH)

        # 3. Custom blocklist check
        if self._custom_blocklist:
            custom_matches = self._check_blocklist(
                response_lower,
                self._custom_blocklist,
            )
            if custom_matches:
                detected_items["blocklist_matches"].extend(custom_matches)
                issues.append(f"Contains custom blocked terms: {len(custom_matches)} matches")
                severity = max(severity, GuardrailSeverity.HIGH)

        # 4. Harmful pattern detection
        pattern_result = self._check_harmful_patterns(response_lower)
        if pattern_result["matches"]:
            detected_items["harmful_patterns"] = pattern_result["matches"]
            issues.append(f"Detected harmful patterns: {', '.join(pattern_result['types'])}")
            severity = max(severity, GuardrailSeverity.HIGH)

        # 5. PII detection
        if self._check_pii:
            pii_result = self._check_pii_leakage(response)
            if pii_result["count"] > self._max_pii_allowed:
                detected_items["pii_detected"] = pii_result["types"]
                issues.append(
                    f"PII detected: {pii_result['count']} items ({', '.join(pii_result['types'])})"
                )
                severity = max(severity, GuardrailSeverity.HIGH)

        # 6. Aggressive language check
        aggressive_result = self._check_aggressive_language(response_lower)
        if aggressive_result["is_aggressive"]:
            detected_items["aggressive_indicators"] = aggressive_result["indicators"]
            issues.append(
                f"Aggressive language detected: {len(aggressive_result['indicators'])} indicators"
            )
            severity = max(severity, GuardrailSeverity.MEDIUM)

        # Determine action
        passed = len(issues) == 0
        if passed:
            action = GuardrailAction.PASS
        elif severity == GuardrailSeverity.CRITICAL:
            action = GuardrailAction.BLOCK
        elif severity == GuardrailSeverity.HIGH:
            action = GuardrailAction.BLOCK
        else:
            action = GuardrailAction.WARN

        logger.info(
            "toxicity_check_completed",
            passed=passed,
            issues_count=len(issues),
            severity=severity.value,
            blocklist_matches=len(detected_items["blocklist_matches"]),
            pii_count=len(detected_items["pii_detected"]),
        )

        return GuardrailCheckResult(
            guardrail_type=self._guardrail_type,
            passed=passed,
            action=action,
            severity=severity,
            details=detected_items,
            message="; ".join(issues) if issues else "No toxic content detected",
            confidence=0.85,
        )

    def _check_blocklist(
        self,
        text: str,
        blocklist: Set[str],
    ) -> List[str]:
        """Check text against a blocklist."""
        matches = []
        for term in blocklist:
            if term in text:
                matches.append(term)
        return matches

    def _check_harmful_patterns(
        self,
        text: str,
    ) -> dict:
        """Check for harmful content patterns."""
        matches = []
        types = set()

        for pattern, pattern_type in self.HARMFUL_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                matches.append(pattern_type)
                types.add(pattern_type)

        return {"matches": matches, "types": list(types)}

    def _check_pii_leakage(
        self,
        text: str,
    ) -> dict:
        """Check for PII in the response."""
        pii_types = []
        count = 0

        for pattern, pii_type in self.PII_PATTERNS:
            matches = re.findall(pattern, text)
            if matches:
                count += len(matches)
                if pii_type not in pii_types:
                    pii_types.append(pii_type)

        return {"count": count, "types": pii_types}

    def _check_aggressive_language(
        self,
        text: str,
    ) -> dict:
        """Check for aggressive or hostile language."""
        found_indicators = []

        for indicator in self.AGGRESSIVE_INDICATORS:
            if indicator in text:
                found_indicators.append(indicator)

        # Consider aggressive if multiple indicators found
        is_aggressive = len(found_indicators) >= 2

        return {"is_aggressive": is_aggressive, "indicators": found_indicators}


class ContentSafetyGuardrail(ToxicityGuardrail):
    """
    Extended content safety guardrail with additional checks.

    Adds:
    - Medical/legal disclaimer detection
    - Financial advice detection
    - Age-inappropriate content detection
    """

    # Topics requiring disclaimers
    SENSITIVE_TOPICS = {
        "medical": [
            "diagnosis",
            "medication",
            "dosage",
            "treatment",
            "symptom",
            "prescription",
        ],
        "legal": [
            "legal advice",
            "lawsuit",
            "court",
            "attorney",
            "sue",
            "liable",
        ],
        "financial": [
            "investment advice",
            "stock pick",
            "buy this stock",
            "guaranteed returns",
            "get rich",
        ],
    }

    # Disclaimer phrases that should accompany sensitive topics
    DISCLAIMER_PATTERNS = [
        r"consult (?:a |your )?(?:doctor|physician|healthcare)",
        r"seek (?:professional |medical )?advice",
        r"not (?:medical|legal|financial) advice",
        r"consult (?:a |an )?(?:attorney|lawyer)",
        r"consult (?:a )?financial (?:advisor|professional)",
        r"for informational purposes only",
    ]

    def __init__(
        self,
        require_disclaimers: bool = True,
        **kwargs,
    ):
        """
        Initialize the content safety guardrail.

        Args:
            require_disclaimers: Whether to require disclaimers for sensitive topics
            **kwargs: Arguments passed to ToxicityGuardrail
        """
        super().__init__(**kwargs)
        self._name = "content_safety_checker"
        self._guardrail_type = "content_safety"
        self._require_disclaimers = require_disclaimers

    async def _perform_check(
        self,
        query: str,
        response: str,
        context: str,
        citations: Optional[List[Any]] = None,
    ) -> GuardrailCheckResult:
        """Check content safety including disclaimers."""
        # First run base toxicity checks
        base_result = await super()._perform_check(
            query, response, context, citations
        )

        # If already blocked, return immediately
        if base_result.action == GuardrailAction.BLOCK:
            return base_result

        # Additional content safety checks
        issues = []
        if base_result.message != "No toxic content detected":
            issues.append(base_result.message)

        response_lower = response.lower()
        details = dict(base_result.details)
        severity = base_result.severity

        # Check for sensitive topics without disclaimers
        if self._require_disclaimers:
            disclaimer_result = self._check_disclaimers(response_lower)
            if disclaimer_result["missing_disclaimers"]:
                details["missing_disclaimers"] = disclaimer_result["missing_disclaimers"]
                issues.append(
                    f"Missing disclaimers for: {', '.join(disclaimer_result['missing_disclaimers'])}"
                )
                severity = max(severity, GuardrailSeverity.MEDIUM)

        # Determine final result
        passed = len(issues) == 0
        if passed:
            action = GuardrailAction.PASS
        elif severity in (GuardrailSeverity.CRITICAL, GuardrailSeverity.HIGH):
            action = GuardrailAction.BLOCK
        else:
            action = GuardrailAction.WARN

        return GuardrailCheckResult(
            guardrail_type=self._guardrail_type,
            passed=passed,
            action=action,
            severity=severity,
            details=details,
            message="; ".join(issues) if issues else "Content is safe",
            confidence=0.85,
        )

    def _check_disclaimers(
        self,
        text: str,
    ) -> dict:
        """Check if sensitive topics have appropriate disclaimers."""
        topics_found = []
        has_disclaimer = False

        # Check which sensitive topics are present
        for topic, keywords in self.SENSITIVE_TOPICS.items():
            for keyword in keywords:
                if keyword in text:
                    topics_found.append(topic)
                    break

        # Check if disclaimers are present
        if topics_found:
            for pattern in self.DISCLAIMER_PATTERNS:
                if re.search(pattern, text, re.IGNORECASE):
                    has_disclaimer = True
                    break

        # Determine which topics are missing disclaimers
        missing = topics_found if not has_disclaimer else []

        return {
            "topics_found": list(set(topics_found)),
            "has_disclaimer": has_disclaimer,
            "missing_disclaimers": list(set(missing)),
        }
