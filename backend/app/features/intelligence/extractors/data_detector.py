"""
Regex-based data pattern detector for chunk enrichment.

Detects percentages, currency amounts, trend indicators, and comparisons.
Zero dependencies, ~1ms latency.
"""

import re
from typing import Any, Dict


class DataDetector:
    """Regex-based detection of data patterns in text."""

    PERCENTAGE = re.compile(r"\d+\.?\d*\s*%")
    CURRENCY = re.compile(r"[\$€£¥]\s*[\d,]+\.?\d*")

    TRENDS = frozenset({
        "increased", "decreased", "grew", "declined", "rose", "fell",
        "surged", "dropped", "climbed", "plunged", "expanded", "contracted",
        "gained", "lost", "soared", "plummeted",
    })

    COMPARISONS = frozenset({
        "higher than", "lower than", "more than", "less than",
        "compared to", "versus", "relative to", "as opposed to",
        "in contrast to", "greater than", "fewer than",
    })

    def detect(self, text: str) -> Dict[str, Any]:
        """
        Detect data patterns in text.

        Returns:
            Dict with boolean flags and numerical density score.
        """
        text_lower = text.lower()
        words = text.split()
        numbers = re.findall(r"\d+\.?\d*", text)

        return {
            "has_percentages": bool(self.PERCENTAGE.search(text)),
            "has_currency": bool(self.CURRENCY.search(text)),
            "has_trends": any(t in text_lower for t in self.TRENDS),
            "has_comparisons": any(c in text_lower for c in self.COMPARISONS),
            "numerical_density": round(len(numbers) / max(len(words), 1), 4),
        }
