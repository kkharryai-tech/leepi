"""
Query classifier for dynamic k optimization.

Classifies queries by complexity to determine optimal retrieval parameters.
"""

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from app.platform.logging import get_logger

logger = get_logger(__name__)


class QueryType(Enum):
    """Query complexity types with recommended k values."""
    
    FACTUAL = "factual"        # Simple fact lookup: k=3-5
    ANALYTICAL = "analytical"  # Requires analysis/synthesis: k=6-8
    COMPARATIVE = "comparative"  # Compare multiple items: k=10-15
    EXPLORATORY = "exploratory"  # Open-ended exploration: k=8-12


@dataclass
class ClassificationResult:
    """Result of query classification."""
    
    query_type: QueryType
    recommended_k: int
    confidence: float
    reasoning: str


class QueryClassifier:
    """
    Classify query complexity for dynamic k optimization.
    
    Uses heuristics to determine query type without LLM call,
    keeping latency minimal (~1-5ms).
    """
    
    # Keywords indicating different query types
    FACTUAL_PATTERNS = [
        r"\bwhat is\b", r"\bwho is\b", r"\bwhen did\b", r"\bwhere is\b",
        r"\bdefine\b", r"\blist\b", r"\bhow many\b", r"\bwhat does\b",
    ]
    
    COMPARATIVE_PATTERNS = [
        r"\bcompare\b", r"\bvs\b", r"\bversus\b", r"\bdifference between\b",
        r"\bbetter than\b", r"\bworse than\b", r"\bsimilar to\b",
        r"\bpros and cons\b", r"\badvantages\b", r"\bdisadvantages\b",
    ]
    
    ANALYTICAL_PATTERNS = [
        r"\bwhy\b", r"\bhow does\b", r"\bexplain\b", r"\banalyze\b",
        r"\bimpact of\b", r"\beffect of\b", r"\bcause\b", r"\brelationship\b",
        r"\bimplications\b", r"\bconsequences\b",
    ]
    
    EXPLORATORY_PATTERNS = [
        r"\btell me about\b", r"\boveriew\b", r"\bsummarize\b", r"\bwhat can you\b",
        r"\beverything about\b", r"\ball about\b", r"\bintroduction to\b",
    ]
    
    # Default k values per query type
    DEFAULT_K = {
        QueryType.FACTUAL: 4,
        QueryType.ANALYTICAL: 7,
        QueryType.COMPARATIVE: 12,
        QueryType.EXPLORATORY: 10,
    }
    
    def __init__(
        self,
        min_k: int = 3,
        max_k: int = 20,
        default_k: int = 6,
    ):
        """
        Initialize the query classifier.
        
        Args:
            min_k: Minimum k value
            max_k: Maximum k value
            default_k: Default k if classification fails
        """
        self._min_k = min_k
        self._max_k = max_k
        self._default_k = default_k
    
    def classify(self, query: str) -> ClassificationResult:
        """
        Classify a query and return recommended k value.
        
        Args:
            query: The user query to classify
            
        Returns:
            ClassificationResult with type, k, and reasoning
        """
        query_lower = query.lower().strip()
        
        # Check comparative first (usually needs most context)
        if self._matches_patterns(query_lower, self.COMPARATIVE_PATTERNS):
            return self._build_result(
                QueryType.COMPARATIVE,
                "Query involves comparison between multiple items"
            )
        
        # Check analytical
        if self._matches_patterns(query_lower, self.ANALYTICAL_PATTERNS):
            return self._build_result(
                QueryType.ANALYTICAL,
                "Query requires analysis or explanation"
            )
        
        # Check exploratory
        if self._matches_patterns(query_lower, self.EXPLORATORY_PATTERNS):
            return self._build_result(
                QueryType.EXPLORATORY,
                "Query is open-ended exploration"
            )
        
        # Check factual
        if self._matches_patterns(query_lower, self.FACTUAL_PATTERNS):
            return self._build_result(
                QueryType.FACTUAL,
                "Query seeks specific fact or definition"
            )
        
        # Use query length as fallback heuristic
        word_count = len(query.split())
        if word_count <= 5:
            return self._build_result(
                QueryType.FACTUAL,
                "Short query likely seeks specific information"
            )
        elif word_count >= 15:
            return self._build_result(
                QueryType.EXPLORATORY,
                "Long query likely exploratory"
            )
        else:
            return self._build_result(
                QueryType.ANALYTICAL,
                "Default classification for medium-length query"
            )
    
    def _matches_patterns(self, text: str, patterns: list) -> bool:
        """Check if text matches any pattern in the list."""
        for pattern in patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        return False
    
    def _build_result(
        self,
        query_type: QueryType,
        reasoning: str,
    ) -> ClassificationResult:
        """Build a classification result with bounded k value."""
        base_k = self.DEFAULT_K.get(query_type, self._default_k)
        bounded_k = max(self._min_k, min(self._max_k, base_k))
        
        logger.debug(
            "query_classified",
            query_type=query_type.value,
            recommended_k=bounded_k,
            reasoning=reasoning,
        )
        
        return ClassificationResult(
            query_type=query_type,
            recommended_k=bounded_k,
            confidence=0.8,  # Heuristic-based, fixed confidence
            reasoning=reasoning,
        )
