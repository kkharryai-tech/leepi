"""
Query expander for improved retrieval recall.

Generates query variations using LLM or heuristics.
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Optional, List, Protocol

from app.platform.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ExpansionResult:
    """Result of query expansion."""
    
    original_query: str
    expanded_queries: List[str]
    latency_ms: int
    method: str  # "llm", "heuristic", "disabled"
    
    @property
    def all_queries(self) -> List[str]:
        """Get all queries including original."""
        return [self.original_query] + self.expanded_queries


class ILLMExpander(Protocol):
    """Protocol for LLM-based expansion."""
    
    async def generate_variations(
        self,
        query: str,
        num_variations: int,
    ) -> List[str]:
        """Generate query variations using LLM."""
        ...


class QueryExpander:
    """
    Generate query variations for improved recall.
    
    Can use LLM for high-quality expansion or fall back to
    heuristics for zero-latency operation.
    """
    
    # Common synonyms for query terms
    SYNONYMS = {
        "revenue": ["income", "sales", "earnings"],
        "cost": ["expense", "spending", "expenditure"],
        "profit": ["earnings", "net income", "margin"],
        "increase": ["growth", "rise", "gain"],
        "decrease": ["decline", "drop", "reduction"],
        "employee": ["staff", "worker", "personnel"],
        "company": ["organization", "firm", "business"],
        "product": ["item", "goods", "offering"],
    }
    
    EXPANSION_PROMPT = """Given the following search query, generate {num_variations} alternative phrasings 
that would help find the same information. Consider synonyms, related terms, and different ways to ask.

Original query: {query}

Return ONLY the alternative queries, one per line, without numbering or bullets."""

    def __init__(
        self,
        llm_expander: Optional[ILLMExpander] = None,
        use_llm: bool = True,
        num_variations: int = 3,
        timeout_ms: int = 1000,
    ):
        """
        Initialize the query expander.
        
        Args:
            llm_expander: Optional LLM provider for expansion
            use_llm: Whether to use LLM (vs heuristics only)
            num_variations: Number of variations to generate
            timeout_ms: Timeout for LLM expansion
        """
        self._llm_expander = llm_expander
        self._use_llm = use_llm and llm_expander is not None
        self._num_variations = num_variations
        self._timeout_ms = timeout_ms
    
    async def expand(self, query: str) -> ExpansionResult:
        """
        Expand a query into multiple variations.
        
        Args:
            query: The original query to expand
            
        Returns:
            ExpansionResult with original and expanded queries
        """
        start_time = time.perf_counter()
        
        if self._use_llm and self._llm_expander:
            try:
                variations = await self._expand_with_llm(query)
                latency_ms = int((time.perf_counter() - start_time) * 1000)
                
                logger.info(
                    "query_expansion_completed",
                    method="llm",
                    variation_count=len(variations),
                    latency_ms=latency_ms,
                )
                
                return ExpansionResult(
                    original_query=query,
                    expanded_queries=variations,
                    latency_ms=latency_ms,
                    method="llm",
                )
            except Exception as e:
                logger.warning(
                    "llm_expansion_failed_fallback_to_heuristic",
                    error=str(e),
                )
                # Fall back to heuristic
        
        # Use heuristic expansion
        variations = self._expand_with_heuristics(query)
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        
        logger.info(
            "query_expansion_completed",
            method="heuristic",
            variation_count=len(variations),
            latency_ms=latency_ms,
        )
        
        return ExpansionResult(
            original_query=query,
            expanded_queries=variations,
            latency_ms=latency_ms,
            method="heuristic",
        )
    
    async def _expand_with_llm(self, query: str) -> List[str]:
        """Expand query using LLM with timeout."""
        try:
            result = await asyncio.wait_for(
                self._llm_expander.generate_variations(
                    query,
                    self._num_variations,
                ),
                timeout=self._timeout_ms / 1000,
            )
            return result[:self._num_variations]
        except asyncio.TimeoutError:
            logger.warning("llm_expansion_timeout", timeout_ms=self._timeout_ms)
            raise
    
    def _expand_with_heuristics(self, query: str) -> List[str]:
        """
        Expand query using simple heuristics (synonym replacement).
        
        Very fast (~0ms) but less sophisticated than LLM.
        """
        variations = []
        query_lower = query.lower()
        
        # Find matching synonyms and create variations
        for word, synonyms in self.SYNONYMS.items():
            if word in query_lower:
                for syn in synonyms[:2]:  # Limit to 2 synonyms per word
                    variation = query.replace(word, syn)
                    if variation != query and variation not in variations:
                        variations.append(variation)
        
        # If no synonyms found, create simple variations
        if not variations:
            # Add quotation marks for exact phrase matching
            if '"' not in query:
                variations.append(f'"{query}"')
            
            # Split into key terms
            words = query.split()
            if len(words) >= 3:
                # Use just the key terms (drop stop words)
                stop_words = {"the", "a", "an", "is", "are", "was", "were", "what", "how"}
                key_terms = [w for w in words if w.lower() not in stop_words]
                if key_terms and key_terms != words:
                    variations.append(" ".join(key_terms))
        
        return variations[:self._num_variations]
