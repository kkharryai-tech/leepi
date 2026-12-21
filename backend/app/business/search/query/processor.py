"""
Query processor orchestrating classification and expansion.

Provides a unified interface for query preprocessing.
"""

import time
from dataclasses import dataclass
from typing import Optional, List

from app.platform.logging import get_logger
from app.business.search.query.classifier import QueryClassifier, QueryType, ClassificationResult
from app.business.search.query.expander import QueryExpander, ExpansionResult, ILLMExpander

logger = get_logger(__name__)


@dataclass
class ProcessedQuery:
    """Result of query processing."""
    
    original_query: str
    expanded_queries: List[str]
    query_type: QueryType
    recommended_k: int
    classification_reasoning: str
    expansion_method: str
    total_latency_ms: int
    
    @property
    def all_queries(self) -> List[str]:
        """Get all queries for parallel retrieval."""
        return [self.original_query] + self.expanded_queries


class QueryProcessor:
    """
    Orchestrates query classification and expansion.
    
    Combines classifier and expander into a single preprocessing step.
    """
    
    def __init__(
        self,
        classifier: Optional[QueryClassifier] = None,
        expander: Optional[QueryExpander] = None,
        enable_classification: bool = True,
        enable_expansion: bool = True,
    ):
        """
        Initialize the query processor.
        
        Args:
            classifier: Query classifier for dynamic k
            expander: Query expander for variations
            enable_classification: Whether to classify queries
            enable_expansion: Whether to expand queries
        """
        self._classifier = classifier or QueryClassifier()
        self._expander = expander or QueryExpander(use_llm=False)  # Default to heuristics
        self._enable_classification = enable_classification
        self._enable_expansion = enable_expansion
    
    async def process(
        self,
        query: str,
        force_k: Optional[int] = None,
    ) -> ProcessedQuery:
        """
        Process a query through classification and expansion.
        
        Args:
            query: The user query to process
            force_k: Override recommended k value
            
        Returns:
            ProcessedQuery with all preprocessing results
        """
        start_time = time.perf_counter()
        
        # Classification (sync, ~1ms)
        if self._enable_classification and force_k is None:
            classification = self._classifier.classify(query)
            query_type = classification.query_type
            recommended_k = classification.recommended_k
            reasoning = classification.reasoning
        else:
            query_type = QueryType.ANALYTICAL
            recommended_k = force_k or 6
            reasoning = "classification disabled" if not self._enable_classification else "k forced"
        
        # Expansion (async, ~0ms heuristic or ~200ms LLM)
        if self._enable_expansion:
            expansion = await self._expander.expand(query)
            expanded_queries = expansion.expanded_queries
            expansion_method = expansion.method
        else:
            expanded_queries = []
            expansion_method = "disabled"
        
        total_latency_ms = int((time.perf_counter() - start_time) * 1000)
        
        logger.info(
            "query_processing_completed",
            query_length=len(query),
            query_type=query_type.value,
            recommended_k=recommended_k,
            expansion_count=len(expanded_queries),
            expansion_method=expansion_method,
            latency_ms=total_latency_ms,
        )
        
        return ProcessedQuery(
            original_query=query,
            expanded_queries=expanded_queries,
            query_type=query_type,
            recommended_k=recommended_k,
            classification_reasoning=reasoning,
            expansion_method=expansion_method,
            total_latency_ms=total_latency_ms,
        )
    
    @classmethod
    def create_with_llm(
        cls,
        llm_expander: ILLMExpander,
        min_k: int = 3,
        max_k: int = 20,
        num_variations: int = 3,
    ) -> "QueryProcessor":
        """
        Factory method to create processor with LLM expansion.
        
        Args:
            llm_expander: LLM provider for expansion
            min_k: Minimum k value
            max_k: Maximum k value
            num_variations: Number of query variations
            
        Returns:
            Configured QueryProcessor
        """
        return cls(
            classifier=QueryClassifier(min_k=min_k, max_k=max_k),
            expander=QueryExpander(
                llm_expander=llm_expander,
                use_llm=True,
                num_variations=num_variations,
            ),
            enable_classification=True,
            enable_expansion=True,
        )
    
    @classmethod
    def create_heuristic_only(
        cls,
        min_k: int = 3,
        max_k: int = 20,
        num_variations: int = 2,
    ) -> "QueryProcessor":
        """
        Factory method to create processor with heuristic-only expansion.
        
        Zero LLM latency for speed-critical scenarios.
        
        Args:
            min_k: Minimum k value
            max_k: Maximum k value
            num_variations: Number of query variations
            
        Returns:
            Configured QueryProcessor
        """
        return cls(
            classifier=QueryClassifier(min_k=min_k, max_k=max_k),
            expander=QueryExpander(
                use_llm=False,
                num_variations=num_variations,
            ),
            enable_classification=True,
            enable_expansion=True,
        )
