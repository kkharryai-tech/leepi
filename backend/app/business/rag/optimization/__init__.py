"""
RAG Query Optimization Module.

Provides query enhancement techniques for improved search results:
- Query Expansion: Generate alternative phrasings with synonyms
- HyDE: Generate hypothetical answers for better semantic matching

Expected Impact:
- +15% accuracy improvement
- Better recall for vague queries
- Minimal cost increase (~$0.001 per query)
"""

from .query_optimizer import QueryOptimizer

__all__ = ["QueryOptimizer"]
