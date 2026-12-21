"""
Search engine implementations.

Provides semantic (vector), BM25 (keyword), and hybrid search engines.
"""

from app.business.search.engines.base import ISearchEngine, SearchEngineResult
from app.business.search.engines.semantic import SemanticSearchEngine
from app.business.search.engines.bm25 import BM25SearchEngine
from app.business.search.engines.hybrid import HybridSearchEngine
from app.business.search.engines.factory import (
    SearchEngineFactory,
    get_search_engine,
)

__all__ = [
    "ISearchEngine",
    "SearchEngineResult",
    "SemanticSearchEngine",
    "BM25SearchEngine",
    "HybridSearchEngine",
    "SearchEngineFactory",
    "get_search_engine",
]
