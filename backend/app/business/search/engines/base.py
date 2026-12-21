"""
Base interfaces and types for search engines.

Defines the ISearchEngine protocol that all search engine
implementations must follow.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Protocol, Tuple


@dataclass
class SearchEngineResult:
    """
    Result from a search engine operation.

    Contains the chunk/document information along with relevance scores
    and metadata from the search operation.
    """

    chunk_id: str
    document_id: str
    document_title: str = ""
    document_type: str = ""
    content: str = ""

    # Positioning within document
    page_number: Optional[int] = None
    chunk_index: int = 0

    # Relevance score (final combined score)
    score: float = 0.0

    # Component scores for hybrid search
    semantic_score: Optional[float] = None
    bm25_score: Optional[float] = None
    visual_score: Optional[float] = None  # ColPali visual retrieval score

    # Additional metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Optional highlight snippets
    highlights: Optional[List[str]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_title": self.document_title,
            "document_type": self.document_type,
            "content": self.content,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "score": self.score,
            "metadata": self.metadata,
            "highlights": self.highlights,
        }
        if self.semantic_score is not None:
            result["semantic_score"] = self.semantic_score
        if self.bm25_score is not None:
            result["bm25_score"] = self.bm25_score
        if self.visual_score is not None:
            result["visual_score"] = self.visual_score
        return result


@dataclass
class SearchEngineMetrics:
    """Metrics from a search engine operation."""

    total_candidates: int = 0
    filtered_count: int = 0
    returned_count: int = 0
    latency_ms: int = 0
    embedding_latency_ms: Optional[int] = None
    semantic_count: int = 0
    bm25_count: int = 0
    visual_count: int = 0


class ISearchEngine(Protocol):
    """
    Protocol for search engine implementations.

    All search engines (semantic, BM25, hybrid) must implement this interface.
    """

    @property
    def engine_type(self) -> str:
        """Return the type of this search engine."""
        ...

    async def search(
        self,
        query: str,
        org_id: str,
        top_k: int = 10,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
        min_score: float = 0.0,
        session=None,
    ) -> Tuple[List[SearchEngineResult], SearchEngineMetrics]:
        """
        Execute a search query.

        Args:
            query: The search query text
            org_id: Organization ID for tenant isolation
            top_k: Maximum number of results to return
            document_ids: Optional list of document IDs to scope the search
            collection_ids: Optional list of collection IDs to scope the search
            filters: Optional metadata filters
            min_score: Minimum score threshold

        Returns:
            Tuple of (results list, search metrics)
        """
        ...

    async def search_by_embedding(
        self,
        embedding: List[float],
        org_id: str,
        top_k: int = 10,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
        min_score: float = 0.0,
    ) -> Tuple[List[SearchEngineResult], SearchEngineMetrics]:
        """
        Search using a pre-computed embedding.

        Args:
            embedding: The query embedding vector
            org_id: Organization ID for tenant isolation
            top_k: Maximum number of results to return
            document_ids: Optional list of document IDs to scope the search
            collection_ids: Optional list of collection IDs to scope the search
            filters: Optional metadata filters
            min_score: Minimum score threshold

        Returns:
            Tuple of (results list, search metrics)
        """
        ...

    async def get_similar(
        self,
        chunk_id: str,
        org_id: str,
        top_k: int = 10,
        exclude_same_document: bool = True,
        min_score: float = 0.0,
    ) -> Tuple[List[SearchEngineResult], SearchEngineMetrics]:
        """
        Find chunks similar to a given chunk.

        Args:
            chunk_id: The source chunk ID
            org_id: Organization ID for tenant isolation
            top_k: Maximum number of results to return
            exclude_same_document: Whether to exclude chunks from the same document
            min_score: Minimum similarity score threshold

        Returns:
            Tuple of (results list, search metrics)
        """
        ...

    async def health_check(self) -> bool:
        """Check if the search engine is healthy."""
        ...


class IEmbeddingService(Protocol):
    """Protocol for embedding generation service."""

    async def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        ...

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        ...

    @property
    def embedding_dimension(self) -> int:
        """Return the dimension of generated embeddings."""
        ...
