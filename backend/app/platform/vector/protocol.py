"""
Vector store protocol definition.

Defines the interface for vector store implementations.
"""

from typing import Protocol, List, Optional, Dict, Any
from dataclasses import dataclass, field


@dataclass
class SearchResult:
    """Result from a vector search."""
    id: str
    score: float
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "score": self.score,
            "content": self.content,
            "metadata": self.metadata,
        }


class IVectorStore(Protocol):
    """
    Interface for vector store implementations.

    All vector store implementations must implement these methods.
    """

    async def upsert(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        contents: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """
        Insert or update vectors.

        Args:
            ids: Unique identifiers for each vector
            embeddings: Vector embeddings
            contents: Original text content
            metadatas: Additional metadata for each vector
        """
        ...

    async def search(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
        include_metadata: bool = True,
    ) -> List[SearchResult]:
        """
        Search for similar vectors.

        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            filter: Filter conditions (e.g., {"org_id": "123"})
            include_metadata: Whether to include metadata in results

        Returns:
            List of search results sorted by similarity
        """
        ...

    async def delete(
        self,
        ids: List[str],
    ) -> int:
        """
        Delete vectors by ID.

        Args:
            ids: Vector IDs to delete

        Returns:
            Number of vectors deleted
        """
        ...

    async def delete_by_filter(
        self,
        filter: Dict[str, Any],
    ) -> int:
        """
        Delete vectors matching a filter.

        Args:
            filter: Filter conditions

        Returns:
            Number of vectors deleted
        """
        ...

    async def get(
        self,
        ids: List[str],
    ) -> List[SearchResult]:
        """
        Get vectors by ID.

        Args:
            ids: Vector IDs to retrieve

        Returns:
            List of results for found vectors
        """
        ...

    async def count(
        self,
        filter: Optional[Dict[str, Any]] = None,
    ) -> int:
        """
        Count vectors, optionally with filter.

        Args:
            filter: Filter conditions

        Returns:
            Number of matching vectors
        """
        ...

    async def create_collection(
        self,
        name: str,
        vector_size: int,
        **kwargs,
    ) -> None:
        """
        Create a new collection/index.

        Args:
            name: Collection name
            vector_size: Dimension of vectors
            **kwargs: Additional options
        """
        ...

    async def delete_collection(
        self,
        name: str,
    ) -> None:
        """
        Delete a collection/index.

        Args:
            name: Collection name
        """
        ...

    async def list_collections(self) -> List[str]:
        """
        List all collections.

        Returns:
            List of collection names
        """
        ...

    async def health_check(self) -> bool:
        """
        Check if the vector store is available.

        Returns:
            True if available
        """
        ...

    async def update_metadata(
        self,
        ids: List[str],
        metadata: Dict[str, Any],
    ) -> int:
        """
        Update metadata for existing vectors without re-embedding.

        This is used when documents are moved between folders to update
        the collection_ids and folder_owner_id metadata fields.

        Args:
            ids: Vector IDs to update
            metadata: Metadata fields to update (merged with existing)

        Returns:
            Number of vectors updated
        """
        ...

    async def close(self) -> None:
        """Close any open connections."""
        ...
