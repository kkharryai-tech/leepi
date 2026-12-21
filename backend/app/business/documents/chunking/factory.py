"""
Chunker factory for creating text chunking strategies.

Provides a unified interface for creating chunkers based on strategy name.
"""

from typing import Optional

from app.platform.logging import get_logger
from app.business.documents.chunking.base import IChunker
from app.business.documents.chunking.recursive_chunker import RecursiveChunker
from app.business.documents.chunking.semantic_chunker import SemanticChunker

logger = get_logger(__name__)


class ChunkerFactory:
    """
    Factory for creating text chunkers.

    Provides a simple interface for getting chunker instances
    based on strategy name.
    """

    # Available strategies
    STRATEGIES = {
        "recursive": RecursiveChunker,
        "semantic": SemanticChunker,
    }

    # Default strategy
    DEFAULT_STRATEGY = "semantic"

    def __init__(self, encoding_name: str = "cl100k_base"):
        """
        Initialize chunker factory.

        Args:
            encoding_name: Tiktoken encoding name for token counting
        """
        self.encoding_name = encoding_name
        self._chunkers: dict = {}

    def get_chunker(
        self,
        strategy: str = "recursive",
        **kwargs,
    ) -> IChunker:
        """
        Get a chunker instance for the specified strategy.

        Args:
            strategy: Chunking strategy name ("recursive" or "semantic")
            **kwargs: Additional arguments passed to the chunker

        Returns:
            IChunker instance

        Raises:
            ValueError: If strategy is not supported
        """
        strategy = strategy.lower()

        if strategy not in self.STRATEGIES:
            raise ValueError(
                f"Unknown chunking strategy: {strategy}. "
                f"Available: {list(self.STRATEGIES.keys())}"
            )

        # Create chunker with specified options
        chunker_class = self.STRATEGIES[strategy]

        # Add default encoding if not specified
        if "encoding_name" not in kwargs:
            kwargs["encoding_name"] = self.encoding_name

        logger.debug(f"Creating {strategy} chunker", kwargs=kwargs)

        return chunker_class(**kwargs)

    def get_recursive_chunker(
        self,
        separators: Optional[list] = None,
        keep_separator: bool = True,
    ) -> RecursiveChunker:
        """
        Get a recursive chunker instance.

        Args:
            separators: Custom separator hierarchy
            keep_separator: Whether to keep separators in output

        Returns:
            RecursiveChunker instance
        """
        return RecursiveChunker(
            separators=separators,
            encoding_name=self.encoding_name,
            keep_separator=keep_separator,
        )

    def get_semantic_chunker(
        self,
        min_chunk_size: int = 100,
        preserve_paragraphs: bool = True,
        preserve_sentences: bool = True,
    ) -> SemanticChunker:
        """
        Get a semantic chunker instance.

        Args:
            min_chunk_size: Minimum chunk size in characters
            preserve_paragraphs: Try to keep paragraphs together
            preserve_sentences: Try to keep sentences together

        Returns:
            SemanticChunker instance
        """
        return SemanticChunker(
            encoding_name=self.encoding_name,
            min_chunk_size=min_chunk_size,
            preserve_paragraphs=preserve_paragraphs,
            preserve_sentences=preserve_sentences,
        )

    @classmethod
    def get_available_strategies(cls) -> list:
        """Get list of available chunking strategies."""
        return list(cls.STRATEGIES.keys())


# Global factory instance
_factory: Optional[ChunkerFactory] = None


def get_chunker_factory() -> ChunkerFactory:
    """Get the global chunker factory instance."""
    global _factory
    if _factory is None:
        _factory = ChunkerFactory()
    return _factory
