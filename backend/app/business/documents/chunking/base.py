"""
Base protocol and data classes for text chunkers.

All chunkers must implement the IChunker protocol and return ChunkResult objects.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Protocol, Optional


@dataclass
class ChunkResult:
    """
    Result of chunking a piece of text.

    Attributes:
        content: The chunk text content
        start_char: Starting character position in original text
        end_char: Ending character position in original text
        token_count: Number of tokens in the chunk
        metadata: Additional metadata about the chunk
    """
    content: str
    start_char: int
    end_char: int
    token_count: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def char_count(self) -> int:
        """Get character count of the chunk."""
        return len(self.content)

    @property
    def word_count(self) -> int:
        """Get word count of the chunk."""
        return len(self.content.split())


class IChunker(Protocol):
    """
    Protocol for text chunking strategies.

    All chunkers must implement the chunk method that splits text
    into a list of ChunkResult objects.
    """

    def chunk(
        self,
        text: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> List[ChunkResult]:
        """
        Split text into chunks.

        Args:
            text: Text to split into chunks
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between consecutive chunks

        Returns:
            List of ChunkResult objects
        """
        ...

    def count_tokens(self, text: str) -> int:
        """
        Count the number of tokens in text.

        Args:
            text: Text to count tokens for

        Returns:
            Number of tokens
        """
        ...
