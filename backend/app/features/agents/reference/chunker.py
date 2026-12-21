"""RefPackChunker — splits long reference text into overlapping chunks.

Used by fetchers that produce records longer than the chunk_size threshold
(e.g., CFR sections, tax code sections, textbook chapters). Short records
pass through as a single chunk.

Typical usage:
    chunker = RefPackChunker(chunk_size=500, chunk_overlap=50)
    chunks = chunker.chunk("Long text...", {"pack_name": "cfr_real_estate", "section": "24.1"})
"""

from typing import Any


class RefPackChunker:
    """Splits text into overlapping chunks with metadata propagation.

    Records shorter than chunk_size are returned as-is (single chunk).
    Longer records are split at chunk_size boundaries with chunk_overlap
    character overlap. Each chunk gets all original metadata plus a
    chunk_index field.

    Attributes:
        _chunk_size: Maximum characters per chunk.
        _chunk_overlap: Overlap characters between consecutive chunks.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ) -> None:
        """Initialize chunker.

        Args:
            chunk_size: Maximum characters per chunk.
            chunk_overlap: Overlap characters between consecutive chunks.
        """
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    def chunk(
        self,
        content: str,
        metadata: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Split content into chunks with metadata propagation.

        Args:
            content: Text to split.
            metadata: Metadata dict to propagate to all chunks.

        Returns:
            List of dicts with 'content' and 'metadata' (includes chunk_index).
        """
        if len(content) <= self._chunk_size:
            return [
                {
                    "content": content,
                    "metadata": {**metadata, "chunk_index": 0},
                }
            ]

        chunks = []
        start = 0
        chunk_index = 0
        step = self._chunk_size - self._chunk_overlap

        while start < len(content):
            end = start + self._chunk_size
            chunk_text = content[start:end]
            chunks.append(
                {
                    "content": chunk_text,
                    "metadata": {**metadata, "chunk_index": chunk_index},
                }
            )
            chunk_index += 1
            start += step

        return chunks
