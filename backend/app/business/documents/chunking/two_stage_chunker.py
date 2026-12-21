"""
Two-stage (parent-child) chunker for improved retrieval.

Creates a hierarchy:
- Parent chunks (1200 chars, 200 overlap) — stored in PostgreSQL only, sent to LLM
- Child chunks (300 chars, 50 overlap) — embedded in Qdrant, used for vector search

At query time: search children → deduplicate by parent → return parent content to LLM.
"""

from dataclasses import dataclass, field
from typing import List

from app.business.documents.chunking.base import ChunkResult
from app.business.documents.chunking.config import ChunkingConfig
from app.business.documents.chunking.recursive_chunker import RecursiveChunker
from app.platform.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ChunkHierarchy:
    """A parent chunk with its child chunks."""

    parent: ChunkResult
    children: List[ChunkResult] = field(default_factory=list)

    @property
    def child_count(self) -> int:
        return len(self.children)


class TwoStageChunker:
    """
    Creates parent-child chunk hierarchy using existing RecursiveChunker.

    Parent chunks provide complete context for the LLM.
    Child chunks provide precise matching for vector search.
    """

    def __init__(self, config: ChunkingConfig):
        self.config = config
        self._parent_chunker = RecursiveChunker()
        self._child_chunker = RecursiveChunker()

    def chunk(self, text: str) -> List[ChunkHierarchy]:
        """
        Split text into a two-level hierarchy.

        Args:
            text: Full document text.

        Returns:
            List of ChunkHierarchy, each containing one parent and its children.
        """
        if not text or not text.strip():
            return []

        # Step 1: Create parent chunks (large, for LLM context)
        parents = self._parent_chunker.chunk(
            text,
            chunk_size=self.config.parent_chunk_size,
            chunk_overlap=self.config.parent_chunk_overlap,
        )

        result: List[ChunkHierarchy] = []

        for parent in parents:
            # Table chunks already preserve row boundaries from the
            # table-aware chunker — splitting them into smaller children
            # would destroy column-header-to-value mapping.  Use the
            # parent content directly as its own single child.
            if parent.metadata.get("chunk_type") == "table":
                table_child = ChunkResult(
                    content=parent.content,
                    start_char=parent.start_char,
                    end_char=parent.end_char,
                    token_count=parent.token_count,
                    metadata={
                        **parent.metadata,
                        "parent_start_char": parent.start_char,
                        "parent_end_char": parent.end_char,
                    },
                )
                result.append(ChunkHierarchy(parent=parent, children=[table_child]))
                continue

            # Step 2: Split each parent into children (small, for search)
            children = self._child_chunker.chunk(
                parent.content,
                chunk_size=self.config.child_chunk_size,
                chunk_overlap=self.config.child_chunk_overlap,
            )

            # Adjust child positions to be relative to the original document
            adjusted_children = []
            for child in children:
                adjusted = ChunkResult(
                    content=child.content,
                    start_char=parent.start_char + child.start_char,
                    end_char=parent.start_char + child.end_char,
                    token_count=child.token_count,
                    metadata={
                        **child.metadata,
                        "parent_start_char": parent.start_char,
                        "parent_end_char": parent.end_char,
                    },
                )
                adjusted_children.append(adjusted)

            result.append(ChunkHierarchy(parent=parent, children=adjusted_children))

        total_children = sum(h.child_count for h in result)
        logger.info(
            "two_stage_chunking_complete",
            parent_count=len(result),
            child_count=total_children,
            parent_size=self.config.parent_chunk_size,
            child_size=self.config.child_chunk_size,
        )

        return result
