"""
Context builder component for the RAG pipeline.

Builds the context string from retrieved chunks, managing token limits.
"""

from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import tiktoken

from app.platform.logging import get_logger
from app.business.rag.pipeline.base import (
    IContextBuilder,
    RetrievedChunk,
    BuiltContext,
)

logger = get_logger(__name__)


class ContextBuilder:
    """
    Builds context from retrieved chunks.

    Handles token counting and truncation to ensure context
    fits within the model's context window.
    """

    # Default encoding for token counting (cl100k_base is used by GPT-4, Claude, etc.)
    DEFAULT_ENCODING = "cl100k_base"

    def __init__(
        self,
        max_tokens: int = 4000,
        encoding_name: str = DEFAULT_ENCODING,
        summary_max_display_chars: int = 200,
    ):
        """
        Initialize the context builder.

        Args:
            max_tokens: Maximum tokens for context
            encoding_name: Tiktoken encoding name for token counting
            summary_max_display_chars: Max chars for summary in grouped context headers
        """
        self._max_tokens = max_tokens
        self._encoding_name = encoding_name
        self._summary_max_display_chars = summary_max_display_chars
        try:
            self._tokenizer = tiktoken.get_encoding(encoding_name)
        except Exception:
            # Fallback to cl100k_base if the specified encoding is not available
            logger.warning(
                "encoding_not_found",
                encoding=encoding_name,
                fallback=self.DEFAULT_ENCODING,
            )
            self._tokenizer = tiktoken.get_encoding(self.DEFAULT_ENCODING)

    def build_context(
        self,
        chunks: List[RetrievedChunk],
        max_tokens: Optional[int] = None,
        include_metadata: bool = True,
    ) -> BuiltContext:
        """
        Build context string from chunks, respecting token limit.

        Args:
            chunks: List of retrieved chunks
            max_tokens: Maximum tokens (overrides default)
            include_metadata: Whether to include document metadata

        Returns:
            BuiltContext with text, used chunks, and token count
        """
        effective_max_tokens = max_tokens or self._max_tokens

        context_parts = []
        used_chunks = []
        total_tokens = 0
        truncated = False

        for i, chunk in enumerate(chunks):
            # Format chunk with or without metadata
            if include_metadata:
                chunk_text = self._format_chunk_with_metadata(i + 1, chunk)
            else:
                chunk_text = self._format_chunk_simple(i + 1, chunk)

            # Count tokens
            chunk_tokens = self._count_tokens(chunk_text)

            # Check if we can add this chunk
            if total_tokens + chunk_tokens > effective_max_tokens:
                truncated = True
                logger.debug(
                    "context_truncated",
                    used_chunks=len(used_chunks),
                    total_chunks=len(chunks),
                    total_tokens=total_tokens,
                    max_tokens=effective_max_tokens,
                )
                break

            context_parts.append(chunk_text)
            used_chunks.append(chunk)
            total_tokens += chunk_tokens

        context_text = "\n\n".join(context_parts)

        logger.info(
            "context_built",
            chunks_used=len(used_chunks),
            total_chunks=len(chunks),
            total_tokens=total_tokens,
            max_tokens=effective_max_tokens,
            truncated=truncated,
        )

        return BuiltContext(
            text=context_text,
            chunks=used_chunks,
            token_count=total_tokens,
            truncated=truncated,
        )

    def _format_chunk_with_metadata(
        self,
        index: int,
        chunk: RetrievedChunk,
    ) -> str:
        """Format a chunk with document metadata.

        Uses [Source N] as the primary label to reinforce numeric citation.
        Document title and page are secondary metadata on a separate line.
        """
        header = f"[Source {index}]"
        meta_parts = []
        if chunk.document_title:
            meta_parts.append(f"From: {chunk.document_title}")
        if chunk.page_number:
            meta_parts.append(f"Page {chunk.page_number}")
        meta_line = f"\n({', '.join(meta_parts)})" if meta_parts else ""
        return f"{header}{meta_line}\n{chunk.content}"

    def _format_chunk_simple(
        self,
        index: int,
        chunk: RetrievedChunk,
    ) -> str:
        """Format a chunk without metadata."""
        return f"[{index}] {chunk.content}"

    def _count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self._tokenizer.encode(text))

    def estimate_tokens(self, text: str) -> int:
        """
        Public method to estimate tokens in text.

        Useful for external callers to check token counts.
        """
        return self._count_tokens(text)

    def get_remaining_tokens(
        self,
        current_tokens: int,
        max_tokens: Optional[int] = None,
    ) -> int:
        """Calculate remaining tokens available."""
        effective_max = max_tokens or self._max_tokens
        return max(0, effective_max - current_tokens)

    def _group_chunks_by_document(
        self,
        chunks: List[RetrievedChunk],
    ) -> List[Tuple[str, str, List[RetrievedChunk]]]:
        """Group chunks by document_id, sorted by best score per group.

        Args:
            chunks: Flat list of chunks (may span multiple documents)

        Returns:
            List of (doc_id, doc_title, chunks) tuples.
            Groups ordered by highest chunk score (best-scoring doc first).
            Chunks within each group keep their original score order.
        """
        if not chunks:
            return []

        # Collect chunks per document, preserving insertion order
        doc_groups: Dict[str, Tuple[str, List[RetrievedChunk]]] = OrderedDict()
        for chunk in chunks:
            doc_id = chunk.document_id
            if doc_id not in doc_groups:
                doc_groups[doc_id] = (chunk.document_title, [])
            doc_groups[doc_id][1].append(chunk)

        # Sort groups by best chunk score (highest first)
        sorted_groups = sorted(
            doc_groups.items(),
            key=lambda item: max(c.score for c in item[1][1]),
            reverse=True,
        )

        return [
            (doc_id, title, group_chunks)
            for doc_id, (title, group_chunks) in sorted_groups
        ]

    def build_context_grouped(
        self,
        chunks: List[RetrievedChunk],
        max_tokens: Optional[int] = None,
        include_metadata: bool = True,
        max_token_share: float = 0.7,
    ) -> BuiltContext:
        """Build context with document-grouped layout.

        Groups chunks by document with clear headers between groups.
        Sequential [Source N] numbering across all groups.

        Args:
            chunks: List of retrieved chunks (may span multiple documents)
            max_tokens: Maximum tokens (overrides default)
            include_metadata: Whether to include document metadata
            max_token_share: Max fraction of token budget per document (0.1-1.0)

        Returns:
            BuiltContext with grouped text, used chunks, and token count
        """
        effective_max_tokens = max_tokens or self._max_tokens
        per_doc_max = int(effective_max_tokens * max_token_share)

        groups = self._group_chunks_by_document(chunks)

        context_parts: List[str] = []
        used_chunks: List[RetrievedChunk] = []
        total_tokens = 0
        source_index = 0
        truncated = False

        for doc_id, doc_title, group_chunks in groups:
            # Add document header
            header = f"═══ Document: {doc_title} ═══"

            # Add summary line if available (from first chunk's metadata)
            summary_text = ""
            for gc in group_chunks:
                raw_summary = gc.metadata.get("doc_auto_summary", "")
                if raw_summary:
                    max_chars = self._summary_max_display_chars
                    truncated_summary = raw_summary[:max_chars]
                    if len(raw_summary) > max_chars:
                        truncated_summary += "..."
                    summary_text = f"Summary: {truncated_summary}"
                    break

            if summary_text:
                header = f"{header}\n{summary_text}"

            header_tokens = self._count_tokens(header)

            # Check if we can fit even the header
            if total_tokens + header_tokens > effective_max_tokens:
                truncated = True
                break

            doc_tokens = 0
            doc_parts: List[str] = [header]
            doc_used: List[RetrievedChunk] = []

            for chunk in group_chunks:
                source_index += 1

                if include_metadata:
                    chunk_text = self._format_chunk_with_metadata(source_index, chunk)
                else:
                    chunk_text = self._format_chunk_simple(source_index, chunk)

                chunk_tokens = self._count_tokens(chunk_text)

                # Check per-document token cap
                if doc_tokens + chunk_tokens > per_doc_max:
                    truncated = True
                    logger.debug(
                        "doc_token_cap_reached",
                        doc_id=doc_id,
                        doc_tokens=doc_tokens,
                        per_doc_max=per_doc_max,
                    )
                    # Decrement source_index since this chunk won't be used
                    source_index -= 1
                    break

                # Check global token cap
                if total_tokens + header_tokens + doc_tokens + chunk_tokens > effective_max_tokens:
                    truncated = True
                    source_index -= 1
                    break

                doc_parts.append(chunk_text)
                doc_used.append(chunk)
                doc_tokens += chunk_tokens

            # Only add this document group if it has at least one chunk
            if doc_used:
                context_parts.append("\n\n".join(doc_parts))
                used_chunks.extend(doc_used)
                total_tokens += header_tokens + doc_tokens

        context_text = "\n\n".join(context_parts)

        logger.info(
            "context_built_grouped",
            chunks_used=len(used_chunks),
            total_chunks=len(chunks),
            doc_groups=len(groups),
            total_tokens=total_tokens,
            max_tokens=effective_max_tokens,
            truncated=truncated,
        )

        return BuiltContext(
            text=context_text,
            chunks=used_chunks,
            token_count=total_tokens,
            truncated=truncated,
        )


class AdaptiveContextBuilder(ContextBuilder):
    """
    Advanced context builder with adaptive strategies.

    Can adjust chunk inclusion based on relevance scores,
    diversity, and other factors.
    """

    def __init__(
        self,
        max_tokens: int = 4000,
        diversity_threshold: float = 0.8,
        min_chunk_score: float = 0.0,
        enable_multi_doc_grouping: bool = True,
        max_token_share: float = 0.7,
        summary_max_display_chars: int = 200,
    ):
        """
        Initialize adaptive context builder.

        Args:
            max_tokens: Maximum tokens for context
            diversity_threshold: Score threshold for similar chunks
            min_chunk_score: Minimum score to include a chunk
                            NOTE: Default is 0.0 to work with both similarity scores (0-1)
                            and RRF scores from hybrid search (~0.01-0.02)
            enable_multi_doc_grouping: Group chunks by document when 2+ docs present
            max_token_share: Max fraction of token budget per document (0.1-1.0)
            summary_max_display_chars: Max chars for summary in grouped context headers
        """
        super().__init__(max_tokens=max_tokens, summary_max_display_chars=summary_max_display_chars)
        self._diversity_threshold = diversity_threshold
        self._min_chunk_score = min_chunk_score
        self._enable_multi_doc_grouping = enable_multi_doc_grouping
        self._max_token_share = max_token_share

    def build_context(
        self,
        chunks: List[RetrievedChunk],
        max_tokens: Optional[int] = None,
        include_metadata: bool = True,
    ) -> BuiltContext:
        """
        Build context with adaptive chunk selection.

        Filters chunks by minimum score and avoids including
        highly similar chunks from the same document.
        When multi-doc grouping is enabled and chunks span 2+ documents,
        groups chunks by document with clear headers.
        """
        # Filter by minimum score
        filtered_chunks = [
            c for c in chunks if c.score >= self._min_chunk_score
        ]

        # Remove near-duplicate chunks from same document
        diverse_chunks = self._select_diverse_chunks(filtered_chunks)

        # Check if multi-doc grouping should activate
        if self._enable_multi_doc_grouping and diverse_chunks:
            unique_doc_ids = {c.document_id for c in diverse_chunks}
            if len(unique_doc_ids) >= 2:
                return self.build_context_grouped(
                    chunks=diverse_chunks,
                    max_tokens=max_tokens,
                    include_metadata=include_metadata,
                    max_token_share=self._max_token_share,
                )

        # Single-doc or grouping disabled — use original flat context
        return super().build_context(
            chunks=diverse_chunks,
            max_tokens=max_tokens,
            include_metadata=include_metadata,
        )

    def _select_diverse_chunks(
        self,
        chunks: List[RetrievedChunk],
    ) -> List[RetrievedChunk]:
        """
        Select diverse chunks, avoiding near-duplicates.

        Keeps chunks that are from different documents or have
        sufficiently different content.
        """
        if not chunks:
            return []

        selected = [chunks[0]]
        seen_docs_chunks = {
            chunks[0].document_id: {chunks[0].chunk_index}
        }

        for chunk in chunks[1:]:
            doc_id = chunk.document_id

            # Always include if from a new document
            if doc_id not in seen_docs_chunks:
                selected.append(chunk)
                seen_docs_chunks[doc_id] = {chunk.chunk_index}
                continue

            # Skip adjacency check when chunk_index is None (e.g. visual chunks)
            if chunk.chunk_index is None:
                selected.append(chunk)
                continue

            # Check if this is a nearby chunk from the same document
            existing_indices = seen_docs_chunks[doc_id]
            is_adjacent = any(
                abs(chunk.chunk_index - idx) <= 1
                for idx in existing_indices
                if idx is not None
            )

            # Only include non-adjacent chunks or high-scoring ones
            if not is_adjacent or chunk.score >= self._diversity_threshold:
                selected.append(chunk)
                seen_docs_chunks[doc_id].add(chunk.chunk_index)

        logger.debug(
            "diverse_chunks_selected",
            original=len(chunks),
            selected=len(selected),
        )

        return selected
