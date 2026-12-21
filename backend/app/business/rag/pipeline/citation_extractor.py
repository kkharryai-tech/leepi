"""
Citation extractor component for the RAG pipeline.

Extracts and formats citations from LLM responses.
"""

import re
from typing import List, Tuple, Set, Dict

from app.platform.logging import get_logger
from app.business.rag.pipeline.base import (
    ICitationExtractor,
    RetrievedChunk,
    ExtractedCitation,
    CitationExtractionResult,
)

logger = get_logger(__name__)


class CitationExtractor:
    """
    Extracts citations from LLM responses.

    Parses citation markers like [1], [2], etc. and maps them
    to source chunks, generating formatted citations with metadata.
    """

    # Color palette for citation highlighting
    CITATION_COLORS = [
        "#3B82F6",  # Blue
        "#10B981",  # Green
        "#F59E0B",  # Amber
        "#EF4444",  # Red
        "#8B5CF6",  # Purple
        "#EC4899",  # Pink
        "#06B6D4",  # Cyan
        "#84CC16",  # Lime
        "#F97316",  # Orange
        "#14B8A6",  # Teal
    ]

    # Regex pattern for citation markers
    CITATION_PATTERN = r"\[(\d+)\]"

    # Pattern for bracketed title references like [Document_Title] or [Document Title]
    # Requires 3+ chars starting with alpha to avoid false positives on [OK], [yes], etc.
    # Excludes common non-citation bracket patterns like [Figure N], [Table N], [Note]
    TITLE_CITATION_PATTERN = r"\[([A-Za-z][A-Za-z0-9_ ./-]{2,})\]"

    # Words that should NOT be treated as document title citations
    TITLE_EXCLUSIONS = frozenset({
        "figure", "table", "note", "notes", "example", "see",
        "emphasis", "sic", "citation", "ref", "ibid",
    })

    def __init__(
        self,
        max_snippet_length: int = 200,
    ):
        """
        Initialize citation extractor.

        Args:
            max_snippet_length: Maximum length for citation text snippets
        """
        self._max_snippet_length = max_snippet_length

    def extract_citations(
        self,
        response: str,
        chunks: List[RetrievedChunk],
    ) -> CitationExtractionResult:
        """
        Extract and format citations from response.

        First normalizes title-based citations (e.g., [Python_Guide]) to numeric
        format [N], then extracts all numeric [N] citations and maps to chunks.

        Args:
            response: The LLM response text
            chunks: The source chunks used in context

        Returns:
            CitationExtractionResult with formatted response and citations
        """
        # Step 1: Normalize title-based citations to numeric format
        normalized_response = self._normalize_title_citations(response, chunks)

        # Step 2: Extract numeric citations from normalized response
        citations = []
        seen_indices: Set[int] = set()
        unique_documents: Set[str] = set()

        matches = re.findall(self.CITATION_PATTERN, normalized_response)

        for match in matches:
            index = int(match)

            # Validate index
            if index < 1 or index > len(chunks):
                logger.debug(
                    "invalid_citation_index",
                    index=index,
                    max_index=len(chunks),
                )
                continue

            # Skip duplicates
            if index in seen_indices:
                continue

            seen_indices.add(index)
            chunk = chunks[index - 1]
            unique_documents.add(chunk.document_id)

            citation = ExtractedCitation(
                index=index,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                document_title=chunk.document_title,
                text=self._extract_snippet(chunk.content),
                page_number=chunk.page_number,
                relevance_score=chunk.score,
                highlight_color=self._get_color(index),
            )
            citations.append(citation)

        # Sort citations by index
        citations.sort(key=lambda c: c.index)

        # Calculate coverage score
        coverage_score = self._calculate_coverage(normalized_response, citations)

        logger.info(
            "citations_extracted",
            citation_count=len(citations),
            unique_documents=len(unique_documents),
            coverage_score=coverage_score,
        )

        return CitationExtractionResult(
            formatted_response=normalized_response,
            citations=citations,
            unique_documents=len(unique_documents),
            coverage_score=coverage_score,
        )

    def _build_title_index(
        self,
        chunks: List[RetrievedChunk],
    ) -> Dict[str, int]:
        """
        Build a mapping of normalized document titles to chunk indices (1-based).

        Handles case-insensitive matching and underscore/space variants.
        """
        title_to_index: Dict[str, int] = {}
        for i, chunk in enumerate(chunks):
            title = chunk.document_title.strip()
            if not title:
                continue
            index = i + 1
            # Store multiple normalized forms for flexible matching
            lower = title.lower()
            normalized = lower.replace("_", " ")
            title_to_index[lower] = index
            title_to_index[normalized] = index
            # Also store with underscores replaced by spaces and vice versa
            if "_" in lower:
                title_to_index[lower.replace("_", " ")] = index
            if " " in lower:
                title_to_index[lower.replace(" ", "_")] = index
        return title_to_index

    def _normalize_title_citations(
        self,
        response: str,
        chunks: List[RetrievedChunk],
    ) -> str:
        """
        Replace title-based citation patterns with numeric [N] format.

        Scans for [DocumentTitle] patterns and maps them to chunk indices
        using case-insensitive title matching.

        Args:
            response: LLM response text
            chunks: Source chunks for title-to-index mapping

        Returns:
            Response with title citations replaced by numeric ones
        """
        if not chunks:
            return response

        title_to_index = self._build_title_index(chunks)
        if not title_to_index:
            return response

        # Find all bracketed title-like patterns
        def replace_title(match: re.Match) -> str:
            matched_text = match.group(1).strip()

            # Skip if it looks like a common non-citation pattern
            first_word = matched_text.split()[0].lower() if matched_text.split() else ""
            if first_word in self.TITLE_EXCLUSIONS:
                return match.group(0)

            # Skip if it contains digits after a word (e.g., "Figure 1", "Table 2")
            if re.match(r"^[A-Za-z]+\s+\d+$", matched_text):
                return match.group(0)

            # Try to match against known titles
            normalized = matched_text.lower().replace("_", " ")
            index = title_to_index.get(normalized)

            if index is None:
                # Try with underscores
                index = title_to_index.get(matched_text.lower())

            if index is None:
                # Try prefix matching for truncated titles
                for title_key, idx in title_to_index.items():
                    if (len(normalized) >= 5 and title_key.startswith(normalized)) or \
                       (len(title_key) >= 5 and normalized.startswith(title_key)):
                        index = idx
                        break

            if index is not None:
                return f"[{index}]"

            # No match — leave as-is
            return match.group(0)

        normalized = re.sub(self.TITLE_CITATION_PATTERN, replace_title, response)

        if normalized != response:
            logger.info(
                "title_citations_normalized",
                original_length=len(response),
                normalized_length=len(normalized),
            )

        return normalized

    def _extract_snippet(self, content: str) -> str:
        """
        Extract a meaningful snippet from chunk content.

        Tries to find a complete sentence or meaningful fragment.
        """
        content = content.strip()

        if len(content) <= self._max_snippet_length:
            return content

        # Try to find a complete sentence within the limit
        truncated = content[:self._max_snippet_length]

        # Look for sentence-ending punctuation
        last_period = truncated.rfind(". ")
        last_question = truncated.rfind("? ")
        last_exclamation = truncated.rfind("! ")

        # Find the last sentence end
        last_sentence_end = max(last_period, last_question, last_exclamation)

        if last_sentence_end > self._max_snippet_length // 2:
            return truncated[:last_sentence_end + 1]

        # Fall back to word boundary
        last_space = truncated.rfind(" ")
        if last_space > self._max_snippet_length // 2:
            return truncated[:last_space] + "..."

        return truncated + "..."

    def _get_color(self, index: int) -> str:
        """Get highlight color for a citation index."""
        return self.CITATION_COLORS[(index - 1) % len(self.CITATION_COLORS)]

    def _calculate_coverage(
        self,
        response: str,
        citations: List[ExtractedCitation],
    ) -> float:
        """
        Calculate how much of the response is covered by citations.

        Returns a score from 0 to 1 indicating citation density.
        """
        if not response or not citations:
            return 0.0

        # Count words in response
        words = response.split()
        total_words = len(words)

        if total_words == 0:
            return 0.0

        # Count words near citation markers
        # A simple heuristic: words within 50 chars of a citation marker are "covered"
        citation_positions = [m.start() for m in re.finditer(self.CITATION_PATTERN, response)]

        if not citation_positions:
            return 0.0

        # Calculate coverage based on citation density
        # More citations and better distribution = higher coverage
        coverage_ranges = []
        for pos in citation_positions:
            start = max(0, pos - 100)
            end = min(len(response), pos + 50)
            coverage_ranges.append((start, end))

        # Merge overlapping ranges
        merged_ranges = self._merge_ranges(coverage_ranges)

        # Calculate covered character count
        covered_chars = sum(end - start for start, end in merged_ranges)
        coverage_score = min(1.0, covered_chars / len(response))

        return round(coverage_score, 2)

    def _merge_ranges(
        self,
        ranges: List[Tuple[int, int]],
    ) -> List[Tuple[int, int]]:
        """Merge overlapping ranges."""
        if not ranges:
            return []

        sorted_ranges = sorted(ranges, key=lambda x: x[0])
        merged = [sorted_ranges[0]]

        for start, end in sorted_ranges[1:]:
            last_start, last_end = merged[-1]

            if start <= last_end:
                # Overlapping, merge
                merged[-1] = (last_start, max(last_end, end))
            else:
                # Non-overlapping, add new range
                merged.append((start, end))

        return merged


class EnhancedCitationExtractor(CitationExtractor):
    """
    Enhanced citation extractor with additional features.

    Can inject citation markers if missing and provide
    better coverage analysis.
    """

    def __init__(
        self,
        max_snippet_length: int = 200,
        auto_cite_threshold: float = 0.8,
    ):
        """
        Initialize enhanced citation extractor.

        Args:
            max_snippet_length: Maximum snippet length
            auto_cite_threshold: Similarity threshold for auto-citation
        """
        super().__init__(max_snippet_length=max_snippet_length)
        self._auto_cite_threshold = auto_cite_threshold

    def extract_citations(
        self,
        response: str,
        chunks: List[RetrievedChunk],
        auto_cite: bool = False,
    ) -> CitationExtractionResult:
        """
        Extract citations with optional auto-citation.

        If auto_cite is True, will attempt to add citation markers
        for statements that closely match source content.
        """
        # First, extract explicit citations
        result = super().extract_citations(response, chunks)

        # Optionally add auto-citations
        if auto_cite and result.coverage_score < 0.5:
            # This would require embedding similarity - simplified for now
            logger.debug(
                "auto_cite_skipped",
                reason="embedding_comparison_not_implemented",
            )

        return result

    def format_citations_for_display(
        self,
        citations: List[ExtractedCitation],
    ) -> str:
        """
        Format citations as a numbered list for display.

        Useful for showing sources at the end of a response.
        """
        if not citations:
            return ""

        lines = ["\n\n**Sources:**"]
        for citation in citations:
            line = f"[{citation.index}] {citation.document_title}"
            if citation.page_number:
                line += f" (Page {citation.page_number})"
            lines.append(line)

        return "\n".join(lines)
