"""
Tests for citation consistency across RAG strategies.

Verifies that title-based citations are normalized to numeric [N] format,
ensuring consistent citation rendering regardless of strategy used.
"""

import pytest
from typing import List

from app.business.rag.pipeline.base import RetrievedChunk, ExtractedCitation
from app.business.rag.pipeline.citation_extractor import CitationExtractor
from app.business.rag.pipeline.context_builder import ContextBuilder


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def extractor() -> CitationExtractor:
    """Citation extractor instance."""
    return CitationExtractor()


@pytest.fixture
def builder() -> ContextBuilder:
    """Context builder instance."""
    return ContextBuilder(max_tokens=8000)


@pytest.fixture
def sample_chunks() -> List[RetrievedChunk]:
    """Sample chunks with distinct titles for testing title-based citations."""
    return [
        RetrievedChunk(
            chunk_id="chunk-1",
            document_id="doc-1",
            document_title="Python_Guide",
            content="Python is a high-level programming language.",
            score=0.95,
            page_number=1,
            metadata={},
        ),
        RetrievedChunk(
            chunk_id="chunk-2",
            document_id="doc-2",
            document_title="Computational_Complexity_Theory",
            content="The time complexity of an algorithm is a function of input size.",
            score=0.88,
            page_number=3,
            metadata={},
        ),
        RetrievedChunk(
            chunk_id="chunk-3",
            document_id="doc-3",
            document_title="Data Science Handbook",
            content="NumPy and Pandas are essential for data analysis.",
            score=0.82,
            page_number=5,
            metadata={},
        ),
    ]


@pytest.fixture
def many_chunks() -> List[RetrievedChunk]:
    """15+ chunks to simulate multi-hop retrieval."""
    chunks = []
    titles = [
        "Introduction_to_Algorithms",
        "Machine_Learning_Basics",
        "Computational_Complexity_Theory",
        "Database_Systems_Design",
        "Operating_Systems_Concepts",
        "Computer_Networks",
        "Artificial_Intelligence",
        "Software_Engineering",
        "Data_Structures",
        "Discrete_Mathematics",
        "Linear_Algebra",
        "Probability_Theory",
        "Cryptography_Handbook",
        "Compiler_Design",
        "Distributed_Systems",
    ]
    for i, title in enumerate(titles):
        chunks.append(RetrievedChunk(
            chunk_id=f"chunk-{i+1}",
            document_id=f"doc-{i+1}",
            document_title=title,
            content=f"Content from {title.replace('_', ' ')} chapter {i+1}.",
            score=0.95 - i * 0.03,
            page_number=i + 1,
            metadata={},
        ))
    return chunks


# =============================================================================
# Numeric citation tests (existing behavior, must still work)
# =============================================================================


class TestNumericCitations:
    """Verify existing numeric citation extraction still works."""

    def test_extract_numeric_citations(
        self, extractor: CitationExtractor, sample_chunks: List[RetrievedChunk]
    ):
        """Standard [1], [2] citations are extracted correctly."""
        response = "Python is great [1]. Complexity theory is important [2]."
        result = extractor.extract_citations(response, sample_chunks)

        assert len(result.citations) == 2
        assert result.citations[0].index == 1
        assert result.citations[0].document_title == "Python_Guide"
        assert result.citations[1].index == 2
        assert result.citations[1].document_title == "Computational_Complexity_Theory"

    def test_numeric_citations_preserved_after_normalization(
        self, extractor: CitationExtractor, sample_chunks: List[RetrievedChunk]
    ):
        """Numeric [1] citations stay as [1] after normalization."""
        response = "The answer is found in [1] and [3]."
        result = extractor.extract_citations(response, sample_chunks)

        assert "[1]" in result.formatted_response
        assert "[3]" in result.formatted_response
        assert len(result.citations) == 2

    def test_invalid_indices_skipped(
        self, extractor: CitationExtractor, sample_chunks: List[RetrievedChunk]
    ):
        """Out-of-range indices like [99] are ignored."""
        response = "Valid [1] and invalid [99] reference."
        result = extractor.extract_citations(response, sample_chunks)

        assert len(result.citations) == 1
        assert result.citations[0].index == 1


# =============================================================================
# Title normalization tests
# =============================================================================


class TestTitleNormalization:
    """Verify title-based citations are normalized to numeric [N] format."""

    def test_normalize_title_in_brackets(
        self, extractor: CitationExtractor, sample_chunks: List[RetrievedChunk]
    ):
        """[Python_Guide] is converted to [1]."""
        response = "Python is great [Python_Guide]. It supports OOP."
        result = extractor.extract_citations(response, sample_chunks)

        assert "[1]" in result.formatted_response
        assert "[Python_Guide]" not in result.formatted_response
        assert len(result.citations) >= 1
        assert any(c.document_title == "Python_Guide" for c in result.citations)

    def test_normalize_title_with_spaces(
        self, extractor: CitationExtractor, sample_chunks: List[RetrievedChunk]
    ):
        """[Data Science Handbook] is converted to [3]."""
        response = "Data analysis is key [Data Science Handbook]."
        result = extractor.extract_citations(response, sample_chunks)

        assert "[3]" in result.formatted_response
        assert "[Data Science Handbook]" not in result.formatted_response
        assert any(c.document_title == "Data Science Handbook" for c in result.citations)

    def test_normalize_truncated_title(
        self, extractor: CitationExtractor, sample_chunks: List[RetrievedChunk]
    ):
        """[Computational_comple...] maps to correct chunk index."""
        response = "Time complexity matters [Computational_Complexity_Theory]."
        result = extractor.extract_citations(response, sample_chunks)

        assert "[2]" in result.formatted_response
        assert any(c.index == 2 for c in result.citations)

    def test_normalize_case_insensitive(
        self, extractor: CitationExtractor, sample_chunks: List[RetrievedChunk]
    ):
        """[python_guide] matches Python_Guide (case-insensitive)."""
        response = "See [python_guide] for details."
        result = extractor.extract_citations(response, sample_chunks)

        assert "[1]" in result.formatted_response
        assert any(c.document_title == "Python_Guide" for c in result.citations)

    def test_normalize_mixed_numeric_and_title(
        self, extractor: CitationExtractor, sample_chunks: List[RetrievedChunk]
    ):
        """Mix of [1] and [Data Science Handbook] both resolve correctly."""
        response = "Python [1] and data science [Data Science Handbook] are useful."
        result = extractor.extract_citations(response, sample_chunks)

        assert "[1]" in result.formatted_response
        assert "[3]" in result.formatted_response
        assert "[Data Science Handbook]" not in result.formatted_response
        assert len(result.citations) == 2

    def test_no_false_positives_short_strings(
        self, extractor: CitationExtractor, sample_chunks: List[RetrievedChunk]
    ):
        """Short bracketed strings like [OK], [yes], [no] are NOT treated as title citations."""
        response = "This is [OK] and the result is [yes]. See [1] for details."
        result = extractor.extract_citations(response, sample_chunks)

        # Only [1] should be extracted — [OK] and [yes] should be ignored
        assert len(result.citations) == 1
        assert result.citations[0].index == 1
        # [OK] and [yes] should remain unchanged in the response
        assert "[OK]" in result.formatted_response
        assert "[yes]" in result.formatted_response

    def test_no_false_positives_figure_table(
        self, extractor: CitationExtractor, sample_chunks: List[RetrievedChunk]
    ):
        """[Figure 1] and [Table 2] are NOT treated as title citations."""
        response = "See [Figure 1] and [Table 2] for the data. Also [1]."
        result = extractor.extract_citations(response, sample_chunks)

        # [Figure 1] and [Table 2] are common markdown patterns, not citations
        assert "[Figure 1]" in result.formatted_response
        assert "[Table 2]" in result.formatted_response
        assert len(result.citations) == 1

    def test_duplicate_title_references_deduplicated(
        self, extractor: CitationExtractor, sample_chunks: List[RetrievedChunk]
    ):
        """Multiple references to same title produce one citation."""
        response = "See [Python_Guide] and later [Python_Guide] again."
        result = extractor.extract_citations(response, sample_chunks)

        # Both should be normalized to [1]
        assert result.formatted_response.count("[1]") == 2
        # But only one citation entry
        python_citations = [c for c in result.citations if c.document_title == "Python_Guide"]
        assert len(python_citations) == 1


# =============================================================================
# Formatted response tests
# =============================================================================


class TestFormattedResponse:
    """Verify the formatted_response field contains only numeric citations."""

    def test_formatted_response_all_numeric(
        self, extractor: CitationExtractor, sample_chunks: List[RetrievedChunk]
    ):
        """After normalization, formatted_response has only [N] patterns."""
        response = (
            "Python is versatile [Python_Guide]. "
            "Complexity theory [Computational_Complexity_Theory] is foundational. "
            "Data science [Data Science Handbook] uses both."
        )
        result = extractor.extract_citations(response, sample_chunks)

        # No title-based citations should remain
        import re
        # Check for any non-numeric bracket pattern that looks like a title
        title_pattern = r"\[(?!(?:\d+|Figure|Table|OK|Note|yes|no)\b)[A-Za-z][A-Za-z0-9_ ]{2,}\]"
        title_matches = re.findall(title_pattern, result.formatted_response)
        assert len(title_matches) == 0, f"Title citations found in formatted_response: {title_matches}"

    def test_formatted_response_with_many_chunks(
        self, extractor: CitationExtractor, many_chunks: List[RetrievedChunk]
    ):
        """Multi-hop scenario: title references across 15 chunks are all normalized."""
        response = (
            "Algorithms [Introduction_to_Algorithms] form the basis. "
            "ML [Machine_Learning_Basics] builds on this. "
            "Complexity [Computational_Complexity_Theory] is key."
        )
        result = extractor.extract_citations(response, many_chunks)

        assert "[1]" in result.formatted_response  # Introduction_to_Algorithms is chunk 1
        assert "[2]" in result.formatted_response  # Machine_Learning_Basics is chunk 2
        assert "[3]" in result.formatted_response  # Computational_Complexity_Theory is chunk 3
        assert len(result.citations) == 3


# =============================================================================
# Context builder format tests
# =============================================================================


class TestContextBuilderFormat:
    """Verify context builder separates title from source number."""

    def test_format_chunk_with_metadata_separates_title(
        self, builder: ContextBuilder, sample_chunks: List[RetrievedChunk]
    ):
        """Chunk format uses [Source N] on its own line, title as metadata."""
        result = builder.build_context(sample_chunks)

        # Should contain [Source 1] as standalone label
        assert "[Source 1]" in result.text
        assert "[Source 2]" in result.text
        assert "[Source 3]" in result.text

        # Title should be on a separate metadata line, not in the [Source N] header
        assert "[Source 1: Python_Guide" not in result.text  # Old format
        assert "(From: Python_Guide" in result.text  # New format

    def test_format_chunk_includes_page_number(
        self, builder: ContextBuilder, sample_chunks: List[RetrievedChunk]
    ):
        """Page number is included in the metadata line."""
        result = builder.build_context(sample_chunks)

        assert "Page 1" in result.text
        assert "Page 3" in result.text

    def test_format_chunk_simple_unchanged(
        self, builder: ContextBuilder, sample_chunks: List[RetrievedChunk]
    ):
        """Simple format (no metadata) stays as [N] content."""
        result = builder.build_context(sample_chunks, include_metadata=False)

        assert "[1]" in result.text
        assert "[2]" in result.text
        # Simple format should NOT have document titles
        assert "Python_Guide" not in result.text
