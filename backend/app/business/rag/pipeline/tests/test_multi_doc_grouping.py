"""
Tests for multi-document context grouping.

Verifies that when chunks span 2+ documents, the context builder
groups them by document with clear headers, fair token budgets,
and correct sequential [Source N] numbering for citation mapping.
"""

import pytest
from typing import List
from unittest.mock import patch

from app.business.rag.pipeline.base import RetrievedChunk, BuiltContext
from app.business.rag.pipeline.context_builder import (
    ContextBuilder,
    AdaptiveContextBuilder,
)
from app.business.rag.pipeline.citation_extractor import CitationExtractor


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def builder() -> ContextBuilder:
    """Context builder with generous token limit."""
    return ContextBuilder(max_tokens=8000)


@pytest.fixture
def adaptive_builder() -> AdaptiveContextBuilder:
    """Adaptive context builder with grouping enabled."""
    return AdaptiveContextBuilder(
        max_tokens=8000,
        enable_multi_doc_grouping=True,
        max_token_share=0.7,
    )


@pytest.fixture
def adaptive_builder_disabled() -> AdaptiveContextBuilder:
    """Adaptive context builder with grouping disabled."""
    return AdaptiveContextBuilder(
        max_tokens=8000,
        enable_multi_doc_grouping=False,
    )


@pytest.fixture
def extractor() -> CitationExtractor:
    """Citation extractor instance."""
    return CitationExtractor()


@pytest.fixture
def single_doc_chunks() -> List[RetrievedChunk]:
    """Chunks from a single document."""
    return [
        RetrievedChunk(
            chunk_id="chunk-1",
            document_id="doc-1",
            document_title="Tax Return 2023",
            content="Q1 revenue was $150,000.",
            score=0.95,
            page_number=3,
            chunk_index=0,
            metadata={},
        ),
        RetrievedChunk(
            chunk_id="chunk-2",
            document_id="doc-1",
            document_title="Tax Return 2023",
            content="Q1 expenses totaled $80,000.",
            score=0.88,
            page_number=5,
            chunk_index=1,
            metadata={},
        ),
    ]


@pytest.fixture
def two_doc_chunks() -> List[RetrievedChunk]:
    """Chunks from two documents, interleaved by relevance score."""
    return [
        RetrievedChunk(
            chunk_id="chunk-1",
            document_id="doc-1",
            document_title="Tax Return 2023",
            content="Q1 revenue was $150,000.",
            score=0.95,
            page_number=3,
            chunk_index=0,
            metadata={},
        ),
        RetrievedChunk(
            chunk_id="chunk-2",
            document_id="doc-2",
            document_title="Tax Return 2024",
            content="Q1 revenue was $180,000.",
            score=0.92,
            page_number=3,
            chunk_index=0,
            metadata={},
        ),
        RetrievedChunk(
            chunk_id="chunk-3",
            document_id="doc-1",
            document_title="Tax Return 2023",
            content="Q1 expenses totaled $80,000.",
            score=0.88,
            page_number=5,
            chunk_index=1,
            metadata={},
        ),
        RetrievedChunk(
            chunk_id="chunk-4",
            document_id="doc-2",
            document_title="Tax Return 2024",
            content="Q1 expenses totaled $95,000.",
            score=0.85,
            page_number=5,
            chunk_index=1,
            metadata={},
        ),
    ]


@pytest.fixture
def three_doc_chunks() -> List[RetrievedChunk]:
    """Chunks from three documents — matches user's 3 tax returns scenario."""
    return [
        RetrievedChunk(
            chunk_id="chunk-1",
            document_id="doc-1",
            document_title="Tax Return 2022",
            content="Q1 revenue was $120,000.",
            score=0.95,
            page_number=3,
            chunk_index=0,
            metadata={},
        ),
        RetrievedChunk(
            chunk_id="chunk-2",
            document_id="doc-2",
            document_title="Tax Return 2023",
            content="Q1 revenue was $150,000.",
            score=0.93,
            page_number=3,
            chunk_index=0,
            metadata={},
        ),
        RetrievedChunk(
            chunk_id="chunk-3",
            document_id="doc-3",
            document_title="Tax Return 2024",
            content="Q1 revenue was $180,000.",
            score=0.90,
            page_number=3,
            chunk_index=0,
            metadata={},
        ),
        RetrievedChunk(
            chunk_id="chunk-4",
            document_id="doc-1",
            document_title="Tax Return 2022",
            content="Q1 expenses totaled $70,000.",
            score=0.87,
            page_number=5,
            chunk_index=1,
            metadata={},
        ),
        RetrievedChunk(
            chunk_id="chunk-5",
            document_id="doc-2",
            document_title="Tax Return 2023",
            content="Q1 expenses totaled $80,000.",
            score=0.84,
            page_number=5,
            chunk_index=1,
            metadata={},
        ),
        RetrievedChunk(
            chunk_id="chunk-6",
            document_id="doc-3",
            document_title="Tax Return 2024",
            content="Q1 expenses totaled $95,000.",
            score=0.80,
            page_number=5,
            chunk_index=1,
            metadata={},
        ),
    ]


# =============================================================================
# Test: _group_chunks_by_document
# =============================================================================


class TestGroupChunksByDocument:
    """Tests for the chunk grouping helper."""

    def test_group_chunks_single_document(
        self, builder: ContextBuilder, single_doc_chunks: List[RetrievedChunk]
    ):
        """Single document produces one group with no reordering."""
        groups = builder._group_chunks_by_document(single_doc_chunks)
        assert len(groups) == 1
        doc_id, doc_title, chunks = groups[0]
        assert doc_id == "doc-1"
        assert doc_title == "Tax Return 2023"
        assert len(chunks) == 2

    def test_group_chunks_two_documents(
        self, builder: ContextBuilder, two_doc_chunks: List[RetrievedChunk]
    ):
        """Two documents produce two groups."""
        groups = builder._group_chunks_by_document(two_doc_chunks)
        assert len(groups) == 2
        doc_ids = [g[0] for g in groups]
        assert "doc-1" in doc_ids
        assert "doc-2" in doc_ids

    def test_group_chunks_three_documents(
        self, builder: ContextBuilder, three_doc_chunks: List[RetrievedChunk]
    ):
        """Three documents produce three groups."""
        groups = builder._group_chunks_by_document(three_doc_chunks)
        assert len(groups) == 3
        doc_ids = [g[0] for g in groups]
        assert set(doc_ids) == {"doc-1", "doc-2", "doc-3"}

    def test_group_ordering_by_best_score(
        self, builder: ContextBuilder, two_doc_chunks: List[RetrievedChunk]
    ):
        """Groups are sorted by best chunk score — highest-scoring doc first."""
        groups = builder._group_chunks_by_document(two_doc_chunks)
        # doc-1 has best score 0.95, doc-2 has 0.92
        assert groups[0][0] == "doc-1"
        assert groups[1][0] == "doc-2"

    def test_group_preserves_within_group_order(
        self, builder: ContextBuilder, two_doc_chunks: List[RetrievedChunk]
    ):
        """Chunks within each group keep their original score order."""
        groups = builder._group_chunks_by_document(two_doc_chunks)
        # doc-1 chunks: 0.95, 0.88
        doc1_chunks = groups[0][2]
        assert doc1_chunks[0].score >= doc1_chunks[1].score
        # doc-2 chunks: 0.92, 0.85
        doc2_chunks = groups[1][2]
        assert doc2_chunks[0].score >= doc2_chunks[1].score

    def test_group_handles_empty_chunks(self, builder: ContextBuilder):
        """Empty chunk list returns empty groups."""
        groups = builder._group_chunks_by_document([])
        assert groups == []


# =============================================================================
# Test: build_context_grouped
# =============================================================================


class TestBuildContextGrouped:
    """Tests for the grouped context building method."""

    def test_grouped_context_has_document_headers(
        self, builder: ContextBuilder, two_doc_chunks: List[RetrievedChunk]
    ):
        """Output contains document header markers between groups."""
        result = builder.build_context_grouped(two_doc_chunks)
        assert "═══ Document: Tax Return 2023 ═══" in result.text
        assert "═══ Document: Tax Return 2024 ═══" in result.text

    def test_grouped_context_sequential_numbering(
        self, builder: ContextBuilder, two_doc_chunks: List[RetrievedChunk]
    ):
        """[Source N] numbering is sequential across groups."""
        result = builder.build_context_grouped(two_doc_chunks)
        assert "[Source 1]" in result.text
        assert "[Source 2]" in result.text
        assert "[Source 3]" in result.text
        assert "[Source 4]" in result.text

    def test_grouped_context_chunks_match_numbering(
        self, builder: ContextBuilder, two_doc_chunks: List[RetrievedChunk]
    ):
        """BuiltContext.chunks list matches [Source N] order exactly.

        This is the critical invariant for citation extraction.
        """
        result = builder.build_context_grouped(two_doc_chunks)

        # Doc-1 (best score 0.95) comes first → chunks[0] and chunks[1]
        assert result.chunks[0].document_id == "doc-1"
        assert result.chunks[1].document_id == "doc-1"
        # Doc-2 comes second → chunks[2] and chunks[3]
        assert result.chunks[2].document_id == "doc-2"
        assert result.chunks[3].document_id == "doc-2"

    def test_grouped_context_respects_max_tokens(
        self, two_doc_chunks: List[RetrievedChunk]
    ):
        """Stops adding chunks when token limit is hit."""
        # Very small token limit — should truncate
        small_builder = ContextBuilder(max_tokens=50)
        result = small_builder.build_context_grouped(two_doc_chunks)

        # Should have fewer chunks than input
        assert len(result.chunks) < len(two_doc_chunks)
        assert result.truncated is True

    def test_per_doc_token_cap(self, builder: ContextBuilder):
        """Single doc capped at max_token_share of total budget."""
        # Create chunks where each doc has enough content to exceed a tight cap
        chunks = [
            RetrievedChunk(
                chunk_id=f"chunk-{i}",
                document_id="doc-1",
                document_title="Big Doc",
                content=f"Section {i}: " + "word " * 50,
                score=0.95 - i * 0.01,
                page_number=i,
                chunk_index=i,
                metadata={},
            )
            for i in range(5)
        ] + [
            RetrievedChunk(
                chunk_id="chunk-other",
                document_id="doc-2",
                document_title="Small Doc",
                content="Brief content.",
                score=0.80,
                page_number=1,
                chunk_index=0,
                metadata={},
            ),
        ]
        # max_tokens=500, max_token_share=0.4 → each doc gets max 200 tokens
        # 5 chunks × ~60 tokens each = ~300 tokens for doc-1, so cap should trigger
        result = builder.build_context_grouped(
            chunks, max_tokens=500, max_token_share=0.4
        )
        doc1_chunks = [c for c in result.chunks if c.document_id == "doc-1"]
        # doc-1 should have fewer than all 5 chunks due to the 200-token cap
        assert len(doc1_chunks) < 5

    def test_per_doc_cap_spills_to_next_doc(
        self, builder: ContextBuilder
    ):
        """When one doc hits its cap, remaining budget is available to other docs."""
        # Create chunks where doc-1 has a huge chunk and doc-2 has small chunks
        chunks = [
            RetrievedChunk(
                chunk_id="big-1",
                document_id="doc-1",
                document_title="Big Doc",
                content="x " * 2000,  # Large chunk
                score=0.95,
                page_number=1,
                chunk_index=0,
                metadata={},
            ),
            RetrievedChunk(
                chunk_id="small-1",
                document_id="doc-2",
                document_title="Small Doc",
                content="Small content.",
                score=0.80,
                page_number=1,
                chunk_index=0,
                metadata={},
            ),
        ]
        result = builder.build_context_grouped(chunks, max_token_share=0.5)
        # Both docs should be represented even with the cap
        doc_ids = {c.document_id for c in result.chunks}
        assert "doc-2" in doc_ids

    def test_never_truncates_mid_chunk(
        self, two_doc_chunks: List[RetrievedChunk]
    ):
        """Chunks are included whole or skipped entirely — never truncated mid-content."""
        small_builder = ContextBuilder(max_tokens=100)
        result = small_builder.build_context_grouped(two_doc_chunks)

        # Every chunk that's in the result should have its full content
        for chunk in result.chunks:
            assert chunk.content in result.text

    def test_three_doc_grouping(
        self, builder: ContextBuilder, three_doc_chunks: List[RetrievedChunk]
    ):
        """Three documents produce three groups with all six chunks numbered 1-6."""
        result = builder.build_context_grouped(three_doc_chunks)

        # All three document headers present
        assert "═══ Document: Tax Return 2022 ═══" in result.text
        assert "═══ Document: Tax Return 2023 ═══" in result.text
        assert "═══ Document: Tax Return 2024 ═══" in result.text

        # All 6 source numbers present
        for i in range(1, 7):
            assert f"[Source {i}]" in result.text

        # Chunks list has all 6
        assert len(result.chunks) == 6


# =============================================================================
# Test: AdaptiveContextBuilder multi-doc delegation
# =============================================================================


class TestAdaptiveContextBuilderGrouping:
    """Tests for the adaptive builder's grouping delegation."""

    def test_single_doc_skips_grouping(
        self,
        adaptive_builder: AdaptiveContextBuilder,
        single_doc_chunks: List[RetrievedChunk],
    ):
        """Single document uses original build_context path — no headers."""
        result = adaptive_builder.build_context(single_doc_chunks)
        assert "═══ Document:" not in result.text
        assert "[Source 1]" in result.text

    def test_multi_doc_activates_grouping(
        self,
        adaptive_builder: AdaptiveContextBuilder,
        two_doc_chunks: List[RetrievedChunk],
    ):
        """Two+ documents activates grouped context path with headers."""
        result = adaptive_builder.build_context(two_doc_chunks)
        assert "═══ Document:" in result.text

    def test_grouping_disabled_via_flag(
        self,
        adaptive_builder_disabled: AdaptiveContextBuilder,
        two_doc_chunks: List[RetrievedChunk],
    ):
        """When enable_multi_doc_grouping=False, no grouping even with 2+ docs."""
        result = adaptive_builder_disabled.build_context(two_doc_chunks)
        assert "═══ Document:" not in result.text


# =============================================================================
# Test: Citation extraction with grouped context
# =============================================================================


class TestCitationExtractionWithGroupedContext:
    """Verify citation extractor works correctly with grouped context."""

    def test_citation_extraction_with_grouped_context(
        self,
        builder: ContextBuilder,
        extractor: CitationExtractor,
        two_doc_chunks: List[RetrievedChunk],
    ):
        """Citations map correctly when context is grouped by document."""
        result = builder.build_context_grouped(two_doc_chunks)

        # Simulate LLM response citing sources from both docs
        response = (
            "In 2023, Q1 revenue was $150,000 [1] with expenses of $80,000 [2]. "
            "In 2024, Q1 revenue increased to $180,000 [3] and expenses were $95,000 [4]."
        )

        citation_result = extractor.extract_citations(response, result.chunks)

        # Citation [1] should map to doc-1 chunk (Tax Return 2023)
        assert citation_result.citations[0].document_title == "Tax Return 2023"
        # Citation [3] should map to doc-2 chunk (Tax Return 2024)
        citation_3 = next(c for c in citation_result.citations if c.index == 3)
        assert citation_3.document_title == "Tax Return 2024"


# =============================================================================
# Test: Settings
# =============================================================================


class TestSettings:
    """Test that the new settings have correct defaults and validation."""

    def test_setting_defaults(self):
        """Both new settings default correctly."""
        from app.platform.config.settings import Settings

        settings = Settings(
            SECRET_KEY="test-secret-key-not-default-12345",
            DATABASE_URL="postgresql://test:test@localhost/test",
        )
        assert settings.rag_multi_document_grouping is True
        assert settings.rag_multi_doc_max_token_share == 0.7

    def test_max_token_share_validation_too_low(self):
        """Rejects max_token_share below 0.1."""
        from app.platform.config.settings import Settings
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            Settings(
                SECRET_KEY="test-secret-key-not-default-12345",
                DATABASE_URL="postgresql://test:test@localhost/test",
                rag_multi_doc_max_token_share=0.05,
            )

    def test_max_token_share_validation_too_high(self):
        """Rejects max_token_share above 1.0."""
        from app.platform.config.settings import Settings
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            Settings(
                SECRET_KEY="test-secret-key-not-default-12345",
                DATABASE_URL="postgresql://test:test@localhost/test",
                rag_multi_doc_max_token_share=1.5,
            )


# =============================================================================
# Test: Summary in context headers (Part 1)
# =============================================================================


class TestSummaryInContextHeaders:
    """Tests for including document auto_summary in grouped context."""

    def test_summary_appears_below_header(self, builder: ContextBuilder):
        """Summary line should appear below document header when present."""
        chunks = [
            RetrievedChunk(
                chunk_id="chunk-1",
                document_id="doc-1",
                document_title="Tax Return 2023",
                content="Q1 revenue was $150,000.",
                score=0.95,
                page_number=3,
                chunk_index=0,
                metadata={"doc_auto_summary": "Tax return for FY2023 covering income and deductions."},
            ),
        ]
        result = builder.build_context_grouped(chunks)
        assert "═══ Document: Tax Return 2023 ═══" in result.text
        assert "Summary:" in result.text
        assert "Tax return for FY2023" in result.text

    def test_summary_truncated_to_200_chars(self, builder: ContextBuilder):
        """Long summary should be truncated to 200 chars with ellipsis."""
        long_summary = "x" * 300
        chunks = [
            RetrievedChunk(
                chunk_id="chunk-1",
                document_id="doc-1",
                document_title="Big Doc",
                content="Some content.",
                score=0.95,
                page_number=1,
                chunk_index=0,
                metadata={"doc_auto_summary": long_summary},
            ),
        ]
        result = builder.build_context_grouped(chunks)
        # Summary should be truncated — full 300 chars should NOT appear
        assert long_summary not in result.text
        assert "..." in result.text

    def test_no_summary_when_absent(self, builder: ContextBuilder):
        """No Summary line should appear when metadata lacks doc_auto_summary."""
        chunks = [
            RetrievedChunk(
                chunk_id="chunk-1",
                document_id="doc-1",
                document_title="Tax Return 2023",
                content="Q1 revenue was $150,000.",
                score=0.95,
                page_number=3,
                chunk_index=0,
                metadata={},
            ),
        ]
        result = builder.build_context_grouped(chunks)
        assert "Summary:" not in result.text


# =============================================================================
# Test: Part 2 — Summary embedding + score discount
# =============================================================================


class TestSummaryEmbedding:
    """Tests for summary chunk embedding and score discount."""

    def test_chunk_type_summary_constant(self):
        """ChunkType.SUMMARY should equal 'summary'."""
        from app.business.documents.models import ChunkType

        assert ChunkType.SUMMARY == "summary"

    def test_summary_score_discount_applied(self):
        """Summary chunks should have their score multiplied by discount factor."""
        from app.business.rag.pipeline.retriever import Retriever
        from app.business.search.schemas import SearchResult

        results = [
            SearchResult(
                chunk_id="summary-1",
                document_id="doc-1",
                document_title="Tax Return 2023",
                document_type="pdf",
                content="Tax return for FY2023 covering income.",
                score=0.90,
                page_number=None,
                chunk_index=-1,
                metadata={"score_discount": 0.8, "chunk_type": "summary"},
            ),
            SearchResult(
                chunk_id="chunk-1",
                document_id="doc-1",
                document_title="Tax Return 2023",
                document_type="pdf",
                content="Q1 revenue was $150,000.",
                score=0.90,
                page_number=3,
                chunk_index=0,
                metadata={},
            ),
        ]

        retriever = Retriever.__new__(Retriever)
        chunks = retriever._convert_results(results)

        # Summary chunk should have discounted score
        summary_chunk = next(c for c in chunks if c.metadata.get("chunk_type") == "summary")
        content_chunk = next(c for c in chunks if c.metadata.get("chunk_type") != "summary")

        assert summary_chunk.score == pytest.approx(0.72, abs=0.01)  # 0.90 * 0.8
        assert content_chunk.score == pytest.approx(0.90, abs=0.01)  # no discount

    def test_summary_chunk_ranked_below_content(self):
        """At equal raw scores, content chunk should rank above summary chunk."""
        from app.business.rag.pipeline.retriever import Retriever
        from app.business.search.schemas import SearchResult

        results = [
            SearchResult(
                chunk_id="summary-1",
                document_id="doc-1",
                document_title="Tax Return 2023",
                document_type="pdf",
                content="Tax return summary.",
                score=0.90,
                page_number=None,
                chunk_index=-1,
                metadata={"score_discount": 0.8, "chunk_type": "summary"},
            ),
            SearchResult(
                chunk_id="chunk-1",
                document_id="doc-1",
                document_title="Tax Return 2023",
                document_type="pdf",
                content="Q1 revenue was $150,000.",
                score=0.90,
                page_number=3,
                chunk_index=0,
                metadata={},
            ),
        ]

        retriever = Retriever.__new__(Retriever)
        chunks = retriever._convert_results(results)
        # Sort by score descending (as retriever pipeline does)
        sorted_chunks = sorted(chunks, key=lambda c: c.score, reverse=True)

        # Content chunk (score 0.90) should be first, summary (0.72) second
        assert sorted_chunks[0].metadata.get("chunk_type") != "summary"
        assert sorted_chunks[1].metadata.get("chunk_type") == "summary"

    def test_summary_settings_defaults(self):
        """New summary settings should have correct defaults."""
        from app.platform.config.settings import Settings

        settings = Settings(
            SECRET_KEY="test-secret-key-not-default-12345",
            DATABASE_URL="postgresql://test:test@localhost/test",
        )
        assert settings.rag_embed_document_summaries is True
        assert settings.rag_summary_score_discount == 0.8
        assert settings.rag_multi_doc_include_summaries is True
        assert settings.enable_summary_grounding is True
        assert settings.rag_nli_grounding_enabled is False
        assert settings.rag_nli_grounding_threshold == 0.7
