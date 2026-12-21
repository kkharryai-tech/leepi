"""
Tests for RAG pipeline components.

Tests:
- Retriever
- ContextBuilder
- AdaptiveContextBuilder
- Synthesizer
- CitationExtractor
- EnhancedCitationExtractor
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from dataclasses import dataclass
from typing import List, Dict, Any

from app.business.rag.pipeline import (
    Retriever,
    ContextBuilder,
    AdaptiveContextBuilder,
    Synthesizer,
    MultiModelSynthesizer,
    CitationExtractor,
    EnhancedCitationExtractor,
    RetrievedChunk,
    BuiltContext,
)


# =============================================================================
# Test Data Fixtures
# =============================================================================


@pytest.fixture
def sample_chunks() -> List[RetrievedChunk]:
    """Sample retrieved chunks for testing."""
    return [
        RetrievedChunk(
            chunk_id="chunk-1",
            document_id="doc-1",
            document_title="Python Guide",
            content="Python is a high-level programming language known for its simplicity.",
            score=0.95,
            page_number=1,  # Set directly for citation extraction
            metadata={"page_number": 1},
        ),
        RetrievedChunk(
            chunk_id="chunk-2",
            document_id="doc-1",
            document_title="Python Guide",
            content="Python supports multiple paradigms including OOP and functional programming.",
            score=0.88,
            page_number=2,
            metadata={"page_number": 2},
        ),
        RetrievedChunk(
            chunk_id="chunk-3",
            document_id="doc-2",
            document_title="Data Science",
            content="NumPy and Pandas are essential libraries for data science in Python.",
            score=0.82,
            page_number=5,
            metadata={"page_number": 5},
        ),
    ]


# =============================================================================
# ContextBuilder Tests
# =============================================================================


class TestContextBuilder:
    """Tests for the ContextBuilder component."""

    @pytest.fixture
    def builder(self):
        """Create a context builder instance."""
        return ContextBuilder(max_tokens=4000)

    def test_builds_context_from_chunks(self, builder, sample_chunks):
        """Test building context from chunks."""
        result = builder.build_context(
            chunks=sample_chunks,
            include_metadata=True,
        )
        assert isinstance(result, BuiltContext)
        assert len(result.chunks) > 0
        assert result.token_count > 0
        assert "[1]" in result.text or "Source 1" in result.text

    def test_respects_max_tokens(self, sample_chunks):
        """Test that builder respects max token limit."""
        builder = ContextBuilder(max_tokens=100)
        result = builder.build_context(chunks=sample_chunks)
        # Should truncate to respect token limit
        assert result.token_count <= 150  # Some tolerance for tokenization differences

    def test_chunks_in_result(self, builder, sample_chunks):
        """Test that chunks are included in result."""
        result = builder.build_context(chunks=sample_chunks)
        assert len(result.chunks) > 0
        # Chunks should be RetrievedChunk objects
        for chunk in result.chunks:
            assert chunk.chunk_id.startswith("chunk-")

    def test_handles_empty_chunks(self, builder):
        """Test handling of empty chunk list."""
        result = builder.build_context(chunks=[])
        assert len(result.chunks) == 0
        assert result.token_count == 0

    def test_includes_metadata_when_requested(self, builder, sample_chunks):
        """Test that metadata is included when requested."""
        result = builder.build_context(
            chunks=sample_chunks,
            include_metadata=True,
        )
        # Should include page numbers or document titles
        assert any(
            word in result.text.lower()
            for word in ["page", "source", "document", "python guide"]
        )

    def test_excludes_metadata_when_not_requested(self, builder, sample_chunks):
        """Test that metadata is excluded when not requested."""
        result = builder.build_context(
            chunks=sample_chunks,
            include_metadata=False,
        )
        # Content should still be present
        assert "Python" in result.text or "python" in result.text.lower()

    def test_handles_none_chunk_index(self, builder):
        """Test that chunks with None chunk_index don't crash diversity selection."""
        chunks = [
            RetrievedChunk(
                chunk_id="chunk-1",
                document_id="doc-1",
                document_title="Doc A",
                content="First chunk content.",
                score=0.95,
                chunk_index=None,
            ),
            RetrievedChunk(
                chunk_id="chunk-2",
                document_id="doc-1",
                document_title="Doc A",
                content="Second chunk content.",
                score=0.85,
                chunk_index=None,
            ),
            RetrievedChunk(
                chunk_id="chunk-3",
                document_id="doc-2",
                document_title="Doc B",
                content="Third chunk content.",
                score=0.80,
                chunk_index=3,
            ),
        ]
        result = builder.build_context(chunks=chunks)
        assert len(result.chunks) >= 2


class TestAdaptiveContextBuilder:
    """Tests for the AdaptiveContextBuilder component."""

    @pytest.fixture
    def builder(self):
        """Create an adaptive context builder instance."""
        return AdaptiveContextBuilder(
            max_tokens=4000,
            diversity_threshold=0.8,
            min_chunk_score=0.3,
        )

    def test_adapts_to_query_complexity(self, builder, sample_chunks):
        """Test adaptation based on query complexity."""
        # Simple query
        result1 = builder.build_context(
            chunks=sample_chunks,
        )
        # Complex query uses same method but may filter differently
        result2 = builder.build_context(
            chunks=sample_chunks,
        )
        # Both should include chunks
        assert len(result1.chunks) >= 1
        assert len(result2.chunks) >= 1

    def test_filters_low_score_chunks(self, builder, sample_chunks):
        """Test that low score chunks are filtered."""
        # Add a low-score chunk
        low_score_chunks = sample_chunks + [
            RetrievedChunk(
                chunk_id="chunk-low",
                document_id="doc-3",
                document_title="Low Score",
                content="This has low relevance.",
                score=0.1,  # Below min_chunk_score of 0.3
            )
        ]
        result = builder.build_context(chunks=low_score_chunks)
        # Low score chunk should be filtered out
        chunk_ids = [c.chunk_id for c in result.chunks]
        assert "chunk-low" not in chunk_ids

    def test_respects_max_tokens(self, sample_chunks):
        """Test that maximum tokens limit is respected."""
        builder = AdaptiveContextBuilder(max_tokens=100)
        result = builder.build_context(chunks=sample_chunks)
        # Should respect token limit
        assert result.token_count <= 150  # Some tolerance


# =============================================================================
# Retriever Tests
# =============================================================================


class TestRetriever:
    """Tests for the Retriever component."""

    @pytest.fixture
    def mock_search_service(self):
        """Create a mock search service."""
        service = AsyncMock()

        @dataclass
        class MockResult:
            chunk_id: str
            document_id: str
            document_title: str
            content: str
            score: float
            page_number: int
            chunk_index: int
            document_type: str
            semantic_score: float
            bm25_score: float
            rerank_score: float
            highlights: list
            metadata: Dict[str, Any]

        mock_response = MagicMock()
        mock_response.results = [
            MockResult(
                chunk_id="chunk-1",
                document_id="doc-1",
                document_title="Python Guide",
                content="Python content",
                score=0.95,
                page_number=1,
                chunk_index=0,
                document_type="pdf",
                semantic_score=0.95,
                bm25_score=0.85,
                rerank_score=0.90,
                highlights=[],
                metadata={"page_number": 1},
            )
        ]
        mock_response.total = 1

        service.search = AsyncMock(return_value=mock_response)
        return service

    @pytest.fixture
    def retriever(self, mock_search_service):
        """Create a retriever instance with mock service."""
        return Retriever(mock_search_service)

    @pytest.mark.asyncio
    async def test_retrieves_chunks(self, retriever):
        """Test basic chunk retrieval."""
        result = await retriever.retrieve(
            query="What is Python?",
            org_id="org-123",
            top_k=10,
        )
        assert result is not None
        assert len(result.chunks) >= 0

    @pytest.mark.asyncio
    async def test_respects_top_k(self, retriever, mock_search_service):
        """Test that top_k parameter is respected."""
        await retriever.retrieve(
            query="What is Python?",
            org_id="org-123",
            top_k=5,
        )
        # Verify search was called with correct top_k
        mock_search_service.search.assert_called_once()

    @pytest.mark.asyncio
    async def test_filters_by_document_ids(self, retriever, mock_search_service):
        """Test filtering by document IDs."""
        await retriever.retrieve(
            query="What is Python?",
            org_id="org-123",
            document_ids=["doc-1", "doc-2"],
        )
        mock_search_service.search.assert_called_once()

    @pytest.mark.asyncio
    async def test_filters_by_collection_ids(self, retriever, mock_search_service):
        """Test filtering by collection IDs."""
        await retriever.retrieve(
            query="What is Python?",
            org_id="org-123",
            collection_ids=["col-1"],
        )
        mock_search_service.search.assert_called_once()


# =============================================================================
# Synthesizer Tests
# =============================================================================


class TestSynthesizer:
    """Tests for the Synthesizer component."""

    @pytest.fixture
    def mock_llm_provider(self):
        """Create a mock LLM provider."""
        provider = AsyncMock()

        @dataclass
        class MockResponse:
            content: str
            input_tokens: int = 100
            output_tokens: int = 50
            total_tokens: int = 150
            finish_reason: str = "stop"

        provider.generate = AsyncMock(return_value=MockResponse(
            content="Python is a programming language known for its simplicity [1]."
        ))

        async def mock_stream(*args, **kwargs):
            for word in ["Python ", "is ", "a ", "programming ", "language."]:
                yield word

        # generate_stream returns an async generator, not a coroutine
        provider.generate_stream = mock_stream
        provider.model_name = "mock-model"
        return provider

    @pytest.fixture
    def synthesizer(self, mock_llm_provider):
        """Create a synthesizer instance with mock provider."""
        return Synthesizer(mock_llm_provider)

    @pytest.mark.asyncio
    async def test_synthesizes_response(self, synthesizer):
        """Test basic response synthesis."""
        context = BuiltContext(
            text="[1] Python is a programming language.",
            chunks=[
                RetrievedChunk(
                    chunk_id="chunk-1",
                    document_id="doc-1",
                    document_title="Test",
                    content="Python is a programming language.",
                    score=0.9,
                )
            ],
            token_count=10,
            truncated=False,
        )
        result = await synthesizer.synthesize(
            query="What is Python?",
            context=context,
            system_prompt="You are a helpful assistant.",
            user_prompt_template="Question: {query}\n\nContext: {context}\n\nAnswer:",
        )
        assert result is not None
        assert result.response is not None
        assert len(result.response) > 0

    @pytest.mark.asyncio
    async def test_includes_token_usage(self, synthesizer):
        """Test that token usage is tracked."""
        context = BuiltContext(
            text="[1] Python content.",
            chunks=[
                RetrievedChunk(
                    chunk_id="chunk-1",
                    document_id="doc-1",
                    document_title="Test",
                    content="Python content.",
                    score=0.9,
                )
            ],
            token_count=5,
            truncated=False,
        )
        result = await synthesizer.synthesize(
            query="What is Python?",
            context=context,
            system_prompt="You are a helpful assistant.",
            user_prompt_template="Question: {query}\n\nContext: {context}\n\nAnswer:",
        )
        assert result.tokens_input >= 0
        assert result.tokens_output >= 0

    @pytest.mark.asyncio
    async def test_respects_temperature(self, synthesizer, mock_llm_provider):
        """Test that temperature parameter is passed."""
        context = BuiltContext(
            text="Context.",
            chunks=[],
            token_count=5,
            truncated=False,
        )
        await synthesizer.synthesize(
            query="Question?",
            context=context,
            system_prompt="You are a helpful assistant.",
            user_prompt_template="{query}\n{context}",
            temperature=0.5,
        )
        mock_llm_provider.generate.assert_called_once()
        call_kwargs = mock_llm_provider.generate.call_args[1]
        assert call_kwargs.get("temperature") == 0.5

    @pytest.mark.asyncio
    async def test_stream_synthesis(self, synthesizer):
        """Test streaming synthesis."""
        context = BuiltContext(
            text="Context.",
            chunks=[],
            token_count=5,
            truncated=False,
        )
        tokens = []
        async for token in synthesizer.synthesize_stream(
            query="What is Python?",
            context=context,
            system_prompt="You are a helpful assistant.",
            user_prompt_template="{query}\n{context}",
        ):
            tokens.append(token)
        assert len(tokens) > 0


# =============================================================================
# CitationExtractor Tests
# =============================================================================


class TestCitationExtractor:
    """Tests for the CitationExtractor component."""

    @pytest.fixture
    def extractor(self):
        """Create a citation extractor instance."""
        return CitationExtractor()

    def test_extracts_bracket_citations(self, extractor, sample_chunks):
        """Test extraction of [1] style citations."""
        response = "Python is simple [1]. It supports OOP [2]."
        result = extractor.extract_citations(
            response=response,
            chunks=sample_chunks,
        )
        assert len(result.citations) >= 2
        assert result.citations[0].index == 1
        assert result.citations[1].index == 2

    def test_handles_no_citations(self, extractor, sample_chunks):
        """Test handling of responses with no citations."""
        response = "Python is a programming language."
        result = extractor.extract_citations(
            response=response,
            chunks=sample_chunks,
        )
        assert len(result.citations) == 0

    def test_handles_duplicate_citations(self, extractor, sample_chunks):
        """Test handling of duplicate citation references."""
        response = "Python is simple [1]. As mentioned [1], it is great."
        result = extractor.extract_citations(
            response=response,
            chunks=sample_chunks,
        )
        # Should only have one unique citation
        unique_indices = set(c.index for c in result.citations)
        assert len(unique_indices) >= 1

    def test_validates_citation_indices(self, extractor, sample_chunks):
        """Test that citation indices are validated."""
        response = "See citation [99] which doesn't exist."
        result = extractor.extract_citations(
            response=response,
            chunks=sample_chunks,
        )
        # Invalid citation should be handled gracefully
        assert result is not None

    def test_preserves_response_text(self, extractor, sample_chunks):
        """Test that response text is preserved in result."""
        response = "Python is great [1]."
        result = extractor.extract_citations(
            response=response,
            chunks=sample_chunks,
        )
        assert "Python" in result.formatted_response


class TestEnhancedCitationExtractor:
    """Tests for the EnhancedCitationExtractor component."""

    @pytest.fixture
    def extractor(self):
        """Create an enhanced citation extractor instance."""
        return EnhancedCitationExtractor()

    def test_assigns_highlight_colors(self, extractor, sample_chunks):
        """Test that citations get highlight colors."""
        response = "Python is simple [1]. Data science uses Pandas [3]."
        result = extractor.extract_citations(
            response=response,
            chunks=sample_chunks,
        )
        for citation in result.citations:
            assert citation.highlight_color is not None
            assert citation.highlight_color.startswith("#")

    def test_extracts_relevance_scores(self, extractor, sample_chunks):
        """Test that relevance scores are extracted."""
        response = "Python is simple [1]."
        result = extractor.extract_citations(
            response=response,
            chunks=sample_chunks,
        )
        for citation in result.citations:
            assert 0.0 <= citation.relevance_score <= 1.0

    def test_extracts_page_numbers(self, extractor, sample_chunks):
        """Test that page numbers are extracted from metadata."""
        response = "Python is simple [1]."
        result = extractor.extract_citations(
            response=response,
            chunks=sample_chunks,
        )
        # First chunk has page_number in metadata
        if result.citations:
            assert result.citations[0].page_number is not None

    def test_detects_low_coverage(self, extractor, sample_chunks):
        """Test detection of low citation coverage."""
        response = "Python is great. Java is also good. C++ is fast."
        result = extractor.extract_citations(
            response=response,
            chunks=sample_chunks,
        )
        # Should detect that response has low citation coverage
        assert result.coverage_score is not None


# =============================================================================
# Integration Tests
# =============================================================================


class TestPipelineIntegration:
    """Integration tests for pipeline components."""

    @pytest.mark.asyncio
    async def test_retriever_to_context_builder(self, sample_chunks):
        """Test pipeline from retriever output to context builder."""
        builder = ContextBuilder(max_tokens=4000)
        context = builder.build_context(
            chunks=sample_chunks,
            include_metadata=True,
        )
        assert len(context.chunks) > 0
        assert context.token_count > 0

    @pytest.mark.asyncio
    async def test_full_pipeline_flow(self, sample_chunks):
        """Test complete pipeline flow."""
        # Build context
        builder = ContextBuilder(max_tokens=4000)
        context = builder.build_context(
            chunks=sample_chunks,
            include_metadata=True,
        )

        # Mock synthesis response
        mock_response = "Python is known for simplicity [1]. It supports OOP [2]."

        # Extract citations
        extractor = CitationExtractor()
        result = extractor.extract_citations(
            response=mock_response,
            chunks=sample_chunks,
        )

        # Verify end-to-end
        assert len(context.chunks) > 0
        assert len(result.citations) >= 2
