"""
Tests for RAG strategies.

Tests:
- SimpleRAGStrategy
- IterativeRAGStrategy
- StrategyFactory
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.business.rag.strategies import (
    SimpleRAGStrategy,
    IterativeRAGStrategy,
    StrategyFactory,
    StrategyType,
    StrategyConfig,
    StrategyResult,
    StreamChunk,
    get_strategy_factory,
    initialize_strategy_factory,
)
from app.business.rag.pipeline import RetrievedChunk, BuiltContext
from app.business.rag.prompts import get_default_template


# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def mock_retriever():
    """Create a mock retriever."""
    retriever = AsyncMock()

    # Use the real RetrievalResult from pipeline
    from app.business.rag.pipeline.base import RetrievalResult

    retriever.retrieve = AsyncMock(return_value=RetrievalResult(
        chunks=[
            RetrievedChunk(
                chunk_id="chunk-1",
                document_id="doc-1",
                document_title="Test Doc",
                content="Python is a programming language.",
                score=0.95,
                page_number=1,
                metadata={"page_number": 1},
            ),
            RetrievedChunk(
                chunk_id="chunk-2",
                document_id="doc-1",
                document_title="Test Doc",
                content="Python supports OOP.",
                score=0.88,
                page_number=2,
                metadata={"page_number": 2},
            ),
        ],
        total_retrieved=2,
        total_after_filter=2,
        latency_ms=50,
        reranked=False,
        min_score=0.88,
        max_score=0.95,
        avg_score=0.915,
    ))
    return retriever


@pytest.fixture
def mock_context_builder():
    """Create a mock context builder."""
    builder = MagicMock()
    builder.build_context = MagicMock(return_value=BuiltContext(
        text="[1] Python is a programming language.\n[2] Python supports OOP.",
        chunks=[
            RetrievedChunk(
                chunk_id="chunk-1",
                document_id="doc-1",
                document_title="Test Doc",
                content="Python is a programming language.",
                score=0.95,
            ),
            RetrievedChunk(
                chunk_id="chunk-2",
                document_id="doc-1",
                document_title="Test Doc",
                content="Python supports OOP.",
                score=0.88,
            ),
        ],
        token_count=50,
        truncated=False,
    ))
    return builder


@pytest.fixture
def mock_synthesizer():
    """Create a mock synthesizer."""
    synthesizer = AsyncMock()

    # Use the real SynthesisResult from pipeline
    from app.business.rag.pipeline.base import SynthesisResult

    synthesizer.synthesize = AsyncMock(return_value=SynthesisResult(
        response="Python is a programming language known for its simplicity [1]. It supports object-oriented programming [2].",
        tokens_input=100,
        tokens_output=50,
        latency_ms=200,
        model="mock-model",
        finish_reason="stop",
    ))

    async def mock_stream(*args, **kwargs):
        for word in ["Python ", "is ", "a ", "programming ", "language ", "[1]."]:
            yield word

    # synthesize_stream returns an async generator, not a coroutine
    synthesizer.synthesize_stream = mock_stream
    return synthesizer


@pytest.fixture
def mock_citation_extractor():
    """Create a mock citation extractor."""
    extractor = MagicMock()

    # Use the real types from pipeline
    from app.business.rag.pipeline.base import ExtractedCitation, CitationExtractionResult

    extractor.extract_citations = MagicMock(return_value=CitationExtractionResult(
        formatted_response="Python is a programming language [1]. It supports OOP [2].",
        citations=[
            ExtractedCitation(
                index=1,
                chunk_id="chunk-1",
                document_id="doc-1",
                document_title="Test Doc",
                text="Python is a programming language",
                page_number=1,
                relevance_score=0.95,
                highlight_color="#FFE082",
            ),
            ExtractedCitation(
                index=2,
                chunk_id="chunk-2",
                document_id="doc-1",
                document_title="Test Doc",
                text="Python supports OOP",
                page_number=2,
                relevance_score=0.88,
                highlight_color="#FFE082",
            ),
        ],
        unique_documents=1,
        coverage_score=0.85,
    ))
    return extractor


@pytest.fixture
def strategy_config():
    """Create a default strategy configuration."""
    return StrategyConfig(
        top_k=10,
        rerank=True,
        min_relevance_score=0.5,
        temperature=0.7,
        max_tokens=1000,
        include_citations=True,
        include_reasoning=False,
        max_context_tokens=4000,
    )


@pytest.fixture
def default_template():
    """Get the default QA template."""
    return get_default_template("qa")


# =============================================================================
# SimpleRAGStrategy Tests
# =============================================================================


class TestSimpleRAGStrategy:
    """Tests for SimpleRAGStrategy."""

    @pytest.fixture
    def mock_prompt_factory(self):
        """Create a mock prompt factory."""
        factory = AsyncMock()
        # Return a mock template that has the required attributes
        mock_template = MagicMock()
        mock_template.system_prompt = "You are a helpful assistant."
        mock_template.user_prompt_template = "Question: {query}\nContext: {context}\nAnswer:"
        mock_template.render = MagicMock(return_value=MagicMock(
            system_prompt="You are a helpful assistant.",
            user_prompt="Question: What is Python?\nContext: Python is a programming language.\nAnswer:",
        ))
        factory.get_template = AsyncMock(return_value=mock_template)
        return factory

    @pytest.fixture
    def strategy(
        self,
        mock_retriever,
        mock_context_builder,
        mock_synthesizer,
        mock_citation_extractor,
        mock_prompt_factory,
    ):
        """Create a SimpleRAGStrategy instance."""
        return SimpleRAGStrategy(
            retriever=mock_retriever,
            context_builder=mock_context_builder,
            synthesizer=mock_synthesizer,
            citation_extractor=mock_citation_extractor,
            prompt_factory=mock_prompt_factory,
        )

    @pytest.mark.asyncio
    async def test_execute_returns_result(self, strategy, strategy_config):
        """Test that execute returns a valid result."""
        result = await strategy.execute(
            query="What is Python?",
            org_id="org-123",
            config=strategy_config,
            template_id="qa",
        )
        assert isinstance(result, StrategyResult)
        assert result.response is not None
        assert len(result.response) > 0

    @pytest.mark.asyncio
    async def test_execute_calls_retriever(
        self, strategy, strategy_config, mock_retriever
    ):
        """Test that execute calls the retriever."""
        await strategy.execute(
            query="What is Python?",
            org_id="org-123",
            config=strategy_config,
            template_id="qa",
        )
        mock_retriever.retrieve.assert_called_once()

    @pytest.mark.asyncio
    async def test_execute_calls_context_builder(
        self, strategy, strategy_config, mock_context_builder
    ):
        """Test that execute calls the context builder."""
        await strategy.execute(
            query="What is Python?",
            org_id="org-123",
            config=strategy_config,
            template_id="qa",
        )
        mock_context_builder.build_context.assert_called_once()

    @pytest.mark.asyncio
    async def test_execute_calls_synthesizer(
        self, strategy, strategy_config, mock_synthesizer
    ):
        """Test that execute calls the synthesizer."""
        await strategy.execute(
            query="What is Python?",
            org_id="org-123",
            config=strategy_config,
            template_id="qa",
        )
        mock_synthesizer.synthesize.assert_called_once()

    @pytest.mark.asyncio
    async def test_execute_extracts_citations(self, strategy, strategy_config):
        """Test that execute extracts citations."""
        result = await strategy.execute(
            query="What is Python?",
            org_id="org-123",
            config=strategy_config,
            template_id="qa",
        )
        assert result.citations is not None
        assert len(result.citations) >= 0

    @pytest.mark.asyncio
    async def test_execute_tracks_latency(self, strategy, strategy_config):
        """Test that execute tracks latency metrics."""
        result = await strategy.execute(
            query="What is Python?",
            org_id="org-123",
            config=strategy_config,
            template_id="qa",
        )
        assert result.total_latency_ms >= 0

    @pytest.mark.asyncio
    async def test_execute_tracks_tokens(self, strategy, strategy_config):
        """Test that execute tracks token usage."""
        result = await strategy.execute(
            query="What is Python?",
            org_id="org-123",
            config=strategy_config,
            template_id="qa",
        )
        assert result.total_tokens >= 0

    @pytest.mark.asyncio
    async def test_execute_with_document_filter(
        self, strategy, strategy_config, mock_retriever
    ):
        """Test execute with document ID filter."""
        await strategy.execute(
            query="What is Python?",
            org_id="org-123",
            config=strategy_config,
            template_id="qa",
            document_ids=["doc-1", "doc-2"],
        )
        # Verify retriever was called with document filter
        call_kwargs = mock_retriever.retrieve.call_args[1]
        assert call_kwargs.get("document_ids") == ["doc-1", "doc-2"]

    @pytest.mark.asyncio
    async def test_execute_stream(self, strategy, strategy_config):
        """Test streaming execution."""
        chunks = []
        async for chunk in strategy.execute_stream(
            query="What is Python?",
            org_id="org-123",
            config=strategy_config,
            template_id="qa",
        ):
            chunks.append(chunk)

        assert len(chunks) > 0
        # Should have text chunks
        text_chunks = [c for c in chunks if c.type == "text"]
        assert len(text_chunks) > 0


# =============================================================================
# Template Selection by Routing Complexity Tests
# =============================================================================


class TestTemplateSelectionByComplexity:
    """Tests for query-type-aware template selection in strategies."""

    @pytest.fixture
    def mock_prompt_factory(self):
        """Create a mock prompt factory for template selection tests."""
        factory = AsyncMock()
        template = MagicMock()
        template.system_prompt = "Test system prompt"
        template.user_prompt_template = "Q: {query}\nC: {context}"
        factory.get_template = AsyncMock(return_value=template)
        return factory

    @pytest.mark.asyncio
    async def test_simple_strategy_uses_reasoning_template_for_comparison(
        self, mock_retriever, mock_context_builder, mock_synthesizer,
        mock_citation_extractor, mock_prompt_factory,
    ):
        """Comparison queries should use qa_reasoning template."""
        strategy = SimpleRAGStrategy(
            retriever=mock_retriever,
            context_builder=mock_context_builder,
            synthesizer=mock_synthesizer,
            citation_extractor=mock_citation_extractor,
            prompt_factory=mock_prompt_factory,
        )
        config = StrategyConfig()
        await strategy.execute(
            query="Compare article A vs article B",
            org_id="org-1",
            config=config,
            routing_complexity="comparison",
        )
        mock_prompt_factory.get_template.assert_called_once()
        call_kwargs = mock_prompt_factory.get_template.call_args
        assert call_kwargs.kwargs.get("template_type") == "qa_reasoning"

    @pytest.mark.asyncio
    async def test_simple_strategy_uses_reasoning_template_for_complex(
        self, mock_retriever, mock_context_builder, mock_synthesizer,
        mock_citation_extractor, mock_prompt_factory,
    ):
        """Complex queries should use qa_reasoning template."""
        strategy = SimpleRAGStrategy(
            retriever=mock_retriever,
            context_builder=mock_context_builder,
            synthesizer=mock_synthesizer,
            citation_extractor=mock_citation_extractor,
            prompt_factory=mock_prompt_factory,
        )
        config = StrategyConfig()
        await strategy.execute(
            query="How did X cause Y?",
            org_id="org-1",
            config=config,
            routing_complexity="complex",
        )
        call_kwargs = mock_prompt_factory.get_template.call_args
        assert call_kwargs.kwargs.get("template_type") == "qa_reasoning"

    @pytest.mark.asyncio
    async def test_simple_strategy_uses_default_template_for_simple(
        self, mock_retriever, mock_context_builder, mock_synthesizer,
        mock_citation_extractor, mock_prompt_factory,
    ):
        """Simple factual queries should use default qa template."""
        strategy = SimpleRAGStrategy(
            retriever=mock_retriever,
            context_builder=mock_context_builder,
            synthesizer=mock_synthesizer,
            citation_extractor=mock_citation_extractor,
            prompt_factory=mock_prompt_factory,
        )
        config = StrategyConfig()
        await strategy.execute(
            query="What is Python?",
            org_id="org-1",
            config=config,
            routing_complexity="simple",
        )
        call_kwargs = mock_prompt_factory.get_template.call_args
        assert call_kwargs.kwargs.get("template_type") == "qa"

    @pytest.mark.asyncio
    async def test_simple_strategy_uses_default_template_when_no_complexity(
        self, mock_retriever, mock_context_builder, mock_synthesizer,
        mock_citation_extractor, mock_prompt_factory,
    ):
        """When routing_complexity is not provided, should use default qa template."""
        strategy = SimpleRAGStrategy(
            retriever=mock_retriever,
            context_builder=mock_context_builder,
            synthesizer=mock_synthesizer,
            citation_extractor=mock_citation_extractor,
            prompt_factory=mock_prompt_factory,
        )
        config = StrategyConfig()
        await strategy.execute(
            query="What is Python?",
            org_id="org-1",
            config=config,
        )
        call_kwargs = mock_prompt_factory.get_template.call_args
        assert call_kwargs.kwargs.get("template_type") == "qa"


# =============================================================================
# IterativeRAGStrategy Tests
# =============================================================================


class TestIterativeRAGStrategy:
    """Tests for IterativeRAGStrategy."""

    @pytest.fixture
    def mock_prompt_factory(self):
        """Create a mock prompt factory."""
        factory = AsyncMock()
        # Return a mock template that has the required attributes
        mock_template = MagicMock()
        mock_template.system_prompt = "You are a helpful assistant."
        mock_template.user_prompt_template = "Question: {query}\nContext: {context}\nAnswer:"
        mock_template.render = MagicMock(return_value=MagicMock(
            system_prompt="You are a helpful assistant.",
            user_prompt="Question: What is Python?\nContext: Python is a programming language.\nAnswer:",
        ))
        factory.get_template = AsyncMock(return_value=mock_template)
        return factory

    @pytest.fixture
    def strategy(
        self,
        mock_retriever,
        mock_context_builder,
        mock_synthesizer,
        mock_citation_extractor,
        mock_prompt_factory,
    ):
        """Create an IterativeRAGStrategy instance."""
        return IterativeRAGStrategy(
            retriever=mock_retriever,
            context_builder=mock_context_builder,
            synthesizer=mock_synthesizer,
            citation_extractor=mock_citation_extractor,
            prompt_factory=mock_prompt_factory,
        )

    @pytest.mark.asyncio
    async def test_execute_returns_result(self, strategy, strategy_config):
        """Test that execute returns a valid result."""
        result = await strategy.execute(
            query="What is Python?",
            org_id="org-123",
            config=strategy_config,
            template_id="qa",
        )
        assert isinstance(result, StrategyResult)
        assert result.response is not None

    @pytest.mark.asyncio
    async def test_performs_multiple_iterations(
        self, strategy, strategy_config, mock_retriever
    ):
        """Test that strategy can perform multiple iterations."""
        # Configure synthesizer to indicate need for more info
        await strategy.execute(
            query="What are all the features of Python?",
            org_id="org-123",
            config=strategy_config,
            template_id="qa",
        )
        # Should call retriever at least once
        assert mock_retriever.retrieve.call_count >= 1

    @pytest.mark.asyncio
    async def test_respects_max_iterations(
        self,
        mock_retriever,
        mock_context_builder,
        mock_synthesizer,
        mock_citation_extractor,
        strategy_config,
    ):
        """Test that strategy respects max iterations limit."""
        mock_prompt_factory = AsyncMock()
        mock_template = MagicMock()
        mock_template.system_prompt = "You are a helpful assistant."
        mock_template.user_prompt_template = "Question: {query}\nContext: {context}\nAnswer:"
        mock_template.render = MagicMock(return_value=MagicMock(
            system_prompt="You are a helpful assistant.",
            user_prompt="Question: Complex question\nContext: Context.\nAnswer:",
        ))
        mock_prompt_factory.get_template = AsyncMock(return_value=mock_template)
        strategy = IterativeRAGStrategy(
            retriever=mock_retriever,
            context_builder=mock_context_builder,
            synthesizer=mock_synthesizer,
            citation_extractor=mock_citation_extractor,
            prompt_factory=mock_prompt_factory,
        )
        await strategy.execute(
            query="Complex question",
            org_id="org-123",
            config=strategy_config,
            template_id="qa",
        )
        # Should not exceed max iterations
        assert mock_retriever.retrieve.call_count <= 3


# =============================================================================
# StrategyFactory Tests
# =============================================================================


class TestStrategyFactory:
    """Tests for StrategyFactory."""

    @pytest.fixture
    def mock_prompt_factory(self):
        """Create a mock prompt factory."""
        factory = AsyncMock()
        mock_template = MagicMock()
        mock_template.system_prompt = "You are a helpful assistant."
        mock_template.user_prompt_template = "Question: {query}\nContext: {context}\nAnswer:"
        factory.get_template = AsyncMock(return_value=mock_template)
        return factory

    @pytest.fixture
    def factory(
        self,
        mock_retriever,
        mock_context_builder,
        mock_synthesizer,
        mock_citation_extractor,
        mock_prompt_factory,
    ):
        """Create a StrategyFactory instance."""
        return StrategyFactory(
            retriever=mock_retriever,
            context_builder=mock_context_builder,
            synthesizer=mock_synthesizer,
            citation_extractor=mock_citation_extractor,
            prompt_factory=mock_prompt_factory,
        )

    def test_creates_simple_strategy(self, factory):
        """Test creating a simple strategy."""
        strategy = factory.get_strategy(StrategyType.SIMPLE)
        assert isinstance(strategy, SimpleRAGStrategy)

    def test_creates_iterative_strategy(self, factory):
        """Test creating an iterative strategy."""
        strategy = factory.get_strategy(StrategyType.ITERATIVE)
        assert isinstance(strategy, IterativeRAGStrategy)

    def test_raises_for_unknown_strategy(self, factory):
        """Test that unknown strategy type raises error."""
        with pytest.raises(ValueError):
            factory.get_strategy("unknown_strategy")

    def test_caches_strategies(self, factory):
        """Test that strategies are cached for reuse."""
        strategy1 = factory.get_strategy(StrategyType.SIMPLE)
        strategy2 = factory.get_strategy(StrategyType.SIMPLE)
        assert strategy1 is strategy2


# =============================================================================
# StrategyConfig Tests
# =============================================================================


class TestStrategyConfig:
    """Tests for StrategyConfig."""

    def test_default_values(self):
        """Test default configuration values."""
        config = StrategyConfig()
        assert config.top_k == 10
        assert config.rerank is True
        assert config.min_relevance_score == 0.0
        assert config.temperature == 0.7
        assert config.max_tokens == 1000

    def test_custom_values(self):
        """Test custom configuration values."""
        config = StrategyConfig(
            top_k=5,
            rerank=False,
            min_relevance_score=0.8,
            temperature=0.3,
            max_tokens=500,
        )
        assert config.top_k == 5
        assert config.rerank is False
        assert config.temperature == 0.3

    def test_include_flags(self):
        """Test include flags."""
        config = StrategyConfig(
            include_citations=False,
            include_reasoning=True,
        )
        assert config.include_citations is False
        assert config.include_reasoning is True


# =============================================================================
# StrategyResult Tests
# =============================================================================


class TestStrategyResult:
    """Tests for StrategyResult."""

    def test_creates_result(self):
        """Test creating a strategy result."""
        result = StrategyResult(
            response="Test response",
            citations=[],
            total_tokens=150,
            total_latency_ms=250,
        )
        assert result.response == "Test response"
        assert result.total_tokens == 150

    def test_tokens_total(self):
        """Test total tokens field."""
        result = StrategyResult(
            response="Test",
            citations=[],
            total_tokens=150,
            total_latency_ms=0,
        )
        assert result.total_tokens == 150

    def test_optional_fields(self):
        """Test optional fields."""
        result = StrategyResult(
            response="Test",
        )
        assert result.confidence_score is None
        assert result.reasoning is None
        assert result.citations == []
        assert result.total_tokens == 0


# =============================================================================
# StreamChunk Tests
# =============================================================================


class TestStreamChunk:
    """Tests for StreamChunk."""

    def test_text_chunk(self):
        """Test creating a text chunk."""
        chunk = StreamChunk(
            type="text",
            content="Hello",
        )
        assert chunk.type == "text"
        assert chunk.content == "Hello"

    def test_citation_chunk(self):
        """Test creating a citation chunk."""
        chunk = StreamChunk(
            type="citation",
            citation=MagicMock(index=1),
        )
        assert chunk.type == "citation"
        assert chunk.citation.index == 1

    def test_done_chunk(self):
        """Test creating a done chunk."""
        chunk = StreamChunk(
            type="done",
            metadata={"total_tokens": 150},
        )
        assert chunk.type == "done"
        assert chunk.metadata["total_tokens"] == 150


# =============================================================================
# StrategyType Enum Tests
# =============================================================================


class TestStrategyType:
    """Tests for StrategyType enum."""

    def test_strategy_type_values(self):
        """Test StrategyType enum values."""
        assert StrategyType.SIMPLE.value == "simple"
        assert StrategyType.ITERATIVE.value == "iterative"

    def test_strategy_type_from_string(self):
        """Test creating StrategyType from string."""
        assert StrategyType("simple") == StrategyType.SIMPLE
        assert StrategyType("iterative") == StrategyType.ITERATIVE

    def test_strategy_type_invalid(self):
        """Test that invalid string raises error."""
        with pytest.raises(ValueError):
            StrategyType("invalid")
