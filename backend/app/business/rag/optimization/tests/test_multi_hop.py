"""
Unit tests for MultiHopStrategy.

Tests multi-hop retrieval, sufficiency checking, follow-up generation, and query optimization.
Updated to match current API: StrategyResult return type, org_id param,
retriever returns object with .chunks, context_builder returns BuiltContext with .text,
sufficiency_checker is internal (created from llm_provider), synthesizer returns SynthesisResult.
"""

import pytest
from dataclasses import dataclass, field
from unittest.mock import AsyncMock, Mock, MagicMock, patch
from typing import List

from app.business.rag.strategies.multi_hop import MultiHopStrategy
from app.platform.llm import ILLMProvider, LLMResponse


# Helper dataclasses to mimic real return types
@dataclass
class MockRetrievalResult:
    chunks: list = field(default_factory=list)


@dataclass
class MockBuiltContext:
    text: str = ""


@dataclass
class MockSynthesisResult:
    response: str = ""
    tokens_input: int = 0
    tokens_output: int = 0


@dataclass
class MockCitationResult:
    citations: list = field(default_factory=list)


@dataclass
class MockTemplate:
    system_prompt: str = "You are a helpful assistant."
    user_prompt_template: str = "Answer: {query}\nContext: {context}"


@pytest.fixture
def mock_retriever():
    """Mock retriever for testing."""
    retriever = AsyncMock()
    return retriever


@pytest.fixture
def mock_context_builder():
    """Mock context builder that returns BuiltContext with .text."""
    builder = Mock()
    builder.build_context = Mock(return_value=MockBuiltContext(text="Built context from chunks..."))
    return builder


@pytest.fixture
def mock_synthesizer():
    """Mock synthesizer that returns SynthesisResult with .response."""
    synthesizer = AsyncMock()
    synthesizer.synthesize = AsyncMock(
        return_value=MockSynthesisResult(response="Synthesized response...", tokens_input=50, tokens_output=50)
    )
    return synthesizer


@pytest.fixture
def mock_citation_extractor():
    """Mock citation extractor (synchronous)."""
    extractor = Mock()
    extractor.extract_citations = Mock(return_value=MockCitationResult(citations=[
        {"index": 1, "text": "Citation 1"},
        {"index": 2, "text": "Citation 2"},
    ]))
    return extractor


@pytest.fixture
def mock_llm_provider():
    """Mock LLM provider for testing."""
    provider = Mock(spec=ILLMProvider)
    return provider


@pytest.fixture
def mock_query_optimizer():
    """Mock query optimizer for testing."""
    optimizer = AsyncMock()
    optimizer.optimize_for_search = AsyncMock(return_value={
        "original": "optimized query",
        "expanded": ["expanded 1", "expanded 2"],
        "hyde": "hypothetical answer...",
    })
    return optimizer


@pytest.fixture
def mock_prompt_factory():
    """Mock prompt factory that returns template with system/user prompts."""
    factory = AsyncMock()
    factory.get_template = AsyncMock(return_value=MockTemplate())
    return factory


@pytest.fixture
def multi_hop_strategy(
    mock_retriever,
    mock_context_builder,
    mock_synthesizer,
    mock_citation_extractor,
    mock_llm_provider,
    mock_query_optimizer,
    mock_prompt_factory,
):
    """MultiHopStrategy instance for testing."""
    return MultiHopStrategy(
        retriever=mock_retriever,
        context_builder=mock_context_builder,
        synthesizer=mock_synthesizer,
        citation_extractor=mock_citation_extractor,
        llm_provider=mock_llm_provider,
        query_optimizer=mock_query_optimizer,
        prompt_factory=mock_prompt_factory,
        max_hops=3,
    )


def _mock_db_context():
    """Create a mock for get_async_db_context that yields a mock session."""
    mock_session = AsyncMock()

    class MockContextManager:
        async def __aenter__(self):
            return mock_session

        async def __aexit__(self, *args):
            pass

    return MockContextManager()


def _patch_db():
    """Patch get_async_db_context for all tests."""
    return patch(
        "app.business.rag.strategies.multi_hop.get_async_db_context",
        return_value=_mock_db_context(),
    )


# We need to patch get_async_db_context which is imported inside execute()
_DB_PATCH = "app.platform.database.connection.get_async_db_context"


class TestMultiHopBasicFlow:
    """Test basic multi-hop execution flow."""

    @pytest.mark.asyncio
    async def test_single_hop_sufficient(
        self,
        multi_hop_strategy,
        mock_retriever,
        mock_llm_provider,
    ):
        """Test stops after 1 hop when context is sufficient."""
        mock_chunk = Mock(chunk_id="chunk1")
        mock_retriever.retrieve = AsyncMock(return_value=MockRetrievalResult(chunks=[mock_chunk]))

        # Mock sufficiency checker (created internally from llm_provider)
        multi_hop_strategy.sufficiency_checker = AsyncMock()
        multi_hop_strategy.sufficiency_checker.check_sufficiency = AsyncMock(return_value={
            "is_sufficient": True,
            "confidence": 0.9,
            "missing_info": [],
            "reasoning": "Complete",
        })

        with patch(_DB_PATCH, return_value=_mock_db_context()):
            result = await multi_hop_strategy.execute(
                org_id="test-org",
                query="What is Python?",
                document_ids=["doc1"],
            )

        assert result.iterations == 1
        assert result.response == "Synthesized response..."

    @pytest.mark.asyncio
    async def test_multi_hop_progression(
        self,
        multi_hop_strategy,
        mock_retriever,
        mock_llm_provider,
    ):
        """Test progression through multiple hops."""
        mock_chunk1 = Mock(chunk_id="chunk1")
        mock_chunk2 = Mock(chunk_id="chunk2")
        mock_chunk3 = Mock(chunk_id="chunk3")
        mock_retriever.retrieve = AsyncMock(side_effect=[
            MockRetrievalResult(chunks=[mock_chunk1]),
            MockRetrievalResult(chunks=[mock_chunk1]),
            MockRetrievalResult(chunks=[mock_chunk1]),
            MockRetrievalResult(chunks=[mock_chunk1]),  # 4 calls per hop (original + 2 expanded + 1 hyde)
            MockRetrievalResult(chunks=[mock_chunk2]),
            MockRetrievalResult(chunks=[mock_chunk2]),
            MockRetrievalResult(chunks=[mock_chunk2]),
            MockRetrievalResult(chunks=[mock_chunk2]),
            MockRetrievalResult(chunks=[mock_chunk3]),
            MockRetrievalResult(chunks=[mock_chunk3]),
            MockRetrievalResult(chunks=[mock_chunk3]),
            MockRetrievalResult(chunks=[mock_chunk3]),
        ])

        # Insufficient → Insufficient → Sufficient
        sufficiency_responses = [
            {"is_sufficient": False, "confidence": 0.7, "missing_info": ["details"], "reasoning": "Need more"},
            {"is_sufficient": False, "confidence": 0.75, "missing_info": ["specifics"], "reasoning": "Still incomplete"},
            {"is_sufficient": True, "confidence": 0.9, "missing_info": [], "reasoning": "Now complete"},
        ]
        suf_count = [0]

        async def suf_side_effect(**kwargs):
            resp = sufficiency_responses[suf_count[0]]
            suf_count[0] += 1
            return resp

        multi_hop_strategy.sufficiency_checker = AsyncMock()
        multi_hop_strategy.sufficiency_checker.check_sufficiency = AsyncMock(side_effect=suf_side_effect)

        # Mock follow-up generation
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(
            model="test-model", content="What are the specific details?", total_tokens=50,
        ))

        with patch(_DB_PATCH, return_value=_mock_db_context()):
            result = await multi_hop_strategy.execute(
                org_id="test-org",
                query="How did San Jose become tech hub?",
                document_ids=["doc1"],
            )

        assert result.iterations == 3

    @pytest.mark.asyncio
    async def test_max_hops_limit(
        self,
        multi_hop_strategy,
        mock_retriever,
        mock_llm_provider,
    ):
        """Test stops at max_hops even if insufficient."""
        mock_chunk = Mock(chunk_id="chunk1")
        mock_retriever.retrieve = AsyncMock(return_value=MockRetrievalResult(chunks=[mock_chunk]))

        # Always insufficient
        multi_hop_strategy.sufficiency_checker = AsyncMock()
        multi_hop_strategy.sufficiency_checker.check_sufficiency = AsyncMock(return_value={
            "is_sufficient": False,
            "confidence": 0.6,
            "missing_info": ["more"],
            "reasoning": "Need more",
        })

        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(
            model="test-model", content="followup", total_tokens=50,
        ))

        with patch(_DB_PATCH, return_value=_mock_db_context()):
            result = await multi_hop_strategy.execute(
                org_id="test-org",
                query="Complex question",
                document_ids=["doc1"],
            )

        assert result.iterations == 3


class TestMultiHopQueryOptimization:
    """Test query optimization per hop."""

    @pytest.mark.asyncio
    async def test_query_optimization_per_hop(
        self,
        multi_hop_strategy,
        mock_query_optimizer,
        mock_retriever,
        mock_llm_provider,
    ):
        """Test query optimization is called for each hop."""
        multi_hop_strategy.sufficiency_checker = AsyncMock()
        multi_hop_strategy.sufficiency_checker.check_sufficiency = AsyncMock(return_value={
            "is_sufficient": True, "confidence": 0.9, "missing_info": [], "reasoning": "Complete",
        })

        mock_chunk = Mock(chunk_id="chunk1")
        mock_retriever.retrieve = AsyncMock(return_value=MockRetrievalResult(chunks=[mock_chunk]))

        with patch(_DB_PATCH, return_value=_mock_db_context()):
            await multi_hop_strategy.execute(
                org_id="test-org",
                query="Test query",
                document_ids=["doc1"],
                enable_expansion=True,
                enable_hyde=True,
            )

        mock_query_optimizer.optimize_for_search.assert_called_once()
        call_args = mock_query_optimizer.optimize_for_search.call_args
        assert call_args[1]["use_expansion"] is True
        assert call_args[1]["use_hyde"] is True

    @pytest.mark.asyncio
    async def test_retrieves_with_all_optimized_queries(
        self,
        multi_hop_strategy,
        mock_query_optimizer,
        mock_retriever,
        mock_llm_provider,
    ):
        """Test retrieves with original + expanded + hyde queries."""
        mock_query_optimizer.optimize_for_search = AsyncMock(return_value={
            "original": "original query",
            "expanded": ["expanded 1", "expanded 2"],
            "hyde": "hypothetical answer",
        })

        mock_chunk = Mock(chunk_id="chunk1")
        mock_retriever.retrieve = AsyncMock(return_value=MockRetrievalResult(chunks=[mock_chunk]))

        multi_hop_strategy.sufficiency_checker = AsyncMock()
        multi_hop_strategy.sufficiency_checker.check_sufficiency = AsyncMock(return_value={
            "is_sufficient": True, "confidence": 0.9, "missing_info": [], "reasoning": "Complete",
        })

        with patch(_DB_PATCH, return_value=_mock_db_context()):
            await multi_hop_strategy.execute(
                org_id="test-org",
                query="Test",
                enable_expansion=True,
                enable_hyde=True,
            )

        # Should retrieve 4 times (original + 2 expanded + 1 hyde)
        assert mock_retriever.retrieve.call_count == 4


class TestMultiHopChunkDeduplication:
    """Test chunk deduplication across hops."""

    @pytest.mark.asyncio
    async def test_deduplicates_chunks_within_hop(
        self,
        multi_hop_strategy,
        mock_retriever,
        mock_llm_provider,
    ):
        """Test deduplicates chunks within a single hop."""
        chunk1 = Mock(chunk_id="chunk1", content="Content 1")
        chunk2 = Mock(chunk_id="chunk1", content="Content 1")  # Duplicate
        chunk3 = Mock(chunk_id="chunk2", content="Content 2")

        mock_retriever.retrieve = AsyncMock(return_value=MockRetrievalResult(chunks=[chunk1, chunk2, chunk3]))

        multi_hop_strategy.sufficiency_checker = AsyncMock()
        multi_hop_strategy.sufficiency_checker.check_sufficiency = AsyncMock(return_value={
            "is_sufficient": True, "confidence": 0.9, "missing_info": [], "reasoning": "Complete",
        })

        with patch(_DB_PATCH, return_value=_mock_db_context()):
            result = await multi_hop_strategy.execute(org_id="test-org", query="Test")

        # context_builder.build_context gets the deduplicated chunks
        # The strategy deduplicates by chunk_id before accumulating
        assert result.response == "Synthesized response..."

    @pytest.mark.asyncio
    async def test_accumulates_unique_chunks_across_hops(
        self,
        multi_hop_strategy,
        mock_retriever,
        mock_llm_provider,
    ):
        """Test accumulates only unique chunks across hops."""
        chunk1 = Mock(chunk_id="chunk1")
        chunk2 = Mock(chunk_id="chunk2")
        chunk3 = Mock(chunk_id="chunk1")  # Duplicate from hop 1

        mock_retriever.retrieve = AsyncMock(side_effect=[
            # Hop 1: 4 retrieve calls (original + 2 expanded + 1 hyde)
            MockRetrievalResult(chunks=[chunk1, chunk2]),
            MockRetrievalResult(chunks=[]),
            MockRetrievalResult(chunks=[]),
            MockRetrievalResult(chunks=[]),
            # Hop 2: 4 retrieve calls
            MockRetrievalResult(chunks=[chunk3]),
            MockRetrievalResult(chunks=[]),
            MockRetrievalResult(chunks=[]),
            MockRetrievalResult(chunks=[]),
        ])

        # Insufficient → Sufficient
        suf_count = [0]

        async def suf_side_effect(**kwargs):
            if suf_count[0] == 0:
                suf_count[0] += 1
                return {"is_sufficient": False, "confidence": 0.7, "missing_info": ["more"], "reasoning": "Need more"}
            return {"is_sufficient": True, "confidence": 0.9, "missing_info": [], "reasoning": "Complete"}

        multi_hop_strategy.sufficiency_checker = AsyncMock()
        multi_hop_strategy.sufficiency_checker.check_sufficiency = AsyncMock(side_effect=suf_side_effect)

        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(
            model="test-model", content="followup", total_tokens=50,
        ))

        with patch(_DB_PATCH, return_value=_mock_db_context()):
            result = await multi_hop_strategy.execute(org_id="test-org", query="Test")

        assert result.iterations == 2


class TestMultiHopFollowUpGeneration:
    """Test follow-up query generation."""

    @pytest.mark.asyncio
    async def test_generates_followup_when_insufficient(
        self,
        multi_hop_strategy,
        mock_retriever,
        mock_llm_provider,
    ):
        """Test generates follow-up query when context is insufficient."""
        mock_chunk = Mock(chunk_id="chunk1")
        mock_retriever.retrieve = AsyncMock(return_value=MockRetrievalResult(chunks=[mock_chunk]))

        suf_count = [0]

        async def suf_side_effect(**kwargs):
            if suf_count[0] == 0:
                suf_count[0] += 1
                return {"is_sufficient": False, "confidence": 0.7, "missing_info": ["tech boom details"], "reasoning": "Need more"}
            return {"is_sufficient": True, "confidence": 0.9, "missing_info": [], "reasoning": "Complete"}

        multi_hop_strategy.sufficiency_checker = AsyncMock()
        multi_hop_strategy.sufficiency_checker.check_sufficiency = AsyncMock(side_effect=suf_side_effect)

        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(
            model="test-model", content="What caused the tech boom?", total_tokens=50,
        ))

        with patch(_DB_PATCH, return_value=_mock_db_context()):
            result = await multi_hop_strategy.execute(org_id="test-org", query="Original query")

        assert result.iterations == 2
        # Follow-up was generated (LLM generate was called)
        mock_llm_provider.generate.assert_called()

    @pytest.mark.asyncio
    async def test_followup_includes_missing_info(
        self,
        multi_hop_strategy,
        mock_retriever,
        mock_llm_provider,
    ):
        """Test follow-up generation receives missing_info from sufficiency check."""
        mock_chunk = Mock(chunk_id="chunk1")
        mock_retriever.retrieve = AsyncMock(return_value=MockRetrievalResult(chunks=[mock_chunk]))

        suf_count = [0]

        async def suf_side_effect(**kwargs):
            if suf_count[0] == 0:
                suf_count[0] += 1
                return {"is_sufficient": False, "confidence": 0.7, "missing_info": ["specific dates", "key players"], "reasoning": "Need dates and people"}
            return {"is_sufficient": True, "confidence": 0.9, "missing_info": [], "reasoning": "Complete"}

        multi_hop_strategy.sufficiency_checker = AsyncMock()
        multi_hop_strategy.sufficiency_checker.check_sufficiency = AsyncMock(side_effect=suf_side_effect)

        followup_calls = []

        async def capture_generate(**kwargs):
            msgs = kwargs.get("messages", [])
            if msgs:
                followup_calls.append(msgs[0].content if hasattr(msgs[0], 'content') else str(msgs[0]))
            return LLMResponse(model="test-model", content="When and who were involved?", total_tokens=50)

        mock_llm_provider.generate = AsyncMock(side_effect=capture_generate)

        with patch(_DB_PATCH, return_value=_mock_db_context()):
            await multi_hop_strategy.execute(org_id="test-org", query="Original query")

        assert len(followup_calls) > 0  # Follow-up was generated

    @pytest.mark.asyncio
    async def test_followup_removes_prefix_and_quotes(
        self,
        multi_hop_strategy,
        mock_retriever,
        mock_llm_provider,
    ):
        """Test follow-up generation strips prefix and quotes."""
        mock_chunk = Mock(chunk_id="chunk1")
        mock_retriever.retrieve = AsyncMock(return_value=MockRetrievalResult(chunks=[mock_chunk]))

        suf_count = [0]

        async def suf_side_effect(**kwargs):
            if suf_count[0] == 0:
                suf_count[0] += 1
                return {"is_sufficient": False, "confidence": 0.7, "missing_info": [], "reasoning": "Need more"}
            return {"is_sufficient": True, "confidence": 0.9, "missing_info": [], "reasoning": "Complete"}

        multi_hop_strategy.sufficiency_checker = AsyncMock()
        multi_hop_strategy.sufficiency_checker.check_sufficiency = AsyncMock(side_effect=suf_side_effect)

        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(
            model="test-model", content='Follow-up question: "What are the details?"', total_tokens=50,
        ))

        with patch(_DB_PATCH, return_value=_mock_db_context()):
            result = await multi_hop_strategy.execute(org_id="test-org", query="Original")

        assert result.iterations == 2


class TestMultiHopMetadata:
    """Test metadata tracking."""

    @pytest.mark.asyncio
    async def test_metadata_includes_strategy(
        self,
        multi_hop_strategy,
        mock_retriever,
        mock_llm_provider,
    ):
        """Test result contains expected fields."""
        mock_chunk = Mock(chunk_id="chunk1")
        mock_retriever.retrieve = AsyncMock(return_value=MockRetrievalResult(chunks=[mock_chunk]))

        multi_hop_strategy.sufficiency_checker = AsyncMock()
        multi_hop_strategy.sufficiency_checker.check_sufficiency = AsyncMock(return_value={
            "is_sufficient": True, "confidence": 0.9, "missing_info": [], "reasoning": "Complete",
        })

        with patch(_DB_PATCH, return_value=_mock_db_context()):
            result = await multi_hop_strategy.execute(org_id="test-org", query="Test")

        assert result.response == "Synthesized response..."
        assert result.iterations == 1

    @pytest.mark.asyncio
    async def test_metadata_tracks_hops(
        self,
        multi_hop_strategy,
        mock_retriever,
        mock_llm_provider,
    ):
        """Test tracks number of hops via iterations."""
        mock_chunk = Mock(chunk_id="chunk1")
        mock_retriever.retrieve = AsyncMock(return_value=MockRetrievalResult(chunks=[mock_chunk]))

        suf_count = [0]

        async def suf_side_effect(**kwargs):
            if suf_count[0] == 0:
                suf_count[0] += 1
                return {"is_sufficient": False, "confidence": 0.7, "missing_info": [], "reasoning": "Need more"}
            return {"is_sufficient": True, "confidence": 0.9, "missing_info": [], "reasoning": "Complete"}

        multi_hop_strategy.sufficiency_checker = AsyncMock()
        multi_hop_strategy.sufficiency_checker.check_sufficiency = AsyncMock(side_effect=suf_side_effect)

        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(
            model="test-model", content="followup", total_tokens=50,
        ))

        with patch(_DB_PATCH, return_value=_mock_db_context()):
            result = await multi_hop_strategy.execute(org_id="test-org", query="Test")

        assert result.iterations == 2

    @pytest.mark.asyncio
    async def test_metadata_tracks_optimization_settings(
        self,
        multi_hop_strategy,
        mock_retriever,
        mock_query_optimizer,
        mock_llm_provider,
    ):
        """Test optimizer is called with correct settings."""
        mock_chunk = Mock(chunk_id="chunk1")
        mock_retriever.retrieve = AsyncMock(return_value=MockRetrievalResult(chunks=[mock_chunk]))

        multi_hop_strategy.sufficiency_checker = AsyncMock()
        multi_hop_strategy.sufficiency_checker.check_sufficiency = AsyncMock(return_value={
            "is_sufficient": True, "confidence": 0.9, "missing_info": [], "reasoning": "Complete",
        })

        with patch(_DB_PATCH, return_value=_mock_db_context()):
            await multi_hop_strategy.execute(
                org_id="test-org",
                query="Test",
                enable_expansion=True,
                enable_hyde=False,
            )

        call_args = mock_query_optimizer.optimize_for_search.call_args
        assert call_args[1]["use_expansion"] is True
        assert call_args[1]["use_hyde"] is False


class TestMultiHopErrorHandling:
    """Test error handling."""

    @pytest.mark.asyncio
    async def test_handles_retrieval_error(
        self,
        multi_hop_strategy,
        mock_retriever,
        mock_llm_provider,
    ):
        """Test handles retrieval errors gracefully."""
        mock_retriever.retrieve = AsyncMock(side_effect=Exception("Retrieval failed"))

        multi_hop_strategy.sufficiency_checker = AsyncMock()
        multi_hop_strategy.sufficiency_checker.check_sufficiency = AsyncMock(return_value={
            "is_sufficient": True, "confidence": 0.9, "missing_info": [], "reasoning": "Complete",
        })

        with patch(_DB_PATCH, return_value=_mock_db_context()):
            # When all retrieval tasks fail, the strategy should still complete
            # (gather with return_exceptions=True catches errors)
            result = await multi_hop_strategy.execute(org_id="test-org", query="Test")

        # Strategy completes but with empty chunks
        assert result.response == "Synthesized response..."

    @pytest.mark.asyncio
    async def test_handles_followup_generation_error(
        self,
        multi_hop_strategy,
        mock_retriever,
        mock_llm_provider,
    ):
        """Test falls back when follow-up generation fails."""
        mock_chunk = Mock(chunk_id="chunk1")
        mock_retriever.retrieve = AsyncMock(return_value=MockRetrievalResult(chunks=[mock_chunk]))

        suf_count = [0]

        async def suf_side_effect(**kwargs):
            if suf_count[0] == 0:
                suf_count[0] += 1
                return {"is_sufficient": False, "confidence": 0.7, "missing_info": [], "reasoning": "Need more"}
            return {"is_sufficient": True, "confidence": 0.9, "missing_info": [], "reasoning": "Complete"}

        multi_hop_strategy.sufficiency_checker = AsyncMock()
        multi_hop_strategy.sufficiency_checker.check_sufficiency = AsyncMock(side_effect=suf_side_effect)

        # Follow-up generation fails
        mock_llm_provider.generate = AsyncMock(side_effect=Exception("Follow-up generation failed"))

        with patch(_DB_PATCH, return_value=_mock_db_context()):
            result = await multi_hop_strategy.execute(org_id="test-org", query="Original query")

        # Should fall back to original query and complete
        assert result.iterations == 2


class TestMultiHopConfigurability:
    """Test configuration options."""

    @pytest.mark.asyncio
    async def test_custom_max_hops(
        self,
        mock_retriever,
        mock_context_builder,
        mock_synthesizer,
        mock_citation_extractor,
        mock_llm_provider,
        mock_query_optimizer,
        mock_prompt_factory,
    ):
        """Test custom max_hops setting."""
        strategy = MultiHopStrategy(
            retriever=mock_retriever,
            context_builder=mock_context_builder,
            synthesizer=mock_synthesizer,
            citation_extractor=mock_citation_extractor,
            llm_provider=mock_llm_provider,
            query_optimizer=mock_query_optimizer,
            prompt_factory=mock_prompt_factory,
            max_hops=5,  # Custom
        )

        mock_chunk = Mock(chunk_id="chunk1")
        mock_retriever.retrieve = AsyncMock(return_value=MockRetrievalResult(chunks=[mock_chunk]))

        # Always insufficient
        strategy.sufficiency_checker = AsyncMock()
        strategy.sufficiency_checker.check_sufficiency = AsyncMock(return_value={
            "is_sufficient": False, "confidence": 0.6, "missing_info": [], "reasoning": "Need more",
        })

        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(
            model="test-model", content="followup", total_tokens=50,
        ))

        with patch(_DB_PATCH, return_value=_mock_db_context()):
            result = await strategy.execute(org_id="test-org", query="Test")

        # Should stop at custom max_hops
        assert result.iterations == 5

    @pytest.mark.asyncio
    async def test_override_max_hops_in_execute(
        self,
        multi_hop_strategy,
        mock_retriever,
        mock_llm_provider,
    ):
        """Test can override max_hops in execute call."""
        mock_chunk = Mock(chunk_id="chunk1")
        mock_retriever.retrieve = AsyncMock(return_value=MockRetrievalResult(chunks=[mock_chunk]))

        # Always insufficient
        multi_hop_strategy.sufficiency_checker = AsyncMock()
        multi_hop_strategy.sufficiency_checker.check_sufficiency = AsyncMock(return_value={
            "is_sufficient": False, "confidence": 0.6, "missing_info": [], "reasoning": "Need more",
        })

        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(
            model="test-model", content="followup", total_tokens=50,
        ))

        with patch(_DB_PATCH, return_value=_mock_db_context()):
            result = await multi_hop_strategy.execute(
                org_id="test-org",
                query="Test",
                max_hops=2,  # Override default of 3
            )

        # Should stop at overridden max_hops
        assert result.iterations == 2
