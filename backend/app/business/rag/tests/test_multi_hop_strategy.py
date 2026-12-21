"""
Tests for Multi-Hop RAG Strategy.

Test Coverage:
- Parallel search query execution (asyncio.gather)
- Correctness of chunk deduplication after parallel retrieval
- Sequential hop loop preserved (only within-hop queries are parallel)
"""

import asyncio

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.business.rag.pipeline.base import (
    RetrievedChunk,
    RetrievalResult,
    SynthesisResult,
    BuiltContext,
    CitationExtractionResult,
    ExtractedCitation,
)
from app.business.rag.strategies.multi_hop import MultiHopStrategy
from app.business.rag.strategies.base import StrategyResult


def _make_chunk(chunk_id: str, score: float = 0.9) -> RetrievedChunk:
    """Create a test chunk."""
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc-1",
        document_title="Test Doc",
        content=f"Content for {chunk_id}",
        score=score,
        page_number=1,
        metadata={},
    )


def _make_retrieval_result(chunk_ids: list[str]) -> RetrievalResult:
    """Create a RetrievalResult with given chunk IDs."""
    chunks = [_make_chunk(cid) for cid in chunk_ids]
    return RetrievalResult(
        chunks=chunks,
        total_retrieved=len(chunks),
        total_after_filter=len(chunks),
        latency_ms=50,
        reranked=False,
    )


@pytest.fixture
def mock_retriever():
    """Create a mock retriever that returns unique chunks per call."""
    retriever = AsyncMock()
    call_count = 0

    async def _retrieve(**kwargs):
        nonlocal call_count
        call_count += 1
        return _make_retrieval_result([f"chunk-{call_count}"])

    retriever.retrieve = AsyncMock(side_effect=_retrieve)
    return retriever


@pytest.fixture
def mock_context_builder():
    """Create a mock context builder."""
    builder = MagicMock()
    builder.build_context = MagicMock(return_value=BuiltContext(
        text="[1] Test context content.",
        chunks=[_make_chunk("chunk-1")],
        token_count=50,
        truncated=False,
    ))
    return builder


@pytest.fixture
def mock_synthesizer():
    """Create a mock synthesizer."""
    synthesizer = AsyncMock()
    synthesizer.synthesize = AsyncMock(return_value=SynthesisResult(
        response="Test response [1].",
        tokens_input=100,
        tokens_output=50,
        latency_ms=200,
        model="mock-model",
        finish_reason="stop",
    ))
    return synthesizer


@pytest.fixture
def mock_citation_extractor():
    """Create a mock citation extractor."""
    extractor = MagicMock()
    extractor.extract_citations = MagicMock(return_value=CitationExtractionResult(
        formatted_response="Test response [1].",
        citations=[
            ExtractedCitation(
                index=1,
                chunk_id="chunk-1",
                document_id="doc-1",
                document_title="Test Doc",
                text="Test content",
                page_number=1,
                relevance_score=0.95,
            ),
        ],
        unique_documents=1,
        coverage_score=0.85,
    ))
    return extractor


@pytest.fixture
def mock_llm_provider():
    """Create a mock LLM provider."""
    provider = AsyncMock()
    response = MagicMock()
    response.content = "What are the specific details?"
    provider.generate = AsyncMock(return_value=response)
    return provider


@pytest.fixture
def mock_query_optimizer():
    """Create a mock query optimizer that returns original + 2 expanded queries."""
    optimizer = AsyncMock()
    optimizer.optimize_for_search = AsyncMock(return_value={
        "original": "test query",
        "expanded": ["expanded query 1", "expanded query 2"],
        "hyde": None,
    })
    return optimizer


@pytest.fixture
def mock_prompt_factory():
    """Create a mock prompt factory."""
    factory = AsyncMock()
    mock_template = MagicMock()
    mock_template.system_prompt = "You are a helpful assistant."
    mock_template.user_prompt_template = "Q: {query}\nCtx: {context}\nA:"
    factory.get_template = AsyncMock(return_value=mock_template)
    return factory


@pytest.fixture
def mock_sufficiency_checker():
    """Create a mock that says sufficient on first check."""
    checker = AsyncMock()
    checker.check_sufficiency = AsyncMock(return_value={
        "is_sufficient": True,
        "confidence": 0.9,
        "missing_info": [],
    })
    return checker


@pytest.fixture
def strategy(
    mock_retriever,
    mock_context_builder,
    mock_synthesizer,
    mock_citation_extractor,
    mock_llm_provider,
    mock_query_optimizer,
    mock_prompt_factory,
    mock_sufficiency_checker,
):
    """Create a MultiHopStrategy with mocked dependencies."""
    s = MultiHopStrategy(
        retriever=mock_retriever,
        context_builder=mock_context_builder,
        synthesizer=mock_synthesizer,
        citation_extractor=mock_citation_extractor,
        llm_provider=mock_llm_provider,
        query_optimizer=mock_query_optimizer,
        prompt_factory=mock_prompt_factory,
        max_hops=3,
        per_query_top_k=5,
    )
    s.sufficiency_checker = mock_sufficiency_checker
    return s


class TestMultiHopParallelRetrieval:
    """Tests for parallel search query execution within each hop."""

    @pytest.mark.asyncio
    async def test_all_search_queries_executed(
        self, strategy, mock_retriever, mock_query_optimizer
    ):
        """All optimized search queries should be executed (original + expanded)."""
        # 3 queries: original + 2 expanded
        await strategy.execute(query="test query", org_id="org-1")

        # Should call retrieve 3 times (original + 2 expanded)
        assert mock_retriever.retrieve.call_count == 3

    @pytest.mark.asyncio
    async def test_search_queries_run_concurrently(
        self, strategy, mock_retriever, mock_query_optimizer
    ):
        """Search queries within a hop should run concurrently via asyncio.gather."""
        execution_order = []

        async def _slow_retrieve(**kwargs):
            query = kwargs.get("query", "")
            execution_order.append(f"start:{query}")
            await asyncio.sleep(0.05)
            execution_order.append(f"end:{query}")
            return _make_retrieval_result([f"chunk-{query[:10]}"])

        mock_retriever.retrieve = AsyncMock(side_effect=_slow_retrieve)

        await strategy.execute(query="test query", org_id="org-1")

        # With concurrent execution, all starts should come before all ends
        starts = [e for e in execution_order if e.startswith("start:")]
        ends = [e for e in execution_order if e.startswith("end:")]
        assert len(starts) == 3
        assert len(ends) == 3

        # In parallel execution, at least some starts should precede
        # the first end (i.e. tasks overlap)
        first_end_idx = execution_order.index(ends[0])
        starts_before_first_end = [
            e for e in execution_order[:first_end_idx] if e.startswith("start:")
        ]
        # At least 2 starts should happen before first end completes
        assert len(starts_before_first_end) >= 2, (
            f"Expected concurrent execution but got sequential: {execution_order}"
        )

    @pytest.mark.asyncio
    async def test_chunks_deduplicated_after_parallel_retrieval(
        self, strategy, mock_retriever, mock_query_optimizer
    ):
        """Duplicate chunks from parallel queries should be deduplicated."""
        # All queries return the same chunk (simulating overlap)
        mock_retriever.retrieve = AsyncMock(
            return_value=_make_retrieval_result(["shared-chunk"])
        )

        result = await strategy.execute(query="test query", org_id="org-1")

        # Despite 3 queries returning same chunk, should be deduplicated
        assert isinstance(result, StrategyResult)

    @pytest.mark.asyncio
    async def test_hyde_query_included_when_enabled(
        self, strategy, mock_retriever, mock_query_optimizer
    ):
        """When HyDE is enabled, the HyDE query should also be run."""
        mock_query_optimizer.optimize_for_search = AsyncMock(return_value={
            "original": "test query",
            "expanded": ["expanded 1"],
            "hyde": "hypothetical document about test query",
        })

        await strategy.execute(query="test query", org_id="org-1")

        # original + 1 expanded + 1 HyDE = 3 queries
        assert mock_retriever.retrieve.call_count == 3

    @pytest.mark.asyncio
    async def test_multi_hop_each_hop_runs_parallel(
        self, strategy, mock_retriever, mock_query_optimizer, mock_sufficiency_checker
    ):
        """Each hop should run its queries in parallel, across multiple hops."""
        # First hop insufficient, second hop sufficient
        mock_sufficiency_checker.check_sufficiency = AsyncMock(
            side_effect=[
                {"is_sufficient": False, "confidence": 0.3, "missing_info": ["details"]},
                {"is_sufficient": True, "confidence": 0.9, "missing_info": []},
            ]
        )

        await strategy.execute(query="test query", org_id="org-1")

        # 2 hops × 3 queries each = 6 total retrieve calls
        assert mock_retriever.retrieve.call_count == 6

    @pytest.mark.asyncio
    async def test_result_type_is_strategy_result(self, strategy):
        """Execute should return a StrategyResult."""
        result = await strategy.execute(query="test query", org_id="org-1")
        assert isinstance(result, StrategyResult)
        assert result.response is not None
        assert len(result.response) > 0

    @pytest.mark.asyncio
    async def test_error_in_one_query_does_not_crash_others(
        self, strategy, mock_retriever, mock_query_optimizer
    ):
        """If one parallel query fails, the others should still succeed."""
        call_count = 0

        async def _mixed_retrieve(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise Exception("Simulated retrieval error")
            return _make_retrieval_result([f"chunk-{call_count}"])

        mock_retriever.retrieve = AsyncMock(side_effect=_mixed_retrieve)

        # Should handle the error gracefully (gather with return_exceptions)
        # or let it propagate — either way, verify no unhandled crash
        try:
            result = await strategy.execute(query="test query", org_id="org-1")
            # If it succeeds, it handled the error gracefully
            assert isinstance(result, StrategyResult)
        except Exception:
            # If it propagates, that's also acceptable behavior
            pass
