"""
Tests for deferred reranking optimization.

Verifies that when rag_deferred_rerank=True:
- multi_hop and sub_question strategies pass rerank=False to retriever
- A single rerank_chunks() call happens after merge/dedup
- When rag_deferred_rerank=False, original behavior is preserved
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch, call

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
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc-1",
        document_title="Test Doc",
        content=f"Content for {chunk_id}",
        score=score,
        page_number=1,
        metadata={},
    )


def _make_retrieval_result(chunk_ids: list[str], reranked: bool = False) -> RetrievalResult:
    chunks = [_make_chunk(cid) for cid in chunk_ids]
    return RetrievalResult(
        chunks=chunks,
        total_retrieved=len(chunks),
        total_after_filter=len(chunks),
        latency_ms=50,
        reranked=reranked,
    )


@pytest.fixture
def mock_retriever():
    retriever = AsyncMock()
    call_count = 0

    async def _retrieve(**kwargs):
        nonlocal call_count
        call_count += 1
        return _make_retrieval_result([f"chunk-{call_count}"])

    retriever.retrieve = AsyncMock(side_effect=_retrieve)
    retriever.rerank_chunks = AsyncMock(
        side_effect=lambda query, chunks, top_n: chunks[:top_n]
    )
    return retriever


@pytest.fixture
def mock_context_builder():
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
    provider = AsyncMock()
    response = MagicMock()
    response.content = "What are the specific details?"
    provider.generate = AsyncMock(return_value=response)
    return provider


@pytest.fixture
def mock_query_optimizer():
    optimizer = AsyncMock()
    optimizer.optimize_for_search = AsyncMock(return_value={
        "original": "test query",
        "expanded": ["expanded query 1", "expanded query 2"],
        "hyde": None,
    })
    return optimizer


@pytest.fixture
def mock_prompt_factory():
    factory = AsyncMock()
    mock_template = MagicMock()
    mock_template.system_prompt = "You are a helpful assistant."
    mock_template.user_prompt_template = "Q: {query}\nCtx: {context}\nA:"
    factory.get_template = AsyncMock(return_value=mock_template)
    return factory


@pytest.fixture
def mock_sufficiency_checker():
    checker = AsyncMock()
    checker.check_sufficiency = AsyncMock(return_value={
        "is_sufficient": True,
        "confidence": 0.9,
        "missing_info": [],
    })
    return checker


@pytest.fixture
def multi_hop_strategy(
    mock_retriever,
    mock_context_builder,
    mock_synthesizer,
    mock_citation_extractor,
    mock_llm_provider,
    mock_query_optimizer,
    mock_prompt_factory,
    mock_sufficiency_checker,
):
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


class TestMultiHopDeferredReranking:
    """Tests for deferred reranking in multi-hop strategy."""

    @pytest.mark.asyncio
    async def test_deferred_rerank_passes_rerank_false(
        self, multi_hop_strategy, mock_retriever
    ):
        """When rag_deferred_rerank=True, retriever.retrieve should get rerank=False."""
        with patch("app.platform.config.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(rag_deferred_rerank=True)

            await multi_hop_strategy.execute(query="test query", org_id="org-1")

            # All retrieve calls should have rerank=False
            for c in mock_retriever.retrieve.call_args_list:
                assert c.kwargs.get("rerank") is False, (
                    f"Expected rerank=False but got {c.kwargs}"
                )

    @pytest.mark.asyncio
    async def test_deferred_rerank_calls_rerank_chunks_once(
        self, multi_hop_strategy, mock_retriever
    ):
        """When rag_deferred_rerank=True, rerank_chunks should be called once per hop."""
        with patch("app.platform.config.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(rag_deferred_rerank=True)

            await multi_hop_strategy.execute(query="test query", org_id="org-1")

            # Should call rerank_chunks once (1 hop, sufficient after first)
            assert mock_retriever.rerank_chunks.call_count == 1

    @pytest.mark.asyncio
    async def test_deferred_rerank_disabled_preserves_original_behavior(
        self, multi_hop_strategy, mock_retriever
    ):
        """When rag_deferred_rerank=False, retriever.retrieve should get rerank=True (default)."""
        with patch("app.platform.config.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(rag_deferred_rerank=False)

            await multi_hop_strategy.execute(query="test query", org_id="org-1")

            # All retrieve calls should NOT have rerank=False
            for c in mock_retriever.retrieve.call_args_list:
                assert c.kwargs.get("rerank") is True

            # rerank_chunks should NOT be called
            assert mock_retriever.rerank_chunks.call_count == 0

    @pytest.mark.asyncio
    async def test_deferred_rerank_multi_hop_calls_rerank_per_hop(
        self, multi_hop_strategy, mock_retriever, mock_sufficiency_checker
    ):
        """With 2 hops, rerank_chunks should be called twice."""
        mock_sufficiency_checker.check_sufficiency = AsyncMock(
            side_effect=[
                {"is_sufficient": False, "confidence": 0.3, "missing_info": ["details"]},
                {"is_sufficient": True, "confidence": 0.9, "missing_info": []},
            ]
        )

        with patch("app.platform.config.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(rag_deferred_rerank=True)

            await multi_hop_strategy.execute(query="test query", org_id="org-1")

            assert mock_retriever.rerank_chunks.call_count == 2


class TestRetrieverRerankChunks:
    """Tests for Retriever.rerank_chunks() method."""

    @pytest.mark.asyncio
    async def test_rerank_chunks_delegates_to_search_service(self):
        """rerank_chunks should convert chunks and call search_service.rerank_results."""
        from app.business.rag.pipeline.retriever import Retriever
        from app.business.search.engines.base import SearchEngineResult

        mock_search_service = AsyncMock()
        # Return reranked results (as SearchEngineResult)
        reranked_engine_result = SearchEngineResult(
            chunk_id="chunk-1",
            document_id="doc-1",
            document_title="Test Doc",
            content="Content for chunk-1",
            score=0.95,
            page_number=1,
            chunk_index=0,
            metadata={},
        )
        mock_search_service.rerank_results = AsyncMock(
            return_value=([reranked_engine_result], 150, "remote")
        )

        retriever = Retriever(search_service=mock_search_service)

        chunks = [_make_chunk("chunk-1"), _make_chunk("chunk-2")]
        result = await retriever.rerank_chunks(query="test", chunks=chunks, top_n=5)

        mock_search_service.rerank_results.assert_called_once()
        assert len(result) == 1
        assert result[0].chunk_id == "chunk-1"
        assert result[0].score == 0.95

    @pytest.mark.asyncio
    async def test_rerank_chunks_returns_original_on_failure(self):
        """If reranker is unavailable, return original chunks trimmed to top_n."""
        from app.business.rag.pipeline.retriever import Retriever

        mock_search_service = AsyncMock()
        # Reranker unavailable — returns None latency
        mock_search_service.rerank_results = AsyncMock(
            return_value=([_make_chunk("c1")], None, None)
        )

        retriever = Retriever(search_service=mock_search_service)

        chunks = [_make_chunk("chunk-1"), _make_chunk("chunk-2"), _make_chunk("chunk-3")]
        result = await retriever.rerank_chunks(query="test", chunks=chunks, top_n=2)

        assert len(result) == 2
        assert result[0].chunk_id == "chunk-1"

    @pytest.mark.asyncio
    async def test_rerank_chunks_empty_input(self):
        """Empty chunks should return empty list without calling reranker."""
        from app.business.rag.pipeline.retriever import Retriever

        mock_search_service = AsyncMock()
        retriever = Retriever(search_service=mock_search_service)

        result = await retriever.rerank_chunks(query="test", chunks=[], top_n=5)

        assert result == []
        mock_search_service.rerank_results.assert_not_called()
