"""
Tests for Multi-Hop RAG Strategy — Reflection integration.

TDD RED phase: These tests verify that when use_reflection=True,
the multi-hop strategy uses ReflectionService instead of truncation
in _generate_followup().
"""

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
    retriever = AsyncMock()
    call_count = 0

    async def _retrieve(**kwargs):
        nonlocal call_count
        call_count += 1
        return _make_retrieval_result([f"chunk-{call_count}"])

    retriever.retrieve = AsyncMock(side_effect=_retrieve)
    # rerank_chunks passthrough (deferred reranking)
    retriever.rerank_chunks = AsyncMock(side_effect=lambda query, chunks, top_n=10: chunks)
    return retriever


@pytest.fixture
def mock_context_builder():
    builder = MagicMock()
    builder.build_context = MagicMock(return_value=BuiltContext(
        text="[1] Test context content about AI in healthcare.",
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
    response.content = "What are the specific clinical trial results?"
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
def mock_reflection_service():
    service = AsyncMock()
    service.reflect_context = AsyncMock(
        return_value="Summary: Documents discuss AI in healthcare. Key entities: Mayo Clinic, DeepMind. Missing: clinical trial data."
    )
    return service


def _make_strategy_with_reflection(
    mock_retriever,
    mock_context_builder,
    mock_synthesizer,
    mock_citation_extractor,
    mock_llm_provider,
    mock_query_optimizer,
    mock_prompt_factory,
    mock_sufficiency_checker,
    mock_reflection_service,
    use_reflection: bool = True,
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
        use_reflection=use_reflection,
        reflection_service=mock_reflection_service if use_reflection else None,
    )
    s.sufficiency_checker = mock_sufficiency_checker
    return s


class TestMultiHopReflectionIntegration:
    """Tests for reflection replacing truncation in multi-hop follow-ups."""

    @pytest.mark.asyncio
    async def test_reflection_called_when_enabled(
        self,
        mock_retriever,
        mock_context_builder,
        mock_synthesizer,
        mock_citation_extractor,
        mock_llm_provider,
        mock_query_optimizer,
        mock_prompt_factory,
        mock_reflection_service,
    ):
        """When use_reflection=True, ReflectionService.reflect_context should be called."""
        mock_sufficiency = AsyncMock()
        mock_sufficiency.check_sufficiency = AsyncMock(
            side_effect=[
                {"is_sufficient": False, "confidence": 0.5, "missing_info": ["details"]},
                {"is_sufficient": True, "confidence": 0.9, "missing_info": []},
            ]
        )

        strategy = _make_strategy_with_reflection(
            mock_retriever, mock_context_builder, mock_synthesizer,
            mock_citation_extractor, mock_llm_provider, mock_query_optimizer,
            mock_prompt_factory, mock_sufficiency, mock_reflection_service,
            use_reflection=True,
        )

        await strategy.execute(query="How is AI used in healthcare?", org_id="org-1")

        # Reflection should be called once (after hop 1, before follow-up generation)
        mock_reflection_service.reflect_context.assert_called_once()

    @pytest.mark.asyncio
    async def test_reflection_not_called_when_disabled(
        self,
        mock_retriever,
        mock_context_builder,
        mock_synthesizer,
        mock_citation_extractor,
        mock_llm_provider,
        mock_query_optimizer,
        mock_prompt_factory,
        mock_reflection_service,
    ):
        """When use_reflection=False, ReflectionService should NOT be called."""
        mock_sufficiency = AsyncMock()
        mock_sufficiency.check_sufficiency = AsyncMock(
            side_effect=[
                {"is_sufficient": False, "confidence": 0.5, "missing_info": ["details"]},
                {"is_sufficient": True, "confidence": 0.9, "missing_info": []},
            ]
        )

        strategy = _make_strategy_with_reflection(
            mock_retriever, mock_context_builder, mock_synthesizer,
            mock_citation_extractor, mock_llm_provider, mock_query_optimizer,
            mock_prompt_factory, mock_sufficiency, mock_reflection_service,
            use_reflection=False,
        )

        await strategy.execute(query="test query", org_id="org-1")

        # Reflection should NOT be called
        mock_reflection_service.reflect_context.assert_not_called()

    @pytest.mark.asyncio
    async def test_reflection_fallback_on_error(
        self,
        mock_retriever,
        mock_context_builder,
        mock_synthesizer,
        mock_citation_extractor,
        mock_llm_provider,
        mock_query_optimizer,
        mock_prompt_factory,
    ):
        """If reflection fails, should gracefully fall back to truncation."""
        mock_reflection = AsyncMock()
        mock_reflection.reflect_context = AsyncMock(
            side_effect=RuntimeError("LLM failed")
        )

        mock_sufficiency = AsyncMock()
        mock_sufficiency.check_sufficiency = AsyncMock(
            side_effect=[
                {"is_sufficient": False, "confidence": 0.5, "missing_info": ["details"]},
                {"is_sufficient": True, "confidence": 0.9, "missing_info": []},
            ]
        )

        strategy = _make_strategy_with_reflection(
            mock_retriever, mock_context_builder, mock_synthesizer,
            mock_citation_extractor, mock_llm_provider, mock_query_optimizer,
            mock_prompt_factory, mock_sufficiency, mock_reflection,
            use_reflection=True,
        )

        # Should NOT raise — should fall back to truncation
        result = await strategy.execute(query="test query", org_id="org-1")
        assert isinstance(result, StrategyResult)

    @pytest.mark.asyncio
    async def test_result_still_valid_with_reflection(
        self,
        mock_retriever,
        mock_context_builder,
        mock_synthesizer,
        mock_citation_extractor,
        mock_llm_provider,
        mock_query_optimizer,
        mock_prompt_factory,
        mock_reflection_service,
    ):
        """End result should be a valid StrategyResult regardless of reflection."""
        mock_sufficiency = AsyncMock()
        mock_sufficiency.check_sufficiency = AsyncMock(return_value={
            "is_sufficient": True,
            "confidence": 0.95,
            "missing_info": [],
        })

        strategy = _make_strategy_with_reflection(
            mock_retriever, mock_context_builder, mock_synthesizer,
            mock_citation_extractor, mock_llm_provider, mock_query_optimizer,
            mock_prompt_factory, mock_sufficiency, mock_reflection_service,
            use_reflection=True,
        )

        result = await strategy.execute(query="test query", org_id="org-1")
        assert isinstance(result, StrategyResult)
        assert result.response is not None
