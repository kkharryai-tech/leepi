"""
Tests for Multi-Hop RAG Strategy — Early Confidence Stop.

TDD RED phase: These tests define expected behavior for stopping
multi-hop iteration early when sufficiency confidence is high enough,
even if is_sufficient=False.

This saves 500-1000ms per query by skipping unnecessary hops.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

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


def _make_strategy(
    mock_retriever,
    mock_context_builder,
    mock_synthesizer,
    mock_citation_extractor,
    mock_llm_provider,
    mock_query_optimizer,
    mock_prompt_factory,
    mock_sufficiency_checker,
    early_stop_confidence: float = 0.85,
):
    """Create MultiHopStrategy with configurable early stop confidence."""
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
        early_stop_confidence=early_stop_confidence,
    )
    s.sufficiency_checker = mock_sufficiency_checker
    return s


class TestMultiHopEarlyConfidenceStop:
    """Tests for early stopping when sufficiency confidence is high."""

    @pytest.mark.asyncio
    async def test_early_stop_at_high_confidence(
        self,
        mock_retriever,
        mock_context_builder,
        mock_synthesizer,
        mock_citation_extractor,
        mock_llm_provider,
        mock_query_optimizer,
        mock_prompt_factory,
    ):
        """When confidence >= early_stop_confidence, stop even if is_sufficient=False."""
        mock_sufficiency = AsyncMock()
        mock_sufficiency.check_sufficiency = AsyncMock(return_value={
            "is_sufficient": False,  # NOT sufficient, but high confidence
            "confidence": 0.90,
            "missing_info": ["minor detail"],
        })

        strategy = _make_strategy(
            mock_retriever, mock_context_builder, mock_synthesizer,
            mock_citation_extractor, mock_llm_provider, mock_query_optimizer,
            mock_prompt_factory, mock_sufficiency,
            early_stop_confidence=0.85,
        )

        result = await strategy.execute(query="test query", org_id="org-1")

        # Should stop after 1 hop (confidence 0.90 >= 0.85 threshold)
        assert mock_sufficiency.check_sufficiency.call_count == 1
        assert isinstance(result, StrategyResult)

    @pytest.mark.asyncio
    async def test_no_early_stop_at_low_confidence(
        self,
        mock_retriever,
        mock_context_builder,
        mock_synthesizer,
        mock_citation_extractor,
        mock_llm_provider,
        mock_query_optimizer,
        mock_prompt_factory,
    ):
        """When confidence < threshold and is_sufficient=False, continue hopping."""
        mock_sufficiency = AsyncMock()
        mock_sufficiency.check_sufficiency = AsyncMock(
            side_effect=[
                {"is_sufficient": False, "confidence": 0.60, "missing_info": ["key info"]},
                {"is_sufficient": False, "confidence": 0.65, "missing_info": ["more info"]},
                {"is_sufficient": False, "confidence": 0.70, "missing_info": ["last detail"]},
            ]
        )

        strategy = _make_strategy(
            mock_retriever, mock_context_builder, mock_synthesizer,
            mock_citation_extractor, mock_llm_provider, mock_query_optimizer,
            mock_prompt_factory, mock_sufficiency,
            early_stop_confidence=0.85,
        )

        result = await strategy.execute(query="test query", org_id="org-1")

        # Should use all 3 hops (all confidences < 0.85)
        assert mock_sufficiency.check_sufficiency.call_count == 3
        assert isinstance(result, StrategyResult)

    @pytest.mark.asyncio
    async def test_early_stop_respects_custom_threshold(
        self,
        mock_retriever,
        mock_context_builder,
        mock_synthesizer,
        mock_citation_extractor,
        mock_llm_provider,
        mock_query_optimizer,
        mock_prompt_factory,
    ):
        """Custom threshold of 0.95 should NOT stop at 0.90 confidence."""
        mock_sufficiency = AsyncMock()
        mock_sufficiency.check_sufficiency = AsyncMock(
            side_effect=[
                {"is_sufficient": False, "confidence": 0.90, "missing_info": ["detail"]},
                {"is_sufficient": True, "confidence": 0.95, "missing_info": []},
            ]
        )

        strategy = _make_strategy(
            mock_retriever, mock_context_builder, mock_synthesizer,
            mock_citation_extractor, mock_llm_provider, mock_query_optimizer,
            mock_prompt_factory, mock_sufficiency,
            early_stop_confidence=0.95,  # Higher threshold
        )

        result = await strategy.execute(query="test query", org_id="org-1")

        # Hop 1: confidence 0.90 < 0.95 threshold → continue
        # Hop 2: is_sufficient=True → stop normally
        assert mock_sufficiency.check_sufficiency.call_count == 2
        assert isinstance(result, StrategyResult)

    @pytest.mark.asyncio
    async def test_early_stop_disabled_with_threshold_1(
        self,
        mock_retriever,
        mock_context_builder,
        mock_synthesizer,
        mock_citation_extractor,
        mock_llm_provider,
        mock_query_optimizer,
        mock_prompt_factory,
    ):
        """Setting threshold to 1.0 effectively disables early stopping."""
        mock_sufficiency = AsyncMock()
        mock_sufficiency.check_sufficiency = AsyncMock(
            side_effect=[
                {"is_sufficient": False, "confidence": 0.99, "missing_info": ["tiny detail"]},
                {"is_sufficient": False, "confidence": 0.99, "missing_info": ["tiny detail"]},
                {"is_sufficient": False, "confidence": 0.99, "missing_info": ["tiny detail"]},
            ]
        )

        strategy = _make_strategy(
            mock_retriever, mock_context_builder, mock_synthesizer,
            mock_citation_extractor, mock_llm_provider, mock_query_optimizer,
            mock_prompt_factory, mock_sufficiency,
            early_stop_confidence=1.0,  # Disabled — nothing can reach 1.0
        )

        result = await strategy.execute(query="test query", org_id="org-1")

        # Should use all 3 hops (threshold 1.0 is unreachable)
        assert mock_sufficiency.check_sufficiency.call_count == 3
        assert isinstance(result, StrategyResult)

    @pytest.mark.asyncio
    async def test_is_sufficient_still_stops_normally(
        self,
        mock_retriever,
        mock_context_builder,
        mock_synthesizer,
        mock_citation_extractor,
        mock_llm_provider,
        mock_query_optimizer,
        mock_prompt_factory,
    ):
        """Normal is_sufficient=True should still stop, regardless of early stop threshold."""
        mock_sufficiency = AsyncMock()
        mock_sufficiency.check_sufficiency = AsyncMock(return_value={
            "is_sufficient": True,
            "confidence": 0.50,  # Low confidence but sufficient
            "missing_info": [],
        })

        strategy = _make_strategy(
            mock_retriever, mock_context_builder, mock_synthesizer,
            mock_citation_extractor, mock_llm_provider, mock_query_optimizer,
            mock_prompt_factory, mock_sufficiency,
            early_stop_confidence=0.85,
        )

        result = await strategy.execute(query="test query", org_id="org-1")

        # Should stop after 1 hop (is_sufficient=True takes priority)
        assert mock_sufficiency.check_sufficiency.call_count == 1
        assert isinstance(result, StrategyResult)
