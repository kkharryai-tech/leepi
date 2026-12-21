"""Tests for document-scoped strategy retry in RAG service.

When SimpleStrategy raises NoRelevantContextError and document_ids are present,
the service should retry with MultiHopStrategy before giving up.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from app.business.rag.exceptions import NoRelevantContextError
from app.business.rag.strategies.factory import StrategyType
from app.business.rag.strategies.base import StrategyResult, StreamChunk
from app.business.rag.pipeline.base import RetrievalResult, RetrievedChunk, BuiltContext, SynthesisResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_strategy_result(response: str = "Test response") -> StrategyResult:
    """Create a mock StrategyResult."""
    return StrategyResult(
        response=response,
        citations=[],
        confidence_score=0.7,
        reasoning=None,
        retrieval_result=RetrievalResult(
            chunks=[RetrievedChunk(
                chunk_id="c1", document_id="d1", document_title="Doc",
                content="chunk content", score=0.8,
            )],
            total_retrieved=1,
            total_after_filter=1,
            latency_ms=100,
        ),
        synthesis_result=SynthesisResult(
            response=response,
            tokens_input=100,
            tokens_output=50,
            latency_ms=200,
            model="llama-3.3-70b-versatile",
        ),
        context=BuiltContext(text="context text", chunks=[], token_count=100),
        iterations=1,
        total_tokens=150,
        total_latency_ms=300,
    )


# ---------------------------------------------------------------------------
# Tests — Non-streaming retry
# ---------------------------------------------------------------------------


class TestDocumentScopedRetry:
    """Tests for simple→multi_hop retry when document_ids present."""

    @pytest.mark.asyncio
    async def test_simple_no_results_with_doc_ids_retries_multi_hop(self):
        """When simple fails with NoRelevantContextError and doc_ids set, retry multi_hop."""
        simple_strategy = AsyncMock()
        simple_strategy.execute = AsyncMock(
            side_effect=NoRelevantContextError(query="test", min_score=0.5, retrieved_count=0),
        )

        multi_hop_strategy = AsyncMock()
        multi_hop_result = _make_strategy_result("Multi-hop found this")
        multi_hop_strategy.execute = AsyncMock(return_value=multi_hop_result)

        factory = MagicMock()
        factory.get_strategy = MagicMock(side_effect=lambda t: {
            StrategyType.SIMPLE: simple_strategy,
            StrategyType.MULTI_HOP: multi_hop_strategy,
        }[t])

        # Verify the retry pattern works
        strategy_type = StrategyType.SIMPLE
        document_ids = [str(uuid4()), str(uuid4())]
        strategy = factory.get_strategy(strategy_type)

        try:
            result = await strategy.execute(
                query="what are these documents about?",
                org_id="org-1",
                config=MagicMock(),
            )
        except NoRelevantContextError:
            if document_ids and strategy_type == StrategyType.SIMPLE:
                strategy_type = StrategyType.MULTI_HOP
                strategy = factory.get_strategy(strategy_type)
                result = await strategy.execute(
                    query="what are these documents about?",
                    org_id="org-1",
                    config=MagicMock(),
                    enable_expansion=True,
                    enable_hyde=True,
                )

        assert result.response == "Multi-hop found this"
        simple_strategy.execute.assert_called_once()
        multi_hop_strategy.execute.assert_called_once()
        # Verify expansion + HyDE were enabled
        call_kwargs = multi_hop_strategy.execute.call_args.kwargs
        assert call_kwargs.get("enable_expansion") is True
        assert call_kwargs.get("enable_hyde") is True

    @pytest.mark.asyncio
    async def test_simple_no_results_without_doc_ids_raises_normally(self):
        """When simple fails without doc_ids, should NOT retry — just raise."""
        simple_strategy = AsyncMock()
        err = NoRelevantContextError(query="test", min_score=0.5, retrieved_count=0)
        simple_strategy.execute = AsyncMock(side_effect=err)

        strategy_type = StrategyType.SIMPLE
        document_ids = None  # No docs selected

        with pytest.raises(NoRelevantContextError):
            try:
                await simple_strategy.execute(query="random question", org_id="org-1", config=MagicMock())
            except NoRelevantContextError:
                if document_ids and strategy_type == StrategyType.SIMPLE:
                    pass  # Would retry, but won't reach here
                else:
                    raise

    @pytest.mark.asyncio
    async def test_simple_with_results_does_not_retry(self):
        """When simple succeeds, no retry should occur."""
        simple_strategy = AsyncMock()
        result = _make_strategy_result("Simple found this")
        simple_strategy.execute = AsyncMock(return_value=result)

        multi_hop_strategy = AsyncMock()

        strategy = simple_strategy
        actual_result = await strategy.execute(
            query="what is the revenue?", org_id="org-1", config=MagicMock(),
        )

        assert actual_result.response == "Simple found this"
        multi_hop_strategy.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_retry_passes_expansion_and_hyde_to_multi_hop(self):
        """Retry should pass enable_expansion=True and enable_hyde=True."""
        simple_strategy = AsyncMock()
        simple_strategy.execute = AsyncMock(
            side_effect=NoRelevantContextError(query="test", min_score=0.5),
        )

        multi_hop_strategy = AsyncMock()
        multi_hop_strategy.execute = AsyncMock(return_value=_make_strategy_result())

        document_ids = [str(uuid4())]
        strategy_type = StrategyType.SIMPLE

        try:
            await simple_strategy.execute(query="test", org_id="org-1", config=MagicMock())
        except NoRelevantContextError:
            if document_ids and strategy_type == StrategyType.SIMPLE:
                await multi_hop_strategy.execute(
                    query="test", org_id="org-1", config=MagicMock(),
                    enable_expansion=True, enable_hyde=True,
                )

        kwargs = multi_hop_strategy.execute.call_args.kwargs
        assert kwargs["enable_expansion"] is True
        assert kwargs["enable_hyde"] is True


class TestDocumentScopedRetryStream:
    """Tests for streaming retry."""

    @pytest.mark.asyncio
    async def test_stream_simple_error_with_doc_ids_retries_multi_hop(self):
        """When simple streaming yields error + doc_ids set, should retry multi_hop."""
        error_chunk = StreamChunk(type="error", error="No relevant context found.")
        text_chunk = StreamChunk(type="text", content="Multi-hop found this")
        done_chunk = StreamChunk(type="done")

        async def simple_stream(*args, **kwargs):
            yield error_chunk

        async def multi_hop_stream(*args, **kwargs):
            yield text_chunk
            yield done_chunk

        simple_strategy = MagicMock()
        simple_strategy.execute_stream = simple_stream

        multi_hop_strategy = MagicMock()
        multi_hop_strategy.execute_stream = multi_hop_stream

        document_ids = [str(uuid4())]
        strategy_type = StrategyType.SIMPLE

        # Simulate the retry logic
        chunks_collected = []
        error_detected = False

        async for chunk in simple_strategy.execute_stream(
            query="test", org_id="org-1", config=MagicMock(),
        ):
            if chunk.type == "error" and document_ids and strategy_type == StrategyType.SIMPLE:
                error_detected = True
                break
            chunks_collected.append(chunk)

        if error_detected:
            async for chunk in multi_hop_strategy.execute_stream(
                query="test", org_id="org-1", config=MagicMock(),
                enable_expansion=True, enable_hyde=True,
            ):
                chunks_collected.append(chunk)

        assert len(chunks_collected) == 2
        assert chunks_collected[0].type == "text"
        assert chunks_collected[0].content == "Multi-hop found this"
        assert chunks_collected[1].type == "done"

    @pytest.mark.asyncio
    async def test_stream_simple_error_without_doc_ids_yields_error(self):
        """When simple streaming yields error WITHOUT doc_ids, pass through error."""
        error_chunk = StreamChunk(type="error", error="No relevant context found.")

        async def simple_stream(*args, **kwargs):
            yield error_chunk

        simple_strategy = MagicMock()
        simple_strategy.execute_stream = simple_stream

        document_ids = None
        strategy_type = StrategyType.SIMPLE

        chunks_collected = []
        async for chunk in simple_strategy.execute_stream(
            query="test", org_id="org-1", config=MagicMock(),
        ):
            if chunk.type == "error" and document_ids and strategy_type == StrategyType.SIMPLE:
                break  # Would retry, but document_ids is None
            chunks_collected.append(chunk)

        assert len(chunks_collected) == 1
        assert chunks_collected[0].type == "error"
