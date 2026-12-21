"""Tests verifying query_stream() uses the rewritten query for retrieval.

Bug: query_stream() computed effective_query via QueryRewriter but then
passed request.query (original) to strategy.execute_stream(). This meant
WebSocket follow-up queries like "Tell me more" hit Qdrant verbatim
instead of as "Tell me more about the nutritional profile of…".
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.business.rag.strategies import StrategyType


def _make_stream_chunk(chunk_type: str, **kwargs):
    """Build a mock StreamChunk."""
    chunk = MagicMock()
    chunk.type = chunk_type
    chunk.content = kwargs.get("content")
    chunk.citation = kwargs.get("citation")
    chunk.metadata = kwargs.get("metadata")
    return chunk


@pytest.fixture
def mock_config():
    cfg = MagicMock()
    cfg.max_context_tokens = 4096
    cfg.hallucination_check_enabled = False
    cfg.relevance_check_enabled = False
    cfg.toxicity_check_enabled = False
    return cfg


@pytest.fixture
def mock_strategy():
    """Strategy that records the query kwarg and yields text+done."""

    class _CapturingStrategy:
        def __init__(self):
            self.captured_queries = []

        async def execute_stream(self, **kwargs):
            self.captured_queries.append(kwargs.get("query"))
            yield _make_stream_chunk("text", content="answer")
            yield _make_stream_chunk("done", metadata={"tokens_generated": 10})

    return _CapturingStrategy()


@pytest.fixture
def rag_service(mock_config, mock_strategy):
    """Build a RAGService with all required internals mocked."""
    from app.business.rag.service import RAGService

    service = RAGService.__new__(RAGService)
    service._db = AsyncMock()
    service._llm_provider = MagicMock(model_name="llama-3.3-70b-versatile")
    service._fast_llm_provider = None
    service._enable_auto_optimize = False
    service._query_router = None
    service._query_rewriter = None
    service._query_spell_corrector = None
    service._semantic_cache = None
    service._prompt_guard = None
    service._guardrails = None
    service._feedback_repo = None
    service._event_bus = MagicMock()
    service._event_bus.publish_async = AsyncMock()
    service._strategy_factory = None
    service._query_repo = AsyncMock()
    service._query_repo.create = AsyncMock(return_value=MagicMock(id="query-1"))
    service._query_repo.update = AsyncMock()

    # Mock internal methods that do DB/config lookups
    service._get_config = AsyncMock(return_value=mock_config)
    service._track_query = AsyncMock(return_value=MagicMock(id="query-1"))

    # Mock _get_strategy_factory to return factory wrapping our capturing strategy
    factory = MagicMock()
    factory.get_strategy.return_value = mock_strategy
    service._get_strategy_factory = AsyncMock(return_value=factory)

    return service


@pytest.fixture
def rag_request():
    req = MagicMock()
    req.query = "Tell me more"
    req.strategy = MagicMock(value="simple")
    req.chat_history = [
        {"role": "user", "content": "What is the Spirulina Moringa Bar?"},
        {"role": "assistant", "content": "It is a nutrient-dense snack bar..."},
    ]
    req.template_id = None
    req.document_ids = None
    req.collection_ids = None
    req.model = None
    req.include_reasoning = False
    req.session_id = "sess-1"
    req.top_k = 5
    req.rerank = True
    req.min_relevance_score = 0.3
    req.temperature = 0.7
    req.max_tokens = 1024
    req.include_citations = True
    return req


class TestQueryStreamUsesRewrittenQuery:
    """Verify that query_stream passes effective_query, not request.query."""

    @pytest.mark.asyncio
    async def test_rewritten_query_passed_to_strategy(self, rag_service, rag_request, mock_strategy):
        """When rewriter rewrites 'Tell me more' → expanded query, strategy gets the expanded form."""
        mock_rewriter = AsyncMock()
        mock_rewriter.rewrite = AsyncMock(
            return_value="Tell me more about the nutritional profile of the Spirulina Moringa Jaggery Bar"
        )
        rag_service._query_rewriter = mock_rewriter

        chunks = []
        async for chunk in rag_service.query_stream(rag_request, "org-1", "user-1"):
            chunks.append(chunk)

        # The rewriter was called with the original query + chat history
        mock_rewriter.rewrite.assert_called_once_with(
            query="Tell me more",
            chat_history=rag_request.chat_history,
        )

        # The strategy received the REWRITTEN query, not the original
        assert len(mock_strategy.captured_queries) == 1
        assert mock_strategy.captured_queries[0] == (
            "Tell me more about the nutritional profile of the Spirulina Moringa Jaggery Bar"
        )

    @pytest.mark.asyncio
    async def test_no_rewriter_passes_original_query(self, rag_service, rag_request, mock_strategy):
        """When no rewriter configured, strategy receives the original query."""
        rag_service._query_rewriter = None

        async for _ in rag_service.query_stream(rag_request, "org-1", "user-1"):
            pass

        assert len(mock_strategy.captured_queries) == 1
        assert mock_strategy.captured_queries[0] == "Tell me more"

    @pytest.mark.asyncio
    async def test_spell_correction_plus_rewrite_both_applied(self, rag_service, rag_request, mock_strategy):
        """Spell correction runs first, then rewriter — final result goes to strategy."""
        rag_request.query = "tel me mor"

        mock_spell = MagicMock()
        mock_spell.correct_with_metadata.return_value = {
            "corrected": "tell me more",
            "corrections": [("tel", "tell"), ("mor", "more")],
        }
        rag_service._query_spell_corrector = mock_spell

        mock_rewriter = AsyncMock()
        mock_rewriter.rewrite = AsyncMock(
            return_value="Tell me more about the nutritional bar composition"
        )
        rag_service._query_rewriter = mock_rewriter

        async for _ in rag_service.query_stream(rag_request, "org-1", "user-1"):
            pass

        # Spell corrector called with original misspelled query
        mock_spell.correct_with_metadata.assert_called_once_with("tel me mor")

        # Rewriter called with spell-corrected version
        mock_rewriter.rewrite.assert_called_once_with(
            query="tell me more",
            chat_history=rag_request.chat_history,
        )

        # Strategy gets the fully processed query
        assert mock_strategy.captured_queries[0] == "Tell me more about the nutritional bar composition"
