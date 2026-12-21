"""Tests for A7 Retriever Agent — RAG pipeline integration.

Tests single-query retrieval, multi-query with asyncio.gather, deduplication,
graceful degradation on failure, config overrides, and scope handling.
"""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock

from app.features.agents.core.retriever import RetrieverAgent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_agent_retriever():
    """Mock IAgentRetriever returning realistic context."""
    retriever = AsyncMock()
    retriever.retrieve_context = AsyncMock(return_value={
        "text": "[Patient Record] Jane Doe diagnosed with J20.9 Acute bronchitis",
        "chunks": [
            {
                "chunk_id": "chunk-1",
                "document_id": "doc-1",
                "document_title": "Patient Record",
                "content": "Jane Doe diagnosed with J20.9 Acute bronchitis",
                "score": 0.92,
                "page_number": 1,
                "chunk_index": 0,
                "metadata": {"entities": ["PERSON:Jane Doe"]},
            },
            {
                "chunk_id": "chunk-2",
                "document_id": "doc-1",
                "document_title": "Patient Record",
                "content": "Prescribed Amoxicillin 500mg TID",
                "score": 0.85,
                "page_number": 2,
                "chunk_index": 3,
                "metadata": {"entities": ["MEDICATION:Amoxicillin"]},
            },
        ],
        "token_count": 150,
        "truncated": False,
        "retrieval_stats": {
            "total_retrieved": 10,
            "total_after_filter": 2,
            "reranked": True,
            "latency_ms": 120,
        },
    })
    return retriever


@pytest.fixture
def mock_llm():
    """Mock LLM (passed to BaseAgent but not used by RetrieverAgent)."""
    provider = AsyncMock()
    provider.generate = AsyncMock(return_value=MagicMock(content="unused"))
    return provider


@pytest.fixture
def mock_circuit_breaker():
    """Mock circuit breaker."""
    cb = MagicMock()
    cb.is_open = False
    cb.should_allow_request = MagicMock(return_value=True)
    cb.record_success = MagicMock()
    cb.record_failure = MagicMock()
    return cb


@pytest.fixture
def retriever_agent(mock_agent_retriever, mock_llm, mock_circuit_breaker):
    """A7 RetrieverAgent with mocks."""
    return RetrieverAgent(
        agent_retriever=mock_agent_retriever,
        llm_provider=mock_llm,
        circuit_breaker=mock_circuit_breaker,
    )


@pytest.fixture
def base_state():
    """Typical workflow state for retriever."""
    return {
        "query": "Summarize patient record",
        "document_ids": ["doc-1"],
    }


@pytest.fixture
def org_id():
    return "org-test-123"


# ---------------------------------------------------------------------------
# Single query retrieval
# ---------------------------------------------------------------------------

class TestSingleQueryRetrieval:
    """Verify single-query retrieval from state.query."""

    @pytest.mark.asyncio
    async def test_retriever_uses_state_query_when_no_explicit_queries(
        self, retriever_agent, mock_agent_retriever, base_state, org_id
    ):
        """When no explicit queries in config, use state.query."""
        config = {}
        await retriever_agent.execute(config, base_state, org_id)

        mock_agent_retriever.retrieve_context.assert_awaited_once()
        call_kwargs = mock_agent_retriever.retrieve_context.call_args.kwargs
        assert call_kwargs["query"] == "Summarize patient record"

    @pytest.mark.asyncio
    async def test_retriever_returns_rag_context_in_result(
        self, retriever_agent, base_state, org_id
    ):
        """Result must contain _rag_context key."""
        result = await retriever_agent.execute({}, base_state, org_id)

        assert "_rag_context" in result
        ctx = result["_rag_context"]
        assert "text" in ctx
        assert "chunks" in ctx
        assert "token_count" in ctx

    @pytest.mark.asyncio
    async def test_retriever_passes_document_ids_from_state(
        self, retriever_agent, mock_agent_retriever, base_state, org_id
    ):
        """document_ids from state should scope the search."""
        await retriever_agent.execute({}, base_state, org_id)

        call_kwargs = mock_agent_retriever.retrieve_context.call_args.kwargs
        assert call_kwargs["document_ids"] == ["doc-1"]


# ---------------------------------------------------------------------------
# Multi-query retrieval
# ---------------------------------------------------------------------------

class TestMultiQueryRetrieval:
    """Verify multi-query concurrent retrieval + merge."""

    @pytest.mark.asyncio
    async def test_multi_query_calls_retrieve_for_each_query(
        self, retriever_agent, mock_agent_retriever, base_state, org_id
    ):
        """Multiple queries should trigger concurrent retrieval."""
        config = {"queries": ["medications", "diagnoses"]}
        await retriever_agent.execute(config, base_state, org_id)

        assert mock_agent_retriever.retrieve_context.await_count == 2

    @pytest.mark.asyncio
    async def test_multi_query_deduplicates_by_chunk_id(
        self, retriever_agent, mock_agent_retriever, base_state, org_id
    ):
        """Duplicate chunks (same chunk_id) should be deduplicated, keeping highest score."""
        # Return overlapping chunks from two queries
        result1 = {
            "text": "chunk text 1",
            "chunks": [
                {"chunk_id": "shared-1", "content": "shared", "score": 0.8, "metadata": {}},
                {"chunk_id": "unique-1", "content": "unique1", "score": 0.7, "metadata": {}},
            ],
            "token_count": 50,
            "truncated": False,
            "retrieval_stats": {"total_retrieved": 5, "total_after_filter": 2, "latency_ms": 50},
        }
        result2 = {
            "text": "chunk text 2",
            "chunks": [
                {"chunk_id": "shared-1", "content": "shared", "score": 0.9, "metadata": {}},
                {"chunk_id": "unique-2", "content": "unique2", "score": 0.6, "metadata": {}},
            ],
            "token_count": 50,
            "truncated": False,
            "retrieval_stats": {"total_retrieved": 5, "total_after_filter": 2, "latency_ms": 60},
        }
        mock_agent_retriever.retrieve_context = AsyncMock(side_effect=[result1, result2])

        config = {"queries": ["query1", "query2"]}
        result = await retriever_agent.execute(config, base_state, org_id)

        chunks = result["_rag_context"]["chunks"]
        chunk_ids = [c["chunk_id"] for c in chunks]
        # shared-1 should appear once (deduped), with score 0.9 (highest)
        assert chunk_ids.count("shared-1") == 1
        shared = next(c for c in chunks if c["chunk_id"] == "shared-1")
        assert shared["score"] == 0.9

    @pytest.mark.asyncio
    async def test_multi_query_records_queries_used(
        self, retriever_agent, base_state, org_id
    ):
        """Result should include the queries that were used."""
        config = {"queries": ["medications", "diagnoses"]}
        result = await retriever_agent.execute(config, base_state, org_id)

        assert result["_rag_context"]["queries_used"] == ["medications", "diagnoses"]


# ---------------------------------------------------------------------------
# Config overrides
# ---------------------------------------------------------------------------

class TestConfigOverrides:
    """Verify step-level config overrides are passed to retriever."""

    @pytest.mark.asyncio
    async def test_config_top_k_override(
        self, retriever_agent, mock_agent_retriever, base_state, org_id
    ):
        """top_k from config should override default."""
        config = {"top_k": 25}
        await retriever_agent.execute(config, base_state, org_id)

        call_kwargs = mock_agent_retriever.retrieve_context.call_args.kwargs
        assert call_kwargs["top_k"] == 25

    @pytest.mark.asyncio
    async def test_config_min_score_override(
        self, retriever_agent, mock_agent_retriever, base_state, org_id
    ):
        """min_score from config should override default."""
        config = {"min_score": 0.7}
        await retriever_agent.execute(config, base_state, org_id)

        call_kwargs = mock_agent_retriever.retrieve_context.call_args.kwargs
        assert call_kwargs["min_score"] == 0.7

    @pytest.mark.asyncio
    async def test_config_rerank_false(
        self, retriever_agent, mock_agent_retriever, base_state, org_id
    ):
        """rerank=false in config should disable reranking."""
        config = {"rerank": False}
        await retriever_agent.execute(config, base_state, org_id)

        call_kwargs = mock_agent_retriever.retrieve_context.call_args.kwargs
        assert call_kwargs["rerank"] is False

    @pytest.mark.asyncio
    async def test_config_scope_org_wide_passes_no_doc_ids(
        self, retriever_agent, mock_agent_retriever, base_state, org_id
    ):
        """scope=org_wide should pass document_ids=None."""
        config = {"scope": "org_wide"}
        await retriever_agent.execute(config, base_state, org_id)

        call_kwargs = mock_agent_retriever.retrieve_context.call_args.kwargs
        assert call_kwargs["document_ids"] is None


# ---------------------------------------------------------------------------
# Graceful degradation
# ---------------------------------------------------------------------------

class TestGracefulDegradation:
    """Verify retriever doesn't crash the workflow on failure."""

    @pytest.mark.asyncio
    async def test_retriever_returns_empty_context_on_failure(
        self, retriever_agent, mock_agent_retriever, mock_circuit_breaker,
        base_state, org_id
    ):
        """Retrieval failure should return empty context, not raise."""
        mock_agent_retriever.retrieve_context.side_effect = Exception("Qdrant down")

        result = await retriever_agent.execute({}, base_state, org_id)

        assert result["_rag_context"]["text"] == ""
        assert result["_rag_context"]["chunks"] == []
        mock_circuit_breaker.record_failure.assert_called_once()

    @pytest.mark.asyncio
    async def test_retriever_returns_empty_context_with_no_queries(
        self, retriever_agent, base_state, org_id
    ):
        """Empty query should return empty context gracefully."""
        state = {"query": "", "document_ids": ["doc-1"]}
        result = await retriever_agent.execute({}, state, org_id)

        assert result["_rag_context"]["text"] == ""

    @pytest.mark.asyncio
    async def test_multi_query_partial_failure_returns_successful_results(
        self, retriever_agent, mock_agent_retriever, base_state, org_id
    ):
        """One query failing shouldn't discard results from successful queries."""
        good_result = {
            "text": "good result",
            "chunks": [{"chunk_id": "c1", "content": "good", "score": 0.9, "metadata": {}}],
            "token_count": 20,
            "truncated": False,
            "retrieval_stats": {"total_retrieved": 5, "total_after_filter": 1, "latency_ms": 50},
        }
        mock_agent_retriever.retrieve_context = AsyncMock(
            side_effect=[good_result, Exception("partial failure")]
        )

        config = {"queries": ["good_query", "bad_query"]}
        result = await retriever_agent.execute(config, base_state, org_id)

        # Should still have chunks from the successful query
        assert len(result["_rag_context"]["chunks"]) >= 1


# ---------------------------------------------------------------------------
# Agent properties
# ---------------------------------------------------------------------------

class TestAgentProperties:
    """Verify agent metadata."""

    def test_retriever_agent_name(self, retriever_agent):
        assert retriever_agent.name == "retriever"

    def test_retriever_has_no_required_config_keys(self, retriever_agent):
        assert retriever_agent.REQUIRED_CONFIG_KEYS == []
