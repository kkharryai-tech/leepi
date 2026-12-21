"""Tests for AgentRetrieverAdapter — bridges agent layer to RAG pipeline.

Verifies delegation to IRetriever + IContextBuilder, chunk serialization,
and error wrapping.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from types import SimpleNamespace

from app.features.agents.adapters.rag_adapter import AgentRetrieverAdapter
from app.features.agents.exceptions import AgentExecutionError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_retriever():
    """Mock RAG pipeline Retriever (IRetriever protocol)."""
    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=SimpleNamespace(
        chunks=[
            SimpleNamespace(
                chunk_id="chunk-1",
                document_id="doc-1",
                document_title="Test Doc",
                content="Test content about medications",
                score=0.92,
                page_number=1,
                chunk_index=0,
                metadata={"entities": ["MEDICATION:Amoxicillin"]},
            ),
        ],
        total_retrieved=10,
        total_after_filter=1,
        reranked=True,
        latency_ms=120,
        min_score=0.92,
        max_score=0.92,
        avg_score=0.92,
    ))
    return retriever


@pytest.fixture
def mock_context_builder():
    """Mock RAG pipeline ContextBuilder (IContextBuilder protocol)."""
    builder = MagicMock()
    builder.build_context = MagicMock(return_value=SimpleNamespace(
        text="[Test Doc] Test content about medications",
        chunks=[
            SimpleNamespace(
                chunk_id="chunk-1",
                document_id="doc-1",
                document_title="Test Doc",
                content="Test content about medications",
                score=0.92,
                page_number=1,
                chunk_index=0,
                metadata={"entities": ["MEDICATION:Amoxicillin"]},
            ),
        ],
        token_count=80,
        truncated=False,
    ))
    return builder


@pytest.fixture
def adapter(mock_retriever, mock_context_builder):
    """AgentRetrieverAdapter wired with mocks."""
    return AgentRetrieverAdapter(
        retriever=mock_retriever,
        context_builder=mock_context_builder,
    )


# ---------------------------------------------------------------------------
# Delegation tests
# ---------------------------------------------------------------------------

class TestDelegation:
    """Verify adapter delegates to RAG pipeline correctly."""

    @pytest.mark.asyncio
    async def test_adapter_calls_retriever_retrieve(
        self, adapter, mock_retriever
    ):
        """Must call IRetriever.retrieve() with correct args."""
        await adapter.retrieve_context(
            query="medications",
            org_id="org-1",
            document_ids=["doc-1"],
            top_k=15,
            rerank=True,
            min_score=0.5,
        )

        mock_retriever.retrieve.assert_awaited_once()
        call_kwargs = mock_retriever.retrieve.call_args.kwargs
        assert call_kwargs["query"] == "medications"
        assert call_kwargs["org_id"] == "org-1"
        assert call_kwargs["document_ids"] == ["doc-1"]

    @pytest.mark.asyncio
    async def test_adapter_calls_context_builder(
        self, adapter, mock_context_builder
    ):
        """Must call IContextBuilder.build_context() after retrieval."""
        await adapter.retrieve_context(
            query="medications",
            org_id="org-1",
            max_context_tokens=4000,
        )

        mock_context_builder.build_context.assert_called_once()
        call_kwargs = mock_context_builder.build_context.call_args.kwargs
        assert call_kwargs["max_tokens"] == 4000
        assert call_kwargs["include_metadata"] is True


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------

class TestSerialization:
    """Verify chunks are serialized to JSON-safe dicts."""

    @pytest.mark.asyncio
    async def test_adapter_returns_dict_with_text(self, adapter):
        """Result must have text key."""
        result = await adapter.retrieve_context("query", "org-1")
        assert isinstance(result["text"], str)
        assert len(result["text"]) > 0

    @pytest.mark.asyncio
    async def test_adapter_returns_chunks_as_dicts(self, adapter):
        """Chunks must be plain dicts, not dataclass objects."""
        result = await adapter.retrieve_context("query", "org-1")
        for chunk in result["chunks"]:
            assert isinstance(chunk, dict)
            assert "chunk_id" in chunk
            assert "content" in chunk
            assert "score" in chunk

    @pytest.mark.asyncio
    async def test_adapter_returns_retrieval_stats(self, adapter):
        """Result must include retrieval_stats."""
        result = await adapter.retrieve_context("query", "org-1")
        stats = result["retrieval_stats"]
        assert "total_retrieved" in stats
        assert "reranked" in stats
        assert "latency_ms" in stats

    @pytest.mark.asyncio
    async def test_adapter_returns_token_count(self, adapter):
        """Result must include token_count."""
        result = await adapter.retrieve_context("query", "org-1")
        assert isinstance(result["token_count"], int)
        assert result["token_count"] > 0


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:
    """Verify errors are wrapped in AgentExecutionError."""

    @pytest.mark.asyncio
    async def test_adapter_wraps_retrieval_error(
        self, adapter, mock_retriever
    ):
        """Retrieval failure should raise AgentExecutionError."""
        mock_retriever.retrieve.side_effect = Exception("Qdrant connection failed")

        with pytest.raises(AgentExecutionError, match="RAG retrieval failed"):
            await adapter.retrieve_context("query", "org-1")

    @pytest.mark.asyncio
    async def test_adapter_wraps_context_builder_error(
        self, adapter, mock_context_builder
    ):
        """Context building failure should raise AgentExecutionError."""
        mock_context_builder.build_context.side_effect = Exception("Token counting failed")

        with pytest.raises(AgentExecutionError, match="RAG retrieval failed"):
            await adapter.retrieve_context("query", "org-1")
