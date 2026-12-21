"""Tests for LLMEmbeddingAdapter.

Verifies the adapter bridges ILLMProvider.get_embeddings() to
the embed_batch() interface expected by EmbeddingMatcher.
"""

import pytest
from unittest.mock import AsyncMock


@pytest.fixture
def mock_provider():
    """Mock LLM provider with get_embeddings."""
    provider = AsyncMock()
    provider.get_embeddings = AsyncMock(
        return_value=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    )
    return provider


@pytest.fixture
def adapter(mock_provider):
    """LLMEmbeddingAdapter wrapping mock provider."""
    from app.features.knowledge_graph.resolution.embedding_adapter import (
        LLMEmbeddingAdapter,
    )

    return LLMEmbeddingAdapter(mock_provider)


class TestLLMEmbeddingAdapter:
    """Tests for LLMEmbeddingAdapter."""

    @pytest.mark.asyncio
    async def test_embed_batch_delegates_to_provider(
        self, adapter, mock_provider
    ):
        """embed_batch calls provider.get_embeddings with same texts."""
        texts = ["hello", "world"]
        await adapter.embed_batch(texts)
        mock_provider.get_embeddings.assert_called_once_with(texts)

    @pytest.mark.asyncio
    async def test_embed_batch_returns_provider_result(
        self, adapter, mock_provider
    ):
        """embed_batch returns the provider's embedding vectors."""
        mock_provider.get_embeddings.return_value = [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
        result = await adapter.embed_batch(["a", "b"])
        assert result == [[1.0, 2.0], [3.0, 4.0]]

    @pytest.mark.asyncio
    async def test_embed_single_text(self, adapter, mock_provider):
        """embed() wraps single text in list, returns first element."""
        mock_provider.get_embeddings.return_value = [[0.5, 0.6, 0.7]]
        result = await adapter.embed("hello")
        mock_provider.get_embeddings.assert_called_once_with(["hello"])
        assert result == [0.5, 0.6, 0.7]

    def test_embedding_dimension_returns_1536(self, adapter):
        """embedding_dimension property returns 1536."""
        assert adapter.embedding_dimension == 1536


class TestBatchChunking:
    """Tests for embed_batch() batch size limiting."""

    @pytest.mark.asyncio
    async def test_embed_batch_chunks_large_inputs(self, mock_provider):
        """embed_batch splits >500 texts into multiple provider calls."""
        from app.features.knowledge_graph.resolution.embedding_adapter import (
            LLMEmbeddingAdapter,
        )

        # Provider returns correct-sized result for each call
        async def mock_get_embeddings(texts):
            return [[0.1, 0.2]] * len(texts)

        mock_provider.get_embeddings = AsyncMock(side_effect=mock_get_embeddings)
        adapter = LLMEmbeddingAdapter(mock_provider)

        texts = [f"text_{i}" for i in range(1200)]
        result = await adapter.embed_batch(texts)

        # Should make 3 calls: 500 + 500 + 200
        assert mock_provider.get_embeddings.call_count == 3
        assert len(result) == 1200

    @pytest.mark.asyncio
    async def test_embed_batch_filters_none_and_empty(self, mock_provider):
        """embed_batch filters out None and empty string inputs."""
        from app.features.knowledge_graph.resolution.embedding_adapter import (
            LLMEmbeddingAdapter,
        )

        async def mock_get_embeddings(texts):
            return [[0.1, 0.2]] * len(texts)

        mock_provider.get_embeddings = AsyncMock(side_effect=mock_get_embeddings)
        adapter = LLMEmbeddingAdapter(mock_provider)

        texts = ["hello", None, "", "world", None]
        result = await adapter.embed_batch(texts)

        # Should only send valid texts to provider
        call_args = mock_provider.get_embeddings.call_args[0][0]
        assert None not in call_args
        assert "" not in call_args
        # Result should maintain original positions with zero vectors for filtered
        assert len(result) == 5

    @pytest.mark.asyncio
    async def test_embed_batch_small_input_single_call(self, mock_provider):
        """embed_batch with <=500 texts makes exactly one call."""
        from app.features.knowledge_graph.resolution.embedding_adapter import (
            LLMEmbeddingAdapter,
        )

        async def mock_get_embeddings(texts):
            return [[0.1, 0.2]] * len(texts)

        mock_provider.get_embeddings = AsyncMock(side_effect=mock_get_embeddings)
        adapter = LLMEmbeddingAdapter(mock_provider)

        texts = [f"text_{i}" for i in range(100)]
        result = await adapter.embed_batch(texts)

        assert mock_provider.get_embeddings.call_count == 1
        assert len(result) == 100
