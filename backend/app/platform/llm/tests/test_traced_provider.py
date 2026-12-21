"""Tests for TracedLLMProvider — error handling behavior.

Verifies that non-transient errors (400) are re-raised instead of
being retried, while transient errors still fall back to unwrapped calls.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.platform.exceptions import ExternalServiceError


@pytest.fixture
def mock_inner_provider():
    """Mock inner LLM provider."""
    provider = AsyncMock()
    provider.model_name = "text-embedding-3-large"
    return provider


@pytest.fixture
def traced_provider(mock_inner_provider):
    """TracedLLMProvider wrapping mock inner provider."""
    from app.platform.llm.traced_provider import TracedLLMProvider
    return TracedLLMProvider(mock_inner_provider, trace_name="test")


class TestEmbeddingErrorHandling:
    """Tests for get_embeddings() error propagation."""

    @pytest.mark.asyncio
    async def test_400_error_is_reraised_not_retried(
        self, traced_provider, mock_inner_provider
    ):
        """400 errors should propagate up, not trigger a retry."""
        error = ExternalServiceError("OpenAI", "API error: 400")
        mock_inner_provider.get_embeddings = AsyncMock(side_effect=error)

        mock_settings = MagicMock()
        mock_settings.langfuse_enabled = True

        with patch("app.platform.config.get_settings", return_value=mock_settings):
            # Mock langfuse decorators to simulate tracing enabled
            mock_observe = MagicMock()
            mock_observe.return_value = lambda fn: fn  # passthrough decorator
            mock_context = MagicMock()

            with patch.dict("sys.modules", {
                "langfuse": MagicMock(),
                "langfuse.decorators": MagicMock(
                    observe=mock_observe,
                    langfuse_context=mock_context,
                ),
            }):
                with pytest.raises(ExternalServiceError, match="API error: 400"):
                    await traced_provider.get_embeddings(["test"])

        # Should only be called once (in the traced path), NOT twice
        assert mock_inner_provider.get_embeddings.call_count == 1

    @pytest.mark.asyncio
    async def test_langfuse_disabled_passes_through(
        self, traced_provider, mock_inner_provider
    ):
        """With Langfuse disabled, calls pass through directly."""
        mock_inner_provider.get_embeddings = AsyncMock(
            return_value=[[0.1, 0.2, 0.3]]
        )

        mock_settings = MagicMock()
        mock_settings.langfuse_enabled = False

        with patch("app.platform.config.get_settings", return_value=mock_settings):
            result = await traced_provider.get_embeddings(["test"])

        assert result == [[0.1, 0.2, 0.3]]
        mock_inner_provider.get_embeddings.assert_called_once()

    @pytest.mark.asyncio
    async def test_langfuse_disabled_400_propagates(
        self, traced_provider, mock_inner_provider
    ):
        """400 errors propagate even when Langfuse is disabled."""
        error = ExternalServiceError("OpenAI", "API error: 400")
        mock_inner_provider.get_embeddings = AsyncMock(side_effect=error)

        mock_settings = MagicMock()
        mock_settings.langfuse_enabled = False

        with patch("app.platform.config.get_settings", return_value=mock_settings):
            with pytest.raises(ExternalServiceError, match="API error: 400"):
                await traced_provider.get_embeddings(["test"])
