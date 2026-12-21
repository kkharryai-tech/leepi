"""Tests for QueryOptimizer and QueryRewriter reading config from settings.

Round 2: Validates that expansion/HyDE LLM call params and rewriter
config are accepted via constructor args and used in LLM calls.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

PATCH_GET_SETTINGS = "app.platform.config.get_settings"


def make_mock_settings(**overrides):
    """Create mock settings with defaults + overrides."""
    defaults = {
        "rag_query_expansion_count": 2,
        "rag_query_expansion_max_tokens": 150,
        "rag_query_expansion_temperature": 0.7,
        "rag_hyde_max_tokens": 150,
        "rag_hyde_temperature": 0.3,
        "rag_rewriter_max_length": 500,
        "rag_rewriter_max_turns": 3,
        "rag_rewriter_max_tokens": 150,
    }
    defaults.update(overrides)
    mock = MagicMock()
    for k, v in defaults.items():
        setattr(mock, k, v)
    return mock


class TestQueryOptimizerConstructorArgs:
    """Verify QueryOptimizer accepts and stores LLM call params."""

    def test_expansion_max_tokens_stored(self):
        """QueryOptimizer stores expansion_max_tokens from constructor."""
        from app.business.rag.optimization.query_optimizer import QueryOptimizer
        opt = QueryOptimizer(
            llm_provider=AsyncMock(),
            expansion_max_tokens=250,
        )
        assert opt._expansion_max_tokens == 250

    def test_expansion_temperature_stored(self):
        """QueryOptimizer stores expansion_temperature from constructor."""
        from app.business.rag.optimization.query_optimizer import QueryOptimizer
        opt = QueryOptimizer(
            llm_provider=AsyncMock(),
            expansion_temperature=0.9,
        )
        assert opt._expansion_temperature == 0.9

    def test_hyde_max_tokens_stored(self):
        """QueryOptimizer stores hyde_max_tokens from constructor."""
        from app.business.rag.optimization.query_optimizer import QueryOptimizer
        opt = QueryOptimizer(
            llm_provider=AsyncMock(),
            hyde_max_tokens=200,
        )
        assert opt._hyde_max_tokens == 200

    def test_hyde_temperature_stored(self):
        """QueryOptimizer stores hyde_temperature from constructor."""
        from app.business.rag.optimization.query_optimizer import QueryOptimizer
        opt = QueryOptimizer(
            llm_provider=AsyncMock(),
            hyde_temperature=0.5,
        )
        assert opt._hyde_temperature == 0.5

    @pytest.mark.asyncio
    async def test_expand_query_uses_stored_params(self):
        """expand_query passes stored max_tokens and temperature to LLM."""
        from app.business.rag.optimization.query_optimizer import QueryOptimizer

        mock_llm = AsyncMock()
        mock_response = MagicMock()
        mock_response.content = "variation 1\nvariation 2"
        mock_llm.generate = AsyncMock(return_value=mock_response)

        opt = QueryOptimizer(
            llm_provider=mock_llm,
            expansion_max_tokens=250,
            expansion_temperature=0.9,
        )

        await opt.expand_query("test query")

        call_kwargs = mock_llm.generate.call_args.kwargs
        assert call_kwargs["max_tokens"] == 250
        assert call_kwargs["temperature"] == 0.9

    @pytest.mark.asyncio
    async def test_generate_hyde_uses_stored_params(self):
        """generate_hyde passes stored max_tokens and temperature to LLM."""
        from app.business.rag.optimization.query_optimizer import QueryOptimizer

        mock_llm = AsyncMock()
        mock_response = MagicMock()
        mock_response.content = "hypothetical answer"
        mock_llm.generate = AsyncMock(return_value=mock_response)

        opt = QueryOptimizer(
            llm_provider=mock_llm,
            hyde_max_tokens=200,
            hyde_temperature=0.5,
        )

        await opt.generate_hyde("test query")

        call_kwargs = mock_llm.generate.call_args.kwargs
        assert call_kwargs["max_tokens"] == 200
        assert call_kwargs["temperature"] == 0.5


class TestQueryRewriterConstructorArgs:
    """Verify QueryRewriter accepts and stores config params."""

    def test_max_rewrite_length_stored(self):
        """QueryRewriter stores max_rewrite_length from constructor."""
        from app.business.rag.optimization.query_rewriter import QueryRewriter
        rw = QueryRewriter(
            llm_provider=AsyncMock(),
            max_rewrite_length=1000,
        )
        assert rw._max_rewrite_length == 1000

    def test_max_turns_stored(self):
        """QueryRewriter stores max_turns from constructor."""
        from app.business.rag.optimization.query_rewriter import QueryRewriter
        rw = QueryRewriter(
            llm_provider=AsyncMock(),
            max_turns=5,
        )
        assert rw._max_turns == 5

    def test_rewrite_max_tokens_stored(self):
        """QueryRewriter stores rewrite_max_tokens from constructor."""
        from app.business.rag.optimization.query_rewriter import QueryRewriter
        rw = QueryRewriter(
            llm_provider=AsyncMock(),
            rewrite_max_tokens=200,
        )
        assert rw._rewrite_max_tokens == 200

    @pytest.mark.asyncio
    async def test_rewrite_uses_stored_max_tokens(self):
        """rewrite passes stored max_tokens to LLM call."""
        from app.business.rag.optimization.query_rewriter import QueryRewriter

        mock_llm = AsyncMock()
        mock_response = MagicMock()
        mock_response.content = "rewritten query"
        mock_llm.generate = AsyncMock(return_value=mock_response)

        rw = QueryRewriter(
            llm_provider=mock_llm,
            rewrite_max_tokens=200,
        )

        history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        await rw.rewrite("tell me more", history)

        call_kwargs = mock_llm.generate.call_args.kwargs
        assert call_kwargs["max_tokens"] == 200

    @pytest.mark.asyncio
    async def test_rewrite_uses_stored_max_turns(self):
        """rewrite passes stored max_turns to _format_history."""
        from app.business.rag.optimization.query_rewriter import QueryRewriter

        mock_llm = AsyncMock()
        mock_response = MagicMock()
        mock_response.content = "rewritten"
        mock_llm.generate = AsyncMock(return_value=mock_response)

        rw = QueryRewriter(
            llm_provider=mock_llm,
            max_turns=1,
        )

        # Provide 3 turns of history but max_turns=1 should only use last turn
        history = [
            {"role": "user", "content": "msg1"},
            {"role": "assistant", "content": "reply1"},
            {"role": "user", "content": "msg2"},
            {"role": "assistant", "content": "reply2"},
            {"role": "user", "content": "msg3"},
            {"role": "assistant", "content": "reply3"},
        ]
        await rw.rewrite("follow up", history)

        # Check that formatted history only contains last 1 turn (2 messages)
        call_args = mock_llm.generate.call_args
        prompt_content = call_args.kwargs["messages"][0].content
        # With max_turns=1, only the last 2 messages should appear
        assert "msg3" in prompt_content
        assert "reply3" in prompt_content
        assert "msg1" not in prompt_content

    def test_validate_rewrite_uses_stored_max_length(self):
        """_validate_rewrite uses stored max_rewrite_length, not module constant."""
        from app.business.rag.optimization.query_rewriter import QueryRewriter

        rw = QueryRewriter(
            llm_provider=AsyncMock(),
            max_rewrite_length=20,
        )

        # Rewrite exceeding 20 chars should fall back to original
        result = rw._validate_rewrite("original", "this is a very long rewrite that exceeds limit")
        assert result == "original"


class TestDependenciesWiring:
    """Verify dependencies.py passes settings to constructors."""

    @pytest.mark.asyncio
    async def test_get_query_optimizer_passes_expansion_params(self):
        """get_query_optimizer reads expansion params from settings."""
        mock_settings = make_mock_settings(
            rag_query_expansion_max_tokens=250,
            rag_query_expansion_temperature=0.9,
            rag_hyde_max_tokens=200,
            rag_hyde_temperature=0.5,
        )
        with patch(PATCH_GET_SETTINGS, return_value=mock_settings):
            from app.business.rag.dependencies import get_query_optimizer
            opt = await get_query_optimizer(llm_provider=AsyncMock())
            assert opt._expansion_max_tokens == 250
            assert opt._expansion_temperature == 0.9
            assert opt._hyde_max_tokens == 200
            assert opt._hyde_temperature == 0.5

    @pytest.mark.asyncio
    async def test_get_query_rewriter_passes_params(self):
        """get_query_rewriter reads rewriter params from settings."""
        mock_settings = make_mock_settings(
            rag_rewriter_max_length=1000,
            rag_rewriter_max_turns=5,
            rag_rewriter_max_tokens=200,
        )
        with patch(PATCH_GET_SETTINGS, return_value=mock_settings):
            from app.business.rag.dependencies import get_query_rewriter
            rw = await get_query_rewriter(llm_provider=AsyncMock())
            assert rw._max_rewrite_length == 1000
            assert rw._max_turns == 5
            assert rw._rewrite_max_tokens == 200
