"""
Unit tests for QueryRewriter always-run mode.

Tests that the rewriter runs for ALL queries (not just follow-ups),
and that the extended prompt handles typo correction + pronoun resolution.
"""

import pytest
from unittest.mock import AsyncMock, Mock

from app.business.rag.optimization.query_rewriter import QueryRewriter
from app.platform.llm import ILLMProvider, LLMResponse


@pytest.fixture
def mock_llm_provider():
    """Mock LLM provider."""
    provider = Mock(spec=ILLMProvider)
    return provider


@pytest.fixture
def rewriter(mock_llm_provider):
    """QueryRewriter instance."""
    return QueryRewriter(llm_provider=mock_llm_provider)


class TestRewriterAlwaysRun:
    """Test that rewriter runs for queries without chat history."""

    @pytest.mark.asyncio
    async def test_rewrite_no_history_still_runs_llm(self, rewriter, mock_llm_provider):
        """Without chat history, rewriter should still call LLM for typo correction."""
        mock_llm_provider.generate = AsyncMock(
            return_value=LLMResponse(
                content="What is the connection between eels and tides?",
                model="test",
            )
        )

        result = await rewriter.rewrite(
            "what is the connexion between ees and tides",
            chat_history=[],
        )

        # LLM should have been called
        mock_llm_provider.generate.assert_awaited_once()
        assert "connection" in result.lower() or "eels" in result.lower()

    @pytest.mark.asyncio
    async def test_rewrite_no_history_clean_query_returned_unchanged(
        self, rewriter, mock_llm_provider
    ):
        """Clean query without history is returned unchanged by LLM."""
        mock_llm_provider.generate = AsyncMock(
            return_value=LLMResponse(
                content="What is machine learning?",
                model="test",
            )
        )

        result = await rewriter.rewrite("What is machine learning?", chat_history=[])

        assert result == "What is machine learning?"

    @pytest.mark.asyncio
    async def test_rewrite_with_history_still_works(
        self, rewriter, mock_llm_provider
    ):
        """With chat history, rewriter still resolves pronouns."""
        mock_llm_provider.generate = AsyncMock(
            return_value=LLMResponse(
                content="What are the key features of machine learning?",
                model="test",
            )
        )

        history = [
            {"role": "user", "content": "What is machine learning?"},
            {"role": "assistant", "content": "ML is a branch of AI..."},
        ]

        result = await rewriter.rewrite("Tell me more about its features", chat_history=history)
        assert "machine learning" in result.lower() or "features" in result.lower()
        mock_llm_provider.generate.assert_awaited_once()


class TestRewriterExtendedPrompt:
    """Test that the extended prompt handles typo correction."""

    @pytest.mark.asyncio
    async def test_prompt_includes_typo_instruction(self, rewriter, mock_llm_provider):
        """The LLM prompt should include typo correction instructions."""
        mock_llm_provider.generate = AsyncMock(
            return_value=LLMResponse(content="fixed query", model="test")
        )

        await rewriter.rewrite("thi docuemnte", chat_history=[])

        # Check the prompt sent to LLM
        call_args = mock_llm_provider.generate.call_args
        messages = call_args.kwargs.get("messages") or call_args[1].get("messages") or call_args[0][0]
        prompt_text = messages[0].content if hasattr(messages[0], "content") else str(messages[0])

        # Prompt should mention fixing typos/spelling
        assert "typo" in prompt_text.lower() or "spelling" in prompt_text.lower() or "spell" in prompt_text.lower()

    @pytest.mark.asyncio
    async def test_prompt_includes_pronoun_instruction_with_history(
        self, rewriter, mock_llm_provider
    ):
        """The prompt should still handle pronoun resolution when history exists."""
        mock_llm_provider.generate = AsyncMock(
            return_value=LLMResponse(content="standalone query", model="test")
        )

        history = [
            {"role": "user", "content": "What is Python?"},
            {"role": "assistant", "content": "Python is a language..."},
        ]

        await rewriter.rewrite("Tell me more about it", chat_history=history)

        call_args = mock_llm_provider.generate.call_args
        messages = call_args.kwargs.get("messages") or call_args[1].get("messages") or call_args[0][0]
        prompt_text = messages[0].content if hasattr(messages[0], "content") else str(messages[0])

        # Should include conversation history
        assert "Python" in prompt_text


class TestRewriterGracefulDegradation:
    """Test failure handling for always-run mode."""

    @pytest.mark.asyncio
    async def test_llm_failure_returns_original(self, rewriter, mock_llm_provider):
        """LLM failure degrades gracefully to original query."""
        mock_llm_provider.generate = AsyncMock(
            side_effect=Exception("LLM timeout")
        )

        result = await rewriter.rewrite("thi is a typo query", chat_history=[])

        # Should return original, not crash
        assert result == "thi is a typo query"

    @pytest.mark.asyncio
    async def test_empty_llm_response_returns_original(self, rewriter, mock_llm_provider):
        """Empty LLM response falls back to original."""
        mock_llm_provider.generate = AsyncMock(
            return_value=LLMResponse(content="", model="test")
        )

        result = await rewriter.rewrite("thi is a typo query", chat_history=[])

        assert result == "thi is a typo query"
