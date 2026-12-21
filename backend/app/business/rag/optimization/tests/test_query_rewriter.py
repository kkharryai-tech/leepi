"""
Unit tests for QueryRewriter.

Tests LLM-based query rewriting for multi-turn conversation support.
"""

import pytest
from unittest.mock import AsyncMock, Mock

from app.business.rag.optimization.query_rewriter import QueryRewriter
from app.platform.llm import ILLMProvider, LLMResponse


@pytest.fixture
def mock_llm_provider():
    """Mock LLM provider for testing."""
    provider = Mock(spec=ILLMProvider)
    return provider


@pytest.fixture
def rewriter(mock_llm_provider):
    """QueryRewriter instance for testing."""
    return QueryRewriter(llm_provider=mock_llm_provider)


class TestQueryRewriter:
    """Test query rewriting for multi-turn conversations."""

    @pytest.mark.asyncio
    async def test_rewrite_no_history_still_calls_llm(self, rewriter, mock_llm_provider):
        """No chat history still calls LLM for typo correction."""
        mock_llm_provider.generate = AsyncMock(
            return_value=LLMResponse(
                content="What is machine learning?",
                model="test",
            )
        )

        result = await rewriter.rewrite("What is machine learning?", chat_history=[])

        assert result == "What is machine learning?"
        mock_llm_provider.generate.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_rewrite_with_history_calls_llm(
        self, rewriter, mock_llm_provider
    ):
        """History present triggers LLM rewrite call."""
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

        assert result == "What are the key features of machine learning?"
        mock_llm_provider.generate.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_rewrite_standalone_query_returned_unchanged_by_llm(
        self, rewriter, mock_llm_provider
    ):
        """Standalone query with history still goes through LLM but returns unchanged."""
        mock_llm_provider.generate = AsyncMock(
            return_value=LLMResponse(
                content="What is Python?",
                model="test",
            )
        )

        history = [
            {"role": "user", "content": "What is Java?"},
            {"role": "assistant", "content": "Java is a programming language..."},
        ]

        result = await rewriter.rewrite("What is Python?", chat_history=history)

        assert result == "What is Python?"

    @pytest.mark.asyncio
    async def test_rewrite_pronoun_query_resolved(
        self, rewriter, mock_llm_provider
    ):
        """Pronoun reference gets resolved to standalone query."""
        mock_llm_provider.generate = AsyncMock(
            return_value=LLMResponse(
                content="Summarize the information about lilies in bullet points",
                model="test",
            )
        )

        history = [
            {"role": "user", "content": "What are lilies?"},
            {"role": "assistant", "content": "Lilies are flowering plants..."},
        ]

        result = await rewriter.rewrite("summarize that in bullets", chat_history=history)

        assert "lilies" in result.lower() or "bullet" in result.lower()

    @pytest.mark.asyncio
    async def test_rewrite_llm_failure_returns_original(
        self, rewriter, mock_llm_provider
    ):
        """LLM failure degrades gracefully to original query."""
        mock_llm_provider.generate = AsyncMock(
            side_effect=Exception("LLM timeout")
        )

        history = [{"role": "user", "content": "Hi"}]

        result = await rewriter.rewrite("what was that?", chat_history=history)

        assert result == "what was that?"

    @pytest.mark.asyncio
    async def test_rewrite_empty_llm_response_returns_original(
        self, rewriter, mock_llm_provider
    ):
        """Empty LLM response falls back to original query."""
        mock_llm_provider.generate = AsyncMock(
            return_value=LLMResponse(content="", model="test")
        )

        history = [{"role": "user", "content": "Hi"}]

        result = await rewriter.rewrite("tell me more", chat_history=history)

        assert result == "tell me more"

    @pytest.mark.asyncio
    async def test_rewrite_too_long_response_returns_original(
        self, rewriter, mock_llm_provider
    ):
        """Excessively long LLM response falls back to original query."""
        mock_llm_provider.generate = AsyncMock(
            return_value=LLMResponse(content="x" * 1000, model="test")
        )

        history = [{"role": "user", "content": "Hi"}]

        result = await rewriter.rewrite("what?", chat_history=history)

        assert result == "what?"

    def test_format_history_limits_to_3_turns(self, rewriter):
        """Only last 3 turns are formatted for the LLM prompt."""
        history = [
            {"role": "user", "content": "msg1"},
            {"role": "assistant", "content": "resp1"},
            {"role": "user", "content": "msg2"},
            {"role": "assistant", "content": "resp2"},
            {"role": "user", "content": "msg3"},
            {"role": "assistant", "content": "resp3"},
            {"role": "user", "content": "msg4"},
            {"role": "assistant", "content": "resp4"},
        ]

        formatted = rewriter._format_history(history, max_turns=3)

        # Should only include last 6 messages (3 turns = 3 user + 3 assistant)
        # With 4 turns, last 3 turns = msg2/resp2, msg3/resp3, msg4/resp4
        assert "msg1" not in formatted
        assert "resp1" not in formatted
        assert "msg2" in formatted
        assert "msg3" in formatted
        assert "resp4" in formatted

    def test_validate_rewrite_safety_checks(self, rewriter):
        """Validate rewrite catches bad outputs."""
        # Empty → original
        assert rewriter._validate_rewrite("original", "") == "original"

        # Too long → original
        assert rewriter._validate_rewrite("original", "x" * 600) == "original"

        # Normal → rewritten
        assert rewriter._validate_rewrite("original", "rewritten query") == "rewritten query"
