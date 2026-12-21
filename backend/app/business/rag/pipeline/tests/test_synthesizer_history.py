"""
Unit tests for Synthesizer chat history injection.

Tests that conversation history is correctly threaded into LLM messages.
"""

import pytest
from unittest.mock import AsyncMock, Mock

from app.platform.llm import ILLMProvider, LLMResponse, Message
from app.business.rag.pipeline.synthesizer import Synthesizer
from app.business.rag.pipeline.base import BuiltContext, RetrievedChunk


@pytest.fixture
def mock_llm_provider():
    """Mock LLM provider."""
    provider = Mock(spec=ILLMProvider)
    provider.model_name = "test-model"
    provider.generate = AsyncMock(
        return_value=LLMResponse(
            content="Test response",
            model="test-model",
            input_tokens=100,
            output_tokens=50,
        )
    )
    return provider


@pytest.fixture
def synthesizer(mock_llm_provider):
    """Synthesizer instance for testing."""
    return Synthesizer(mock_llm_provider)


@pytest.fixture
def mock_context():
    """Mock BuiltContext."""
    return BuiltContext(
        text="Some context about documents.",
        chunks=[
            RetrievedChunk(
                chunk_id="c1",
                document_id="d1",
                document_title="Test Doc",
                content="chunk content",
                score=0.9,
            )
        ],
        token_count=50,
        truncated=False,
    )


class TestSynthesizerWithHistory:
    """Test chat history injection into synthesizer messages."""

    def test_build_messages_no_history_returns_system_and_user(self, synthesizer):
        """Without history, only system + user messages are built."""
        messages = synthesizer._build_messages(
            query="What is AI?",
            context="AI is artificial intelligence.",
            system_prompt="You are a helpful assistant.",
            user_prompt_template="Context: {context}\n\nQuestion: {query}",
        )

        assert len(messages) == 2
        assert messages[0].role == "system"
        assert messages[1].role == "user"

    def test_build_messages_with_history_inserts_between_system_and_user(
        self, synthesizer
    ):
        """With history, messages are inserted between system and user."""
        history = [
            {"role": "user", "content": "What are lilies?"},
            {"role": "assistant", "content": "Lilies are flowering plants."},
        ]

        messages = synthesizer._build_messages(
            query="Tell me more",
            context="Lilies bloom in spring.",
            system_prompt="You are a helpful assistant.",
            user_prompt_template="Context: {context}\n\nQuestion: {query}",
            chat_history=history,
        )

        assert len(messages) == 4
        assert messages[0].role == "system"
        assert messages[1].role == "user"
        assert messages[1].content == "What are lilies?"
        assert messages[2].role == "assistant"
        assert messages[2].content == "Lilies are flowering plants."
        assert messages[3].role == "user"
        assert "Tell me more" in messages[3].content

    def test_build_messages_history_preserves_role_order(self, synthesizer):
        """History messages maintain correct user/assistant alternation."""
        history = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2"},
        ]

        messages = synthesizer._build_messages(
            query="Q3",
            context="context",
            system_prompt="system",
            user_prompt_template="{context}\n{query}",
            chat_history=history,
        )

        # system + 4 history + 1 user = 6
        assert len(messages) == 6
        roles = [m.role for m in messages]
        assert roles == ["system", "user", "assistant", "user", "assistant", "user"]

    @pytest.mark.asyncio
    async def test_synthesize_passes_history_to_build_messages(
        self, synthesizer, mock_context, mock_llm_provider
    ):
        """Synthesize method passes chat_history through to _build_messages."""
        history = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]

        await synthesizer.synthesize(
            query="What next?",
            context=mock_context,
            system_prompt="system",
            user_prompt_template="{context}\n{query}",
            chat_history=history,
        )

        # Verify LLM was called with 4 messages (system + 2 history + user)
        call_args = mock_llm_provider.generate.call_args
        messages = call_args.kwargs.get("messages") or call_args.args[0]
        assert len(messages) == 4
