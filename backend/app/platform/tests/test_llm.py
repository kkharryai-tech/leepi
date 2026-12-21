"""
Tests for LLM module.
"""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock


class TestMessage:
    """Tests for Message class."""

    def test_message_creation(self):
        """Test creating a message."""
        from app.platform.llm.protocol import Message

        msg = Message(role="user", content="Hello")

        assert msg.role == "user"
        assert msg.content == "Hello"

    def test_message_factory_methods(self):
        """Test message factory methods."""
        from app.platform.llm.protocol import Message

        system = Message.system("System prompt")
        assert system.role == "system"

        user = Message.user("User message")
        assert user.role == "user"

        assistant = Message.assistant("Assistant response")
        assert assistant.role == "assistant"

    def test_message_to_dict(self):
        """Test converting message to dict."""
        from app.platform.llm.protocol import Message

        msg = Message(role="user", content="Hello")
        data = msg.to_dict()

        assert data == {"role": "user", "content": "Hello"}


class TestLLMResponse:
    """Tests for LLMResponse class."""

    def test_response_creation(self):
        """Test creating a response."""
        from app.platform.llm.protocol import LLMResponse

        response = LLMResponse(
            content="Hello!",
            model="test-model",
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
        )

        assert response.content == "Hello!"
        assert response.model == "test-model"
        assert response.tokens_used == 15

    def test_tokens_used_property(self):
        """Test tokens_used property."""
        from app.platform.llm.protocol import LLMResponse

        response = LLMResponse(
            content="Test",
            model="test",
            total_tokens=100,
        )

        assert response.tokens_used == 100


class TestLLMFactory:
    """Tests for LLM factory."""

    def test_get_groq_provider(self):
        """Test getting Groq provider (uses OpenAI-compatible API)."""
        from app.platform.llm.factory import get_llm_provider
        from app.platform.llm.openai_provider import OpenAIProvider

        provider = get_llm_provider(provider="groq")

        # Factory wraps in TracedLLMProvider when Langfuse is enabled
        actual = getattr(provider, "_inner", provider)
        assert isinstance(actual, OpenAIProvider)

    def test_get_openai_provider(self):
        """Test getting OpenAI provider."""
        from app.platform.llm.factory import get_llm_provider
        from app.platform.llm.openai_provider import OpenAIProvider

        provider = get_llm_provider(provider="openai")

        actual = getattr(provider, "_inner", provider)
        assert isinstance(actual, OpenAIProvider)

    def test_get_anthropic_provider(self):
        """Test getting Anthropic provider."""
        from app.platform.llm.factory import get_llm_provider
        from app.platform.llm.anthropic_provider import AnthropicProvider

        provider = get_llm_provider(provider="anthropic")

        actual = getattr(provider, "_inner", provider)
        assert isinstance(actual, AnthropicProvider)

    def test_invalid_provider(self):
        """Test getting invalid provider."""
        from app.platform.llm.factory import get_llm_provider

        with pytest.raises(ValueError, match="Unknown LLM provider"):
            get_llm_provider(provider="invalid")
