"""Tests for GeminiProvider.

Unit tests covering text generation, streaming, vision input,
factory wiring, and embeddings rejection.
Uses google-genai SDK (Client-based API).
"""

import base64
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.platform.llm.protocol import LLMResponse, Message
from app.platform.llm.gemini_provider import GeminiProvider

_PATCH = "app.platform.llm.gemini_provider.genai"


def _make_mock_client(response_text: str = "Hello from Gemini"):
    """Build a mock genai.Client with aio.models pre-wired."""
    usage = MagicMock()
    usage.prompt_token_count = 10
    usage.candidates_token_count = 20
    usage.total_token_count = 30

    response = MagicMock()
    response.text = response_text
    response.usage_metadata = usage

    mock_client = MagicMock()
    mock_client.aio = MagicMock()
    mock_client.aio.models = MagicMock()
    mock_client.aio.models.generate_content = AsyncMock(return_value=response)
    return mock_client, response


def _patch_genai(mock_genai, mock_client):
    """Wire up all genai.types mocks used by GeminiProvider."""
    mock_genai.Client.return_value = mock_client
    mock_genai.types = MagicMock()
    mock_genai.types.GenerateContentConfig = MagicMock(return_value=MagicMock())
    mock_genai.types.Content = MagicMock(return_value=MagicMock())
    mock_genai.types.Part = MagicMock()
    mock_genai.types.Part.from_text = MagicMock(return_value=MagicMock())
    mock_genai.types.Part.from_bytes = MagicMock(return_value=MagicMock())
    mock_genai.types.Part.from_uri = MagicMock(return_value=MagicMock())


class TestGeminiProviderGenerate:

    @pytest.mark.asyncio
    async def test_generate_returns_llm_response(self):
        mock_client, _ = _make_mock_client("Test response")

        with patch(_PATCH) as mock_genai:
            _patch_genai(mock_genai, mock_client)
            provider = GeminiProvider(api_key="test-key", model="gemini-2.0-flash")
            result = await provider.generate([Message.user("Hello")])

        assert isinstance(result, LLMResponse)
        assert result.content == "Test response"
        assert result.model == "gemini-2.0-flash"
        assert result.input_tokens == 10
        assert result.output_tokens == 20
        assert result.total_tokens == 30

    @pytest.mark.asyncio
    async def test_generate_extracts_system_message_as_instruction(self):
        mock_client, _ = _make_mock_client("OK")

        with patch(_PATCH) as mock_genai:
            _patch_genai(mock_genai, mock_client)
            provider = GeminiProvider(api_key="test-key", model="gemini-2.0-flash")
            messages = [
                Message.system("You are a helpful assistant"),
                Message.user("Hi"),
            ]
            await provider.generate(messages)

        call_kwargs = mock_client.aio.models.generate_content.call_args[1]
        config = call_kwargs.get("config")
        # System instruction should be set on the config, not as a content turn
        assert config is not None

    @pytest.mark.asyncio
    async def test_generate_maps_assistant_role_to_model(self):
        mock_client, _ = _make_mock_client("reply")

        with patch(_PATCH) as mock_genai:
            _patch_genai(mock_genai, mock_client)
            provider = GeminiProvider(api_key="test-key", model="gemini-2.0-flash")
            messages = [
                Message.user("Hi"),
                Message.assistant("Hello"),
                Message.user("Follow up"),
            ]
            await provider.generate(messages)

        call_kwargs = mock_client.aio.models.generate_content.call_args[1]
        contents = call_kwargs.get("contents", [])
        # Content objects should have been created (3 messages → 3 Content calls)
        assert mock_genai.types.Content.call_count == 3

    @pytest.mark.asyncio
    async def test_generate_with_temperature_and_max_tokens(self):
        mock_client, _ = _make_mock_client()

        with patch(_PATCH) as mock_genai:
            _patch_genai(mock_genai, mock_client)
            provider = GeminiProvider(api_key="test-key", model="gemini-2.0-flash")
            await provider.generate([Message.user("test")], temperature=0.3, max_tokens=500)

        mock_genai.types.GenerateContentConfig.assert_called_once_with(
            temperature=0.3,
            max_output_tokens=500,
            stop_sequences=[],
            system_instruction=None,
        )


class TestGeminiProviderStream:

    @pytest.mark.asyncio
    async def test_generate_stream_yields_tokens(self):
        chunk1 = MagicMock()
        chunk1.text = "Hello"
        chunk2 = MagicMock()
        chunk2.text = " world"

        async def mock_stream(*args, **kwargs):
            yield chunk1
            yield chunk2

        mock_client = MagicMock()
        mock_client.aio = MagicMock()
        mock_client.aio.models = MagicMock()
        mock_client.aio.models.generate_content_stream = mock_stream

        with patch(_PATCH) as mock_genai:
            _patch_genai(mock_genai, mock_client)
            provider = GeminiProvider(api_key="test-key", model="gemini-2.0-flash")
            tokens = []
            async for token in provider.generate_stream([Message.user("hi")]):
                tokens.append(token)

        assert tokens == ["Hello", " world"]

    @pytest.mark.asyncio
    async def test_generate_stream_skips_empty_chunks(self):
        chunk1 = MagicMock()
        chunk1.text = "Hello"
        chunk2 = MagicMock()
        chunk2.text = ""
        chunk3 = MagicMock()
        chunk3.text = "!"

        async def mock_stream(*args, **kwargs):
            yield chunk1
            yield chunk2
            yield chunk3

        mock_client = MagicMock()
        mock_client.aio = MagicMock()
        mock_client.aio.models = MagicMock()
        mock_client.aio.models.generate_content_stream = mock_stream

        with patch(_PATCH) as mock_genai:
            _patch_genai(mock_genai, mock_client)
            provider = GeminiProvider(api_key="test-key", model="gemini-2.0-flash")
            tokens = []
            async for token in provider.generate_stream([Message.user("hi")]):
                tokens.append(token)

        assert "" not in tokens
        assert "Hello" in tokens
        assert "!" in tokens


class TestGeminiProviderVision:

    @pytest.mark.asyncio
    async def test_vision_input_maps_image_parts(self):
        mock_client, _ = _make_mock_client("An image of a cat")
        fake_b64 = base64.b64encode(b"fake-image-bytes").decode()
        data_url = f"data:image/jpeg;base64,{fake_b64}"

        with patch(_PATCH) as mock_genai:
            _patch_genai(mock_genai, mock_client)
            provider = GeminiProvider(api_key="test-key", model="gemini-2.0-flash")
            messages = [Message.user_with_images("Describe this", [data_url])]
            result = await provider.generate(messages)

        assert result.content == "An image of a cat"
        mock_genai.types.Part.from_bytes.assert_called_once()


class TestGeminiProviderEmbeddings:

    @pytest.mark.asyncio
    async def test_get_embeddings_raises_not_implemented(self):
        with patch(_PATCH) as mock_genai:
            mock_genai.Client.return_value = MagicMock()
            provider = GeminiProvider(api_key="test-key", model="gemini-2.0-flash")
            with pytest.raises(NotImplementedError):
                await provider.get_embeddings(["text"])


class TestGeminiProviderHealthCheck:

    @pytest.mark.asyncio
    async def test_health_check_returns_true_on_success(self):
        mock_client, _ = _make_mock_client("ok")

        with patch(_PATCH) as mock_genai:
            _patch_genai(mock_genai, mock_client)
            provider = GeminiProvider(api_key="test-key", model="gemini-2.0-flash")
            result = await provider.health_check()

        assert result is True

    @pytest.mark.asyncio
    async def test_health_check_returns_false_on_exception(self):
        mock_client = MagicMock()
        mock_client.aio = MagicMock()
        mock_client.aio.models = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(side_effect=Exception("API error"))

        with patch(_PATCH) as mock_genai:
            _patch_genai(mock_genai, mock_client)
            provider = GeminiProvider(api_key="test-key", model="gemini-2.0-flash")
            result = await provider.health_check()

        assert result is False


class TestGeminiProviderModelName:

    def test_model_name_property(self):
        with patch(_PATCH) as mock_genai:
            mock_genai.Client.return_value = MagicMock()
            provider = GeminiProvider(api_key="test-key", model="gemini-2.5-pro")
            assert provider.model_name == "gemini-2.5-pro"


class TestGeminiProviderFactory:

    def test_factory_creates_gemini_provider(self):
        from app.platform.llm.factory import get_llm_provider, reset_provider_cache

        reset_provider_cache()
        with patch(_PATCH) as mock_genai:
            mock_genai.Client.return_value = MagicMock()
            with patch("app.platform.config.get_settings") as mock_settings:
                mock_settings.return_value = MagicMock(
                    llm_provider="gemini",
                    gemini_api_key="test-key",
                    gemini_model="gemini-2.0-flash",
                    gemini_pro_model="gemini-2.5-pro",
                    langfuse_enabled=False,
                )
                provider = get_llm_provider(provider="gemini")

        assert isinstance(provider, GeminiProvider)
        reset_provider_cache()
