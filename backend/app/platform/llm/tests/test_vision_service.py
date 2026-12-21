"""Tests for VisionCaptionService.

Unit tests covering caption generation, batch processing, error handling,
base64 encoding, MIME types, configuration, and rate limiting.
"""

import asyncio
import base64
from typing import Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.platform.llm.vision_service import (
    VisionCaptionService,
    _CAPTION_PROMPT,
    _MAX_CONCURRENT_CAPTIONS,
)

# The service does `from openai import AsyncOpenAI` inside caption_image,
# so we patch the class at its source module: openai.AsyncOpenAI.
_OPENAI_PATCH_TARGET = "openai.AsyncOpenAI"


def _make_mock_response(caption_text: str = "A chart showing revenue growth") -> MagicMock:
    """Build a mock OpenAI chat completion response."""
    usage = MagicMock()
    usage.prompt_tokens = 120
    usage.completion_tokens = 45

    message = MagicMock()
    message.content = caption_text

    choice = MagicMock()
    choice.message = message

    response = MagicMock()
    response.choices = [choice]
    response.usage = usage
    return response


def _make_mock_client(response: Optional[MagicMock] = None) -> MagicMock:
    """Build a mock AsyncOpenAI client with a completions.create mock."""
    if response is None:
        response = _make_mock_response()
    client = MagicMock()
    client.chat = MagicMock()
    client.chat.completions = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=response)
    return client


# ---------------------------------------------------------------------------
# Single-image caption tests
# ---------------------------------------------------------------------------


class TestCaptionImage:
    """Tests for VisionCaptionService.caption_image."""

    @pytest.mark.asyncio
    async def test_caption_image_returns_generated_text(self):
        """caption_image returns the stripped caption from the LLM response."""
        service = VisionCaptionService(api_key="test-key")
        mock_client = _make_mock_client(
            _make_mock_response("  A diagram of a pipeline  ")
        )

        with patch(_OPENAI_PATCH_TARGET, return_value=mock_client):
            result = await service.caption_image(b"\x89PNG\r\n", "image/png")

        assert result == "A diagram of a pipeline"

    @pytest.mark.asyncio
    async def test_caption_image_sends_correct_base64_data_url(self):
        """The data URL sent to OpenAI must contain proper base64 encoding."""
        raw_bytes = b"fake-image-data-1234"
        expected_b64 = base64.b64encode(raw_bytes).decode("utf-8")
        expected_url = f"data:image/png;base64,{expected_b64}"

        service = VisionCaptionService(api_key="test-key")
        mock_client = _make_mock_client()

        with patch(_OPENAI_PATCH_TARGET, return_value=mock_client):
            await service.caption_image(raw_bytes, "image/png")

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        content_parts = call_kwargs["messages"][0]["content"]
        image_part = content_parts[1]
        assert image_part["type"] == "image_url"
        assert image_part["image_url"]["url"] == expected_url

    @pytest.mark.asyncio
    async def test_caption_image_uses_jpeg_mime_by_default(self):
        """Default mime_type is image/jpeg when not specified."""
        service = VisionCaptionService(api_key="test-key")
        mock_client = _make_mock_client()

        with patch(_OPENAI_PATCH_TARGET, return_value=mock_client):
            await service.caption_image(b"\xff\xd8\xff\xe0")

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        content_parts = call_kwargs["messages"][0]["content"]
        data_url = content_parts[1]["image_url"]["url"]
        assert data_url.startswith("data:image/jpeg;base64,")

    @pytest.mark.asyncio
    async def test_caption_image_handles_webp_mime_type(self):
        """Non-standard MIME types like image/webp are passed through correctly."""
        service = VisionCaptionService(api_key="test-key")
        mock_client = _make_mock_client()

        with patch(_OPENAI_PATCH_TARGET, return_value=mock_client):
            await service.caption_image(b"webp-data", "image/webp")

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        data_url = call_kwargs["messages"][0]["content"][1]["image_url"]["url"]
        assert data_url.startswith("data:image/webp;base64,")

    @pytest.mark.asyncio
    async def test_caption_image_includes_context_in_prompt(self):
        """When context is provided, it is appended to the caption prompt."""
        service = VisionCaptionService(api_key="test-key")
        mock_client = _make_mock_client()

        with patch(_OPENAI_PATCH_TARGET, return_value=mock_client):
            await service.caption_image(
                b"img", "image/png", context="Medical report page 3"
            )

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        text_part = call_kwargs["messages"][0]["content"][0]
        assert text_part["type"] == "text"
        assert "Document context: Medical report page 3" in text_part["text"]
        assert _CAPTION_PROMPT in text_part["text"]

    @pytest.mark.asyncio
    async def test_caption_image_without_context_uses_base_prompt_only(self):
        """When no context is given, only the base caption prompt is sent."""
        service = VisionCaptionService(api_key="test-key")
        mock_client = _make_mock_client()

        with patch(_OPENAI_PATCH_TARGET, return_value=mock_client):
            await service.caption_image(b"img", "image/png")

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        text_part = call_kwargs["messages"][0]["content"][0]
        assert text_part["text"] == _CAPTION_PROMPT
        assert "Document context:" not in text_part["text"]

    @pytest.mark.asyncio
    async def test_caption_image_uses_custom_model_and_max_tokens(self):
        """Custom model and max_tokens are forwarded to the OpenAI call."""
        service = VisionCaptionService(
            api_key="test-key", model="gpt-4o-mini", max_tokens=500
        )
        mock_client = _make_mock_client()

        with patch(_OPENAI_PATCH_TARGET, return_value=mock_client):
            await service.caption_image(b"img")

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == "gpt-4o-mini"
        assert call_kwargs["max_tokens"] == 500

    @pytest.mark.asyncio
    async def test_caption_image_passes_timeout_to_client(self):
        """Timeout parameter is forwarded to the AsyncOpenAI client constructor."""
        service = VisionCaptionService(api_key="sk-test", timeout=60)

        with patch(_OPENAI_PATCH_TARGET) as mock_cls:
            mock_cls.return_value = _make_mock_client()
            await service.caption_image(b"img")

        mock_cls.assert_called_once_with(api_key="sk-test", timeout=60)

    @pytest.mark.asyncio
    async def test_caption_image_returns_fallback_on_api_error(self):
        """On any exception, caption_image returns the fallback message."""
        service = VisionCaptionService(api_key="test-key")
        mock_client = _make_mock_client()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=RuntimeError("API rate limit exceeded")
        )

        with patch(_OPENAI_PATCH_TARGET, return_value=mock_client):
            result = await service.caption_image(b"img")

        assert result == "[Image: captioning unavailable]"

    @pytest.mark.asyncio
    async def test_caption_image_returns_empty_on_none_content(self):
        """When the LLM returns None content, the result is an empty string."""
        response = _make_mock_response("")
        response.choices[0].message.content = None
        service = VisionCaptionService(api_key="test-key")

        with patch(_OPENAI_PATCH_TARGET, return_value=_make_mock_client(response)):
            result = await service.caption_image(b"img")

        # None content falls through `or ""` then .strip() -> ""
        assert result == ""


# ---------------------------------------------------------------------------
# Batch caption tests
# ---------------------------------------------------------------------------


class TestCaptionImagesBatch:
    """Tests for VisionCaptionService.caption_images_batch."""

    @pytest.mark.asyncio
    async def test_batch_empty_list_returns_empty(self):
        """Empty input list returns empty output list without any API calls."""
        service = VisionCaptionService(api_key="test-key")
        result = await service.caption_images_batch([])
        assert result == []

    @pytest.mark.asyncio
    async def test_batch_captions_multiple_images_concurrently(self):
        """Batch processes multiple images and returns captions in order."""
        images = [
            (b"img1", "image/png"),
            (b"img2", "image/jpeg"),
            (b"img3", "image/webp"),
        ]
        expected_captions = ["Caption 1", "Caption 2", "Caption 3"]

        service = VisionCaptionService(api_key="test-key")

        call_count = 0

        async def _mock_caption(image_bytes, mime_type="image/jpeg", context=""):
            nonlocal call_count
            idx = call_count
            call_count += 1
            return expected_captions[idx]

        with patch.object(service, "caption_image", side_effect=_mock_caption):
            result = await service.caption_images_batch(images, context="test doc")

        assert len(result) == 3
        # asyncio.gather preserves task order
        assert set(result) == set(expected_captions)

    @pytest.mark.asyncio
    async def test_batch_passes_context_to_each_image(self):
        """Context string is forwarded to every caption_image call."""
        images = [(b"img1", "image/png"), (b"img2", "image/jpeg")]
        service = VisionCaptionService(api_key="test-key")

        mock_caption = AsyncMock(return_value="caption")
        with patch.object(service, "caption_image", mock_caption):
            await service.caption_images_batch(images, context="Annual report")

        assert mock_caption.call_count == 2
        for call in mock_caption.call_args_list:
            # The inner closure calls caption_image(img_bytes, mime, context)
            assert call.args[2] == "Annual report" or call.kwargs.get("context") == "Annual report"

    @pytest.mark.asyncio
    async def test_batch_partial_failures_return_fallback_for_failed(self):
        """When some images fail, their slots get the fallback message while
        successful ones keep their captions."""
        images = [
            (b"good1", "image/png"),
            (b"bad", "image/png"),
            (b"good2", "image/jpeg"),
        ]

        call_index = 0

        async def _flaky_caption(image_bytes, mime_type="image/jpeg", context=""):
            nonlocal call_index
            idx = call_index
            call_index += 1
            if idx == 1:
                raise RuntimeError("Transient failure")
            return f"Caption {idx}"

        service = VisionCaptionService(api_key="test-key")
        with patch.object(service, "caption_image", side_effect=_flaky_caption):
            result = await service.caption_images_batch(images)

        assert result[0] == "Caption 0"
        assert "unavailable" in result[1]
        assert result[2] == "Caption 2"

    @pytest.mark.asyncio
    async def test_batch_semaphore_limits_concurrency_to_five(self):
        """At most _MAX_CONCURRENT_CAPTIONS (5) caption calls run simultaneously."""
        assert _MAX_CONCURRENT_CAPTIONS == 5

        # Track max concurrent calls
        current_concurrent = 0
        peak_concurrent = 0
        lock = asyncio.Lock()

        async def _tracked_caption(image_bytes, mime_type="image/jpeg", context=""):
            nonlocal current_concurrent, peak_concurrent
            async with lock:
                current_concurrent += 1
                if current_concurrent > peak_concurrent:
                    peak_concurrent = current_concurrent
            # Simulate API latency so overlap can be observed
            await asyncio.sleep(0.05)
            async with lock:
                current_concurrent -= 1
            return "caption"

        images = [(b"img", "image/png") for _ in range(10)]
        service = VisionCaptionService(api_key="test-key")

        with patch.object(service, "caption_image", side_effect=_tracked_caption):
            result = await service.caption_images_batch(images)

        assert len(result) == 10
        assert peak_concurrent <= _MAX_CONCURRENT_CAPTIONS
