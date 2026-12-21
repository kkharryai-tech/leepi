"""Tests for GeminiImageService.

Unit tests for text-to-image generation via Imagen 3.
Uses google-genai SDK (Client-based API).
"""

from unittest.mock import MagicMock, patch

import pytest

from app.platform.llm.gemini_image_service import GeminiImageService

_PATCH = "app.platform.llm.gemini_image_service.genai"


def _make_mock_image(png_bytes: bytes = b"\x89PNG\r\n") -> MagicMock:
    pil_mock = MagicMock()
    pil_mock.save = MagicMock(side_effect=lambda buf, format: buf.write(png_bytes))

    img_inner = MagicMock()
    img_inner._pil_image = pil_mock

    generated = MagicMock()
    generated.image = img_inner
    return generated


def _make_mock_result(n: int = 1, png_bytes: bytes = b"\x89PNG\r\n") -> MagicMock:
    result = MagicMock()
    result.generated_images = [_make_mock_image(png_bytes) for _ in range(n)]
    return result


class TestGeminiImageService:

    @pytest.mark.asyncio
    async def test_generate_image_returns_list_of_bytes(self):
        mock_client = MagicMock()
        mock_client.models.generate_images = MagicMock(return_value=_make_mock_result(1))

        with patch(_PATCH) as mock_genai:
            mock_genai.Client.return_value = mock_client
            mock_genai.types = MagicMock()
            mock_genai.types.GenerateImagesConfig = MagicMock(return_value=MagicMock())
            service = GeminiImageService(api_key="test-key", model="imagen-3.0-generate-002")
            results = await service.generate_image("A sunset over the ocean")

        assert isinstance(results, list)
        assert len(results) == 1
        assert isinstance(results[0], bytes)

    @pytest.mark.asyncio
    async def test_generate_image_respects_n_parameter(self):
        mock_client = MagicMock()
        mock_client.models.generate_images = MagicMock(return_value=_make_mock_result(3))

        with patch(_PATCH) as mock_genai:
            mock_genai.Client.return_value = mock_client
            mock_genai.types = MagicMock()
            mock_genai.types.GenerateImagesConfig = MagicMock(return_value=MagicMock())
            service = GeminiImageService(api_key="test-key", model="imagen-3.0-generate-002")
            results = await service.generate_image("A cat", n=3)

        # Config should have been called with number_of_images=3
        mock_genai.types.GenerateImagesConfig.assert_called_once_with(
            number_of_images=3,
            aspect_ratio="1:1",
            safety_filter_level="block_some",
        )

    @pytest.mark.asyncio
    async def test_generate_image_respects_aspect_ratio(self):
        mock_client = MagicMock()
        mock_client.models.generate_images = MagicMock(return_value=_make_mock_result(1))

        with patch(_PATCH) as mock_genai:
            mock_genai.Client.return_value = mock_client
            mock_genai.types = MagicMock()
            mock_genai.types.GenerateImagesConfig = MagicMock(return_value=MagicMock())
            service = GeminiImageService(api_key="test-key", model="imagen-3.0-generate-002")
            await service.generate_image("Wide landscape", aspect_ratio="16:9")

        mock_genai.types.GenerateImagesConfig.assert_called_once_with(
            number_of_images=1,
            aspect_ratio="16:9",
            safety_filter_level="block_some",
        )

    @pytest.mark.asyncio
    async def test_generate_image_raises_on_api_error(self):
        mock_client = MagicMock()
        mock_client.models.generate_images = MagicMock(side_effect=Exception("API quota exceeded"))

        with patch(_PATCH) as mock_genai:
            mock_genai.Client.return_value = mock_client
            mock_genai.types = MagicMock()
            mock_genai.types.GenerateImagesConfig = MagicMock(return_value=MagicMock())
            service = GeminiImageService(api_key="test-key", model="imagen-3.0-generate-002")

            with pytest.raises(Exception, match="API quota exceeded"):
                await service.generate_image("A cat")
