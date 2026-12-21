"""Gemini image generation service.

Text-to-image generation via Google Imagen 3 using the
google-genai SDK (google-genai>=1.0.0).
"""

from __future__ import annotations

import asyncio
import io
import logging
from typing import List, Literal

from google import genai

logger = logging.getLogger(__name__)

AspectRatio = Literal["1:1", "16:9", "9:16", "4:3", "3:4"]


class GeminiImageService:
    """Text-to-image generation via Google Imagen 3.

    Runs Imagen SDK calls in a thread pool to avoid blocking
    the async event loop.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "imagen-3.0-generate-002",
    ) -> None:
        self._model_name = model
        self._client = genai.Client(api_key=api_key)

    async def generate_image(
        self,
        prompt: str,
        n: int = 1,
        aspect_ratio: AspectRatio = "1:1",
        safety_filter: str = "block_some",
    ) -> List[bytes]:
        """Generate images from a text prompt.

        Args:
            prompt: Text description of the image to generate.
            n: Number of images to generate (1-4).
            aspect_ratio: Output aspect ratio.
            safety_filter: Safety filter level (block_few, block_some, block_most).

        Returns:
            List of PNG image bytes, one per generated image.
        """
        config = genai.types.GenerateImagesConfig(
            number_of_images=n,
            aspect_ratio=aspect_ratio,
            safety_filter_level=safety_filter,
        )

        result = await asyncio.to_thread(
            self._client.models.generate_images,
            model=self._model_name,
            prompt=prompt,
            config=config,
        )

        images_bytes: List[bytes] = []
        for img in result.generated_images:
            png_bytes = self._image_to_bytes(img)
            images_bytes.append(png_bytes)

        logger.info(f"Generated {len(images_bytes)} image(s) for prompt={prompt[:50]!r}")
        return images_bytes

    def _image_to_bytes(self, img) -> bytes:
        """Convert Imagen result image to PNG bytes."""
        pil_image = img.image._pil_image
        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        return buf.getvalue()
