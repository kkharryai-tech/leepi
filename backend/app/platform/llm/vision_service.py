"""
Vision captioning service using OpenAI GPT-4o.

Generates rich semantic descriptions of images for RAG embedding.
"""

import asyncio
import base64
from typing import List, Optional, Tuple

from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
    retry_if_exception,
)

from app.platform.logging import get_logger

logger = get_logger(__name__)


def _should_retry_openai(e: BaseException) -> bool:
    """Retry on rate limits (429) and server errors (5xx)."""
    err_type = type(e).__name__
    err_msg = str(e)
    if "RateLimitError" in err_type or "429" in err_msg:
        return True
    if "APIStatusError" in err_type and ("500" in err_msg or "502" in err_msg or "503" in err_msg):
        return True
    return False


_VISION_RETRY = retry(
    wait=wait_random_exponential(multiplier=1, max=60),
    stop=stop_after_attempt(3),
    retry=retry_if_exception(_should_retry_openai),
    reraise=True,
)

# Max concurrent vision API calls to avoid rate limits
_MAX_CONCURRENT_CAPTIONS = 5

_CAPTION_PROMPT = (
    "Describe this image comprehensively for document search and retrieval. "
    "Include: main subjects, visible text and numbers, chart/graph data and trends, "
    "spatial relationships, diagram labels, and the overall purpose of the image. "
    "Be specific and factual. Do not speculate beyond what is visible."
)


class VisionCaptionService:
    """Generate rich text descriptions of images using a vision LLM.

    Used during document processing to convert images into searchable
    text that gets embedded alongside document chunks in Qdrant.

    Args:
        api_key: OpenAI API key (or Gemini key when use_gemini=True)
        model: Vision model name (default: gpt-4o)
        max_tokens: Max tokens for caption response
        timeout: API call timeout in seconds
        use_gemini: Use Gemini vision instead of GPT-4o (feature flag:
            settings.gemini_vision_provider)
        gemini_model: Gemini model to use when use_gemini=True
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o",
        max_tokens: int = 300,
        timeout: int = 30,
        use_gemini: bool = False,
        gemini_model: str = "gemini-2.0-flash",
    ):
        self._api_key = api_key
        self._model = model
        self._max_tokens = max_tokens
        self._timeout = timeout
        self._use_gemini = use_gemini
        self._gemini_model = gemini_model

    @_VISION_RETRY
    async def caption_image(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        context: str = "",
    ) -> str:
        """Generate a caption for a single image.

        Args:
            image_bytes: Raw image data
            mime_type: MIME type (image/jpeg, image/png, etc.)
            context: Optional context about the document

        Returns:
            Rich text description of the image
        """
        if self._use_gemini:
            return await self._caption_image_gemini(image_bytes, mime_type, context)

        try:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(api_key=self._api_key, timeout=self._timeout)

            # GPT-4o only accepts PNG/JPEG/GIF/WEBP — convert other formats via Pillow
            _SUPPORTED_MIMES = {"image/png", "image/jpeg", "image/gif", "image/webp"}
            if mime_type not in _SUPPORTED_MIMES:
                try:
                    import io
                    from PIL import Image
                    img = Image.open(io.BytesIO(image_bytes))
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    image_bytes = buf.getvalue()
                    mime_type = "image/png"
                except Exception as conv_err:
                    logger.warning(
                        "vision_image_conversion_failed",
                        original_mime=mime_type,
                        error=str(conv_err),
                    )
                    return "[Image: format not supported for captioning]"

            b64 = base64.b64encode(image_bytes).decode("utf-8")
            data_url = f"data:{mime_type};base64,{b64}"

            prompt = _CAPTION_PROMPT
            if context:
                prompt += f"\n\nDocument context: {context}"

            response = await client.chat.completions.create(
                model=self._model,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }],
                max_tokens=self._max_tokens,
                temperature=0.2,
            )

            caption = response.choices[0].message.content or ""
            logger.info(
                "vision_caption_generated",
                model=self._model,
                caption_length=len(caption),
                input_tokens=response.usage.prompt_tokens if response.usage else 0,
                output_tokens=response.usage.completion_tokens if response.usage else 0,
            )
            return caption.strip()

        except Exception as e:
            logger.warning(
                "vision_caption_failed",
                error=str(e),
                error_type=type(e).__name__,
            )
            return "[Image: captioning unavailable]"

    async def caption_images_batch(
        self,
        images: List[Tuple[bytes, str]],
        context: str = "",
    ) -> List[str]:
        """Caption multiple images concurrently with rate limiting.

        Args:
            images: List of (image_bytes, mime_type) tuples
            context: Optional document context

        Returns:
            List of captions in same order as input
        """
        if not images:
            return []

        semaphore = asyncio.Semaphore(_MAX_CONCURRENT_CAPTIONS)

        async def _caption_with_limit(img_bytes: bytes, mime: str) -> str:
            async with semaphore:
                return await self.caption_image(img_bytes, mime, context)

        tasks = [
            _caption_with_limit(img_bytes, mime)
            for img_bytes, mime in images
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        captions = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.warning(
                    "vision_batch_caption_failed",
                    index=i,
                    error=str(result),
                )
                captions.append("[Image: captioning unavailable]")
            else:
                captions.append(result)

        logger.info(
            "vision_batch_complete",
            total=len(images),
            successful=sum(1 for c in captions if "unavailable" not in c),
        )
        return captions

    async def _caption_image_gemini(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        context: str = "",
    ) -> str:
        """Caption an image using Gemini vision (feature-flagged alternative)."""
        try:
            from app.platform.llm.gemini_provider import GeminiProvider
            from app.platform.llm.protocol import Message

            provider = GeminiProvider(api_key=self._api_key, model=self._gemini_model)
            b64 = base64.b64encode(image_bytes).decode("utf-8")
            data_url = f"data:{mime_type};base64,{b64}"
            prompt = _CAPTION_PROMPT
            if context:
                prompt += f"\n\nDocument context: {context}"

            msg = Message.user_with_images(prompt, [data_url])
            response = await provider.generate([msg], temperature=0.2, max_tokens=self._max_tokens)
            return response.content.strip()
        except Exception as e:
            logger.warning("gemini_vision_caption_failed", error=str(e))
            return "[Image: captioning unavailable]"
