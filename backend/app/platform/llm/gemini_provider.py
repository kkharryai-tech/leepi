"""Gemini LLM provider.

Implements ILLMProvider using the google-genai SDK (google-genai>=1.0.0).

Supports text generation, streaming, and multimodal vision input.

Embeddings are NOT supported here — Qdrant vectors use OpenAI
text-embedding-3-large (1536d) and switching would invalidate the
entire vector store. Embeddings are hardcoded to OpenAI in
rag/dependencies.py and this class reflects that constraint.
"""

from __future__ import annotations

import base64
import logging
import time
from typing import AsyncIterator, List, Optional

from google import genai

from app.platform.llm.protocol import ILLMProvider, LLMResponse, Message

logger = logging.getLogger(__name__)


class GeminiProvider:
    """ILLMProvider implementation backed by Google Gemini.

    Uses the google-genai SDK (replaces deprecated google-generativeai).
    Supports:
    - Text generation and streaming (gemini-2.0-flash, gemini-2.5-pro)
    - Multimodal vision input (base64 images in message content)

    Role mapping (Gemini uses "user"/"model", not "assistant"):
    - "system" → injected as system_instruction in GenerateContentConfig
    - "assistant" → mapped to "model"
    - "user" → unchanged
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
        timeout: int = 60,
    ) -> None:
        self._model_name = model
        self._timeout = timeout
        self._client = genai.Client(api_key=api_key)

    @property
    def model_name(self) -> str:
        return self._model_name

    def _build_contents_and_system(
        self, messages: List[Message]
    ) -> tuple[list, Optional[str]]:
        """Convert Message[] to Gemini content format.

        Returns:
            (contents, system_instruction) tuple.
            system_instruction is extracted from system role messages.
        """
        contents = []
        system_parts: list[str] = []

        for msg in messages:
            if msg.role == "system":
                if isinstance(msg.content, str):
                    system_parts.append(msg.content)
                continue

            role = "model" if msg.role == "assistant" else "user"
            parts = self._build_parts(msg)
            contents.append(genai.types.Content(role=role, parts=parts))

        system_instruction = "\n\n".join(system_parts) if system_parts else None
        return contents, system_instruction

    def _build_parts(self, msg: Message) -> list:
        """Build Gemini Part objects from a Message's content."""
        if isinstance(msg.content, str):
            return [genai.types.Part.from_text(text=msg.content)]

        parts = []
        for block in msg.content:
            if block.get("type") == "text":
                parts.append(genai.types.Part.from_text(text=block["text"]))
            elif block.get("type") == "image_url":
                url = block["image_url"]["url"]
                if url.startswith("data:"):
                    header, b64_data = url.split(",", 1)
                    mime_type = header.split(";")[0].replace("data:", "")
                    raw_bytes = base64.b64decode(b64_data)
                    parts.append(
                        genai.types.Part.from_bytes(data=raw_bytes, mime_type=mime_type)
                    )
                else:
                    parts.append(genai.types.Part.from_uri(file_uri=url, mime_type="image/jpeg"))
        return parts

    def _make_config(
        self,
        temperature: float,
        max_tokens: int,
        stop: Optional[List[str]],
        system_instruction: Optional[str],
    ):
        return genai.types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            stop_sequences=stop or [],
            system_instruction=system_instruction,
        )

    async def generate(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        stop: Optional[List[str]] = None,
        **kwargs,
    ) -> LLMResponse:
        contents, system_instruction = self._build_contents_and_system(messages)
        config = self._make_config(temperature, max_tokens, stop, system_instruction)

        start = time.monotonic()
        response = await self._client.aio.models.generate_content(
            model=self._model_name,
            contents=contents,
            config=config,
        )
        latency_ms = int((time.monotonic() - start) * 1000)

        usage = response.usage_metadata
        return LLMResponse(
            content=response.text or "",
            model=self._model_name,
            input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
            output_tokens=getattr(usage, "candidates_token_count", 0) or 0,
            total_tokens=getattr(usage, "total_token_count", 0) or 0,
            finish_reason="stop",
            latency_ms=latency_ms,
        )

    async def generate_stream(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        stop: Optional[List[str]] = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        contents, system_instruction = self._build_contents_and_system(messages)
        config = self._make_config(temperature, max_tokens, stop, system_instruction)

        async for chunk in self._client.aio.models.generate_content_stream(
            model=self._model_name,
            contents=contents,
            config=config,
        ):
            text = getattr(chunk, "text", "") or ""
            if text:
                yield text

    async def get_embeddings(
        self,
        texts: List[str],
        model: Optional[str] = None,
    ) -> List[List[float]]:
        raise NotImplementedError(
            "GeminiProvider does not support embeddings. "
            "Use OpenAI text-embedding-3-large (hardcoded in rag/dependencies.py) "
            "to preserve existing Qdrant vector dimensions."
        )

    async def health_check(self) -> bool:
        try:
            response = await self._client.aio.models.generate_content(
                model=self._model_name,
                contents=[genai.types.Content(
                    role="user",
                    parts=[genai.types.Part.from_text(text="ping")],
                )],
            )
            return bool(response.text)
        except Exception as e:
            logger.warning(f"Gemini health check failed error={e}")
            return False

    async def close(self) -> None:
        pass
