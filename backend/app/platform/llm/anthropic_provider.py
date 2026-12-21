"""
Anthropic LLM provider implementation.

Cloud LLM provider using Anthropic Claude API.
"""

from __future__ import annotations

import logging
import time
from typing import AsyncIterator, List, Optional, Dict, Any

import httpx

from app.platform.llm.protocol import Message, LLMResponse
from app.platform.llm.protocol import Message, LLMResponse
from app.platform.exceptions import ExternalServiceError

from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
    retry_if_exception,
)

def _should_retry_error(e: BaseException) -> bool:
    """Retry on connection errors, 429s, and 5xx errors."""
    if isinstance(e, ExternalServiceError):
        msg = str(e)
        if "Connection error" in msg:
            return True
        if "429" in msg or "API error: 5" in msg:
            return True
    return False

RETRY_DECORATOR = retry(
    wait=wait_random_exponential(multiplier=1, max=120),
    stop=stop_after_attempt(10),
    retry=retry_if_exception(_should_retry_error),
    reraise=True,
)

logger = logging.getLogger(__name__)


class AnthropicProvider:
    """
    Anthropic Claude LLM provider implementation.

    Features:
    - Claude model inference
    - Streaming support
    - System prompt handling
    - Extended context windows
    """

    ANTHROPIC_VERSION = "2023-06-01"

    def __init__(
        self,
        api_key: str,
        model: str = "claude-3-sonnet-20240229",
        base_url: str = "https://api.anthropic.com",
        timeout: int = 60,
    ):
        """
        Initialize Anthropic provider.

        Args:
            api_key: Anthropic API key
            model: Default model for generation
            base_url: API base URL
            timeout: Request timeout in seconds
        """
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    @property
    def model_name(self) -> str:
        """Get the model name."""
        return self._model

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=httpx.Timeout(self._timeout),
                headers={
                    "x-api-key": self._api_key,
                    "anthropic-version": self.ANTHROPIC_VERSION,
                    "Content-Type": "application/json",
                },
            )
        return self._client

    def _prepare_messages(
        self,
        messages: List[Message],
    ) -> tuple[Optional[str], List[Dict[str, str]]]:
        """
        Prepare messages for Anthropic API.

        Anthropic handles system messages separately.
        """
        system_message = None
        anthropic_messages = []

        for msg in messages:
            if msg.role == "system":
                system_message = msg.content
            else:
                anthropic_messages.append({
                    "role": msg.role,
                    "content": msg.content,
                })

        return system_message, anthropic_messages

    @RETRY_DECORATOR
    async def generate(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        stop: Optional[List[str]] = None,
        model: Optional[str] = None,
        **kwargs,
    ) -> LLMResponse:
        """Generate a response from Anthropic."""
        if not self._api_key:
            raise ExternalServiceError("Anthropic", "API key not configured")

        client = await self._get_client()
        start_time = time.time()

        system_message, anthropic_messages = self._prepare_messages(messages)
        model_name = model or self._model

        request_body: Dict[str, Any] = {
            "model": model_name,
            "messages": anthropic_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        if system_message:
            request_body["system"] = system_message

        if stop:
            request_body["stop_sequences"] = stop

        try:
            response = await client.post(
                "/v1/messages",
                json=request_body,
            )
            response.raise_for_status()
            data = response.json()

            latency_ms = int((time.time() - start_time) * 1000)

            # Extract content from response
            content = ""
            if data.get("content"):
                for block in data["content"]:
                    if block.get("type") == "text":
                        content += block.get("text", "")

            usage = data.get("usage", {})

            return LLMResponse(
                content=content,
                model=data["model"],
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                total_tokens=usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
                finish_reason=data.get("stop_reason", "end_turn"),
                latency_ms=latency_ms,
                metadata={
                    "id": data.get("id"),
                    "type": data.get("type"),
                },
            )

        except httpx.HTTPStatusError as e:
            error_body = e.response.text
            logger.error(f"Anthropic API error: {e.response.status_code} - {error_body}")
            raise ExternalServiceError("Anthropic", f"API error: {e.response.status_code}")
        except httpx.RequestError as e:
            logger.error(f"Anthropic connection error: {e}")
            raise ExternalServiceError("Anthropic", f"Connection error: {e}")

    @RETRY_DECORATOR
    async def generate_stream(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        stop: Optional[List[str]] = None,
        model: Optional[str] = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        """Stream response tokens from Anthropic."""
        if not self._api_key:
            raise ExternalServiceError("Anthropic", "API key not configured")

        client = await self._get_client()

        system_message, anthropic_messages = self._prepare_messages(messages)
        model_name = model or self._model

        request_body: Dict[str, Any] = {
            "model": model_name,
            "messages": anthropic_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }

        if system_message:
            request_body["system"] = system_message

        if stop:
            request_body["stop_sequences"] = stop

        try:
            async with client.stream(
                "POST",
                "/v1/messages",
                json=request_body,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data_str = line[6:]
                        import json
                        try:
                            data = json.loads(data_str)
                            if data.get("type") == "content_block_delta":
                                delta = data.get("delta", {})
                                if delta.get("type") == "text_delta":
                                    yield delta.get("text", "")
                            elif data.get("type") == "message_stop":
                                break
                        except json.JSONDecodeError:
                            continue

        except httpx.HTTPStatusError as e:
            logger.error(f"Anthropic streaming error: {e.response.status_code}")
            raise ExternalServiceError("Anthropic", f"API error: {e.response.status_code}")
        except httpx.RequestError as e:
            logger.error(f"Anthropic connection error: {e}")
            raise ExternalServiceError("Anthropic", f"Connection error: {e}")

    async def get_embeddings(
        self,
        texts: List[str],
        model: Optional[str] = None,
    ) -> List[List[float]]:
        """
        Get embeddings.

        Note: Anthropic doesn't provide an embeddings API.
        This raises an error directing users to use another provider.
        """
        raise ExternalServiceError(
            "Anthropic",
            "Anthropic doesn't provide embeddings. Use OpenAI for embeddings."
        )

    async def health_check(self) -> bool:
        """Check if Anthropic is available."""
        if not self._api_key:
            return False
        try:
            # Anthropic doesn't have a simple health endpoint,
            # so we'll try a minimal request
            client = await self._get_client()
            response = await client.post(
                "/v1/messages",
                json={
                    "model": self._model,
                    "max_tokens": 1,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            return response.status_code in (200, 400)  # 400 = rate limit, but API is up
        except Exception as e:
            logger.warning(f"Anthropic health check failed: {e}")
            return False

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None
