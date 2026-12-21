"""
OpenAI LLM provider implementation.

Cloud LLM provider using OpenAI API.
"""

import logging
import time
from typing import AsyncIterator, List, Optional, Dict, Any

import httpx

from app.platform.llm.protocol import Message, LLMResponse
from app.platform.exceptions import ExternalServiceError

from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
    retry_if_exception,
    before_sleep_log,
)

def _should_retry_error(e: BaseException) -> bool:
    """Retry on connection errors, 429s, and 5xx errors."""
    if isinstance(e, ExternalServiceError):
        msg = str(e)
        if "Connection error" in msg:
            return True
        # Relaxed check for 429/5xx
        if "429" in msg or "API error: 5" in msg:
            return True
    return False

logger = logging.getLogger(__name__)

RETRY_DECORATOR = retry(
    wait=wait_random_exponential(multiplier=1, max=20),
    stop=stop_after_attempt(5),
    retry=retry_if_exception(_should_retry_error),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)


class OpenAIProvider:
    """
    OpenAI LLM provider implementation.

    Features:
    - GPT model inference
    - Streaming support
    - Embedding generation
    - Function calling support
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4-turbo-preview",
        embedding_model: str = "text-embedding-3-large",
        embedding_dimensions: Optional[int] = None,
        base_url: str = "https://api.openai.com/v1",
        timeout: int = 60,
    ):
        """
        Initialize OpenAI provider.

        Args:
            api_key: OpenAI API key
            model: Default model for generation
            embedding_model: Model for embeddings
            base_url: API base URL (for Azure or proxies)
            timeout: Request timeout in seconds
        """
        self._api_key = api_key
        self._model = model
        self._embedding_model = embedding_model
        self._embedding_dimensions = embedding_dimensions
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
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
            )
        return self._client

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
        """Generate a response from OpenAI."""
        if not self._api_key:
            raise ExternalServiceError("OpenAI", "API key not configured")

        client = await self._get_client()
        start_time = time.time()

        openai_messages = [msg.to_dict() for msg in messages]
        model_name = model or self._model

        request_body: Dict[str, Any] = {
            "model": model_name,
            "messages": openai_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if stop:
            request_body["stop"] = stop

        # Add optional parameters
        if "functions" in kwargs:
            request_body["functions"] = kwargs["functions"]
        if "function_call" in kwargs:
            request_body["function_call"] = kwargs["function_call"]
        if "response_format" in kwargs:
            request_body["response_format"] = kwargs["response_format"]

        try:
            response = await client.post(
                "/chat/completions",
                json=request_body,
            )
            response.raise_for_status()
            data = response.json()

            latency_ms = int((time.time() - start_time) * 1000)
            choice = data["choices"][0]
            usage = data.get("usage", {})

            return LLMResponse(
                content=choice["message"]["content"],
                model=data["model"],
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
                finish_reason=choice.get("finish_reason", "stop"),
                latency_ms=latency_ms,
                metadata={
                    "id": data.get("id"),
                    "created": data.get("created"),
                },
            )

        except httpx.HTTPStatusError as e:
            error_body = e.response.text
            logger.error(f"OpenAI API error: {e.response.status_code} - {error_body}")
            # Include truncated error body so callers can diagnose (e.g., model
            # deprecated, invalid param). Previously only status code propagated.
            detail = error_body[:200] if error_body else ""
            raise ExternalServiceError(
                "OpenAI", f"API error: {e.response.status_code} - {detail}"
            )
        except httpx.RequestError as e:
            logger.error(f"OpenAI connection error: {e}")
            raise ExternalServiceError("OpenAI", f"Connection error: {e}")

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
        """Stream response tokens from OpenAI."""
        if not self._api_key:
            raise ExternalServiceError("OpenAI", "API key not configured")

        client = await self._get_client()

        openai_messages = [msg.to_dict() for msg in messages]
        model_name = model or self._model

        request_body: Dict[str, Any] = {
            "model": model_name,
            "messages": openai_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        if stop:
            request_body["stop"] = stop

        try:
            async with client.stream(
                "POST",
                "/chat/completions",
                json=request_body,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data_str = line[6:]
                        if data_str == "[DONE]":
                            break
                        import json
                        data = json.loads(data_str)
                        if "choices" in data and data["choices"]:
                            delta = data["choices"][0].get("delta", {})
                            if "content" in delta:
                                yield delta["content"]

        except httpx.HTTPStatusError as e:
            error_body = e.response.text
            logger.error(f"OpenAI streaming error: {e.response.status_code} - {error_body}")
            detail = error_body[:200] if error_body else ""
            raise ExternalServiceError(
                "OpenAI", f"API error: {e.response.status_code} - {detail}"
            )
        except httpx.RequestError as e:
            logger.error(f"OpenAI connection error: {e}")
            raise ExternalServiceError("OpenAI", f"Connection error: {e}")

    @RETRY_DECORATOR
    async def get_embeddings(
        self,
        texts: List[str],
        model: Optional[str] = None,
    ) -> List[List[float]]:
        """Get embeddings using OpenAI."""
        if not self._api_key:
            raise ExternalServiceError("OpenAI", "API key not configured")

        client = await self._get_client()
        model_name = model or self._embedding_model

        try:
            json_body = {
                "model": model_name,
                "input": texts,
            }
            if self._embedding_dimensions is not None:
                json_body["dimensions"] = self._embedding_dimensions

            response = await client.post("/embeddings", json=json_body)
            response.raise_for_status()
            data = response.json()

            # Sort by index to maintain order
            sorted_data = sorted(data["data"], key=lambda x: x["index"])
            return [item["embedding"] for item in sorted_data]

        except httpx.HTTPStatusError as e:
            error_body = e.response.text
            logger.error(f"OpenAI embeddings error: {e.response.status_code} body={error_body}")
            detail = error_body[:200] if error_body else ""
            raise ExternalServiceError(
                "OpenAI", f"API error: {e.response.status_code} - {detail}"
            )
        except httpx.RequestError as e:
            logger.error(f"OpenAI connection error: {e}")
            raise ExternalServiceError("OpenAI", f"Connection error: {e}")

    async def health_check(self) -> bool:
        """Check if OpenAI is available."""
        if not self._api_key:
            return False
        try:
            client = await self._get_client()
            response = await client.get("/models")
            return response.status_code == 200
        except Exception as e:
            logger.warning(f"OpenAI health check failed: {e}")
            return False

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None
