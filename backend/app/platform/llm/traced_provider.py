"""
Traced LLM Provider wrapper for Langfuse observability.

Provides transparent tracing wrapper that implements ILLMProvider protocol
while capturing all LLM and embedding calls to Langfuse.
"""

import logging
from typing import List, Optional, AsyncIterator

from app.platform.llm.protocol import ILLMProvider, Message, LLMResponse

logger = logging.getLogger(__name__)


class TracedLLMProvider:
    """
    Transparent wrapper implementing ILLMProvider with Langfuse tracing.

    This wrapper intercepts all LLM provider calls and sends traces to Langfuse
    for debugging latency, quality, and cost. It implements the exact same
    interface as the underlying provider, making it a drop-in replacement.

    Safety features:
    - Only wraps generate() and get_embeddings() (NOT generate_stream())
    - Streaming chat preserved by pass-through unwrapped generator
    - Error handling ensures tracing failures don't crash the app
    - No-op when Langfuse disabled via settings

    Args:
        inner: The underlying ILLMProvider to wrap
        trace_name: Name prefix for traces (e.g., "groq", "openai")
    """

    def __init__(self, inner: ILLMProvider, trace_name: str = "llm"):
        self._inner = inner
        self._trace_name = trace_name

    @property
    def model_name(self) -> str:
        """Pass through model name from underlying provider."""
        return self._inner.model_name

    async def generate(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        stop: Optional[List[str]] = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Generate non-streaming response with tracing.

        This method is SAFE to wrap with @observe decorator because it returns
        a regular coroutine, not an async generator.
        """
        from app.platform.config import get_settings
        settings = get_settings()

        if not settings.langfuse_enabled:
            # Fast path: no tracing overhead when disabled
            return await self._inner.generate(messages, temperature, max_tokens, stop, **kwargs)

        try:
            from langfuse.decorators import langfuse_context, observe

            # Manually apply @observe decorator logic
            @observe(as_type="generation")
            async def _traced_generate():
                try:
                    # Update observation with model metadata
                    langfuse_context.update_current_observation(
                        model=self._inner.model_name,
                        metadata={
                            "trace_name": self._trace_name,
                            "temperature": temperature,
                            "max_tokens": max_tokens,
                            "message_count": len(messages),
                        },
                    )

                    # Call underlying provider
                    response = await self._inner.generate(messages, temperature, max_tokens, stop, **kwargs)

                    # Update observation with token usage
                    langfuse_context.update_current_observation(
                        usage={
                            "input": response.input_tokens,
                            "output": response.output_tokens,
                            "total": response.total_tokens,
                        },
                    )

                    return response

                except Exception as e:
                    # Log error to trace
                    langfuse_context.update_current_observation(
                        level="ERROR",
                        status_message=str(e),
                    )
                    raise

            return await _traced_generate()

        except ImportError:
            logger.warning("langfuse_import_failed message='Falling back to unwrapped generate()'")
            return await self._inner.generate(messages, temperature, max_tokens, stop, **kwargs)
        except Exception as e:
            logger.error(f"tracing_failed error={str(e)} error_type={type(e).__name__}")
            # Fall back to unwrapped call if tracing fails
            return await self._inner.generate(messages, temperature, max_tokens, stop, **kwargs)

    async def generate_stream(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        stop: Optional[List[str]] = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        """
        Stream response tokens - NO DECORATOR due to async generator bug.

        CRITICAL: This method is explicitly NOT wrapped with @observe decorator
        because Langfuse has a known bug (Issue #7226) where it cannot properly
        wrap async generators. Wrapping would break WebSocket streaming chat.

        The method passes through unwrapped to preserve streaming functionality.
        TODO: Add manual tracing when Langfuse fixes the async generator bug.

        Yields:
            Response tokens as they're generated
        """
        async for token in self._inner.generate_stream(messages, temperature, max_tokens, stop, **kwargs):
            yield token

    async def get_embeddings(
        self,
        texts: List[str],
        model: Optional[str] = None,
    ) -> List[List[float]]:
        """
        Get embeddings with tracing.

        This method is SAFE to wrap because it returns a regular coroutine.
        """
        from app.platform.config import get_settings
        settings = get_settings()

        if not settings.langfuse_enabled:
            # Fast path: no tracing overhead when disabled
            return await self._inner.get_embeddings(texts, model)

        try:
            from langfuse.decorators import langfuse_context, observe

            # Manually apply @observe decorator logic
            @observe(name="embedding")
            async def _traced_embeddings():
                try:
                    # Update observation with metadata
                    langfuse_context.update_current_observation(
                        metadata={
                            "text_count": len(texts),
                            "model": model or self._inner.model_name,
                            "trace_name": f"{self._trace_name}_embedding",
                        },
                    )

                    # Call underlying provider
                    result = await self._inner.get_embeddings(texts, model)

                    return result

                except Exception as e:
                    # Log error to trace
                    langfuse_context.update_current_observation(
                        level="ERROR",
                        status_message=str(e),
                    )
                    raise

            return await _traced_embeddings()

        except ImportError:
            logger.warning("langfuse_import_failed message='Falling back to unwrapped get_embeddings()'")
            return await self._inner.get_embeddings(texts, model)
        except Exception as e:
            logger.error(f"tracing_failed error={str(e)} error_type={type(e).__name__}")
            # Re-raise client errors (400/401/403) — retrying won't help
            error_msg = str(e)
            if "API error: 4" in error_msg and "429" not in error_msg:
                raise
            # Fall back to unwrapped call if tracing fails (transient errors)
            return await self._inner.get_embeddings(texts, model)

    async def health_check(self) -> bool:
        """Pass through health check (no tracing needed)."""
        return await self._inner.health_check()

    async def close(self) -> None:
        """Pass through close (no tracing needed)."""
        await self._inner.close()
