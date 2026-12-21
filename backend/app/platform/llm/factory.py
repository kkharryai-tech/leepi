"""
LLM provider factory.

Creates the appropriate LLM provider based on configuration.
Caches provider instances by (provider, mode, model) to reuse
httpx.AsyncClient TCP connections across requests.
"""

import logging
from functools import lru_cache
from typing import Dict, Optional

from app.platform.config import get_settings
from app.platform.llm.protocol import ILLMProvider
from app.platform.llm.openai_provider import OpenAIProvider
from app.platform.llm.anthropic_provider import AnthropicProvider

logger = logging.getLogger(__name__)

# Singleton cache — same (provider, mode, model) returns the same instance
# so that httpx.AsyncClient TCP connections are reused across requests.
_provider_cache: Dict[str, ILLMProvider] = {}


def get_llm_provider(
    provider: Optional[str] = None,
    mode: str = "smart",
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    embedding_model: Optional[str] = None,
    timeout: int = 60,
) -> ILLMProvider:
    """
    Factory function to get the appropriate LLM provider.

    Returns cached instances for identical (provider, mode, model) configs
    so that httpx.AsyncClient connections are reused. Explicit api_key or
    model overrides bypass the cache (caller expects a custom-configured
    provider).

    All parameters are explicit — no **kwargs. This is critical because
    FastAPI's Depends() introspects function signatures, and **kwargs is
    interpreted as a required query parameter on WebSocket endpoints,
    causing silent HTTP 403 failures (see Feb 17 WS fix).

    Args:
        provider: Provider name override (openai, anthropic, groq, gemini).
            Defaults to settings.llm_provider.
        mode: "fast" or "smart" — determines model tier for Groq.
        model: Explicit model name override. If None, selected by mode.
        api_key: Provider API key override. If None, uses settings default.
        embedding_model: OpenAI embedding model override. If None, uses settings.
        timeout: Request timeout in seconds. Default 60.

    Returns:
        Configured LLM provider instance.
    """
    settings = get_settings()
    provider_name = provider or settings.llm_provider

    # Resolve the actual model name for cache key
    resolved_model = model
    if not resolved_model and provider_name == "groq":
        if mode == "fast":
            resolved_model = settings.groq_fast_model
        else:
            resolved_model = settings.groq_smart_model
    elif not resolved_model and provider_name == "gemini":
        if mode == "smart":
            resolved_model = settings.gemini_pro_model
        else:
            resolved_model = settings.gemini_model

    # Bypass cache when caller passes explicit overrides — they expect
    # a provider configured with that specific key/model, not the default.
    caller_passed_api_key = api_key is not None
    caller_passed_model = model is not None
    use_cache = not caller_passed_api_key and not caller_passed_model

    if use_cache:
        cache_key = f"{provider_name}:{mode}:{resolved_model}"
        if cache_key in _provider_cache:
            return _provider_cache[cache_key]

    logger.debug(f"Creating LLM provider: {provider_name}, mode: {mode}")

    # Log fast tier usage
    if not model and provider_name == "groq" and mode == "fast":
        logger.info(f"Using Fast Tier model: {resolved_model}")

    # Create the base provider
    if provider_name == "openai":
        llm = OpenAIProvider(
            api_key=api_key or settings.openai_api_key,
            model=resolved_model or settings.openai_model,
            embedding_model=embedding_model if embedding_model is not None else settings.openai_embedding_model,
            embedding_dimensions=settings.openai_embedding_dimensions,
            timeout=timeout,
        )
    elif provider_name == "anthropic":
        llm = AnthropicProvider(
            api_key=api_key or settings.anthropic_api_key,
            model=resolved_model or settings.anthropic_model,
            timeout=timeout,
        )
    elif provider_name == "groq":
        llm = OpenAIProvider(
            api_key=api_key or settings.groq_api_key,
            model=resolved_model or settings.groq_model,
            embedding_model=None,
            base_url="https://api.groq.com/openai/v1",
            timeout=timeout,
        )
    elif provider_name == "gemini":
        from app.platform.llm.gemini_provider import GeminiProvider
        llm = GeminiProvider(
            api_key=api_key or settings.gemini_api_key,
            model=resolved_model or settings.gemini_model,
            timeout=timeout,
        )
    else:
        raise ValueError(f"Unknown LLM provider: {provider_name}")

    # Wrap with tracing if enabled
    if settings.langfuse_enabled:
        from app.platform.llm.traced_provider import TracedLLMProvider
        llm = TracedLLMProvider(llm, trace_name=f"{provider_name}-{mode}")
        logger.debug(f"Wrapped {provider_name} provider with Langfuse tracing")

    # Cache for reuse (only default-config providers)
    if use_cache:
        _provider_cache[cache_key] = llm

    return llm


def reset_provider_cache() -> None:
    """Reset the provider singleton cache.

    Used for test isolation — allows tests to get fresh instances.
    """
    _provider_cache.clear()


def get_fast_llm_provider(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: int = 60,
) -> ILLMProvider:
    """Get the Fast Tier LLM provider (e.g. 8B model)."""
    return get_llm_provider(
        provider=provider, mode="fast", model=model,
        api_key=api_key, timeout=timeout,
    )


def get_smart_llm_provider(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: int = 60,
) -> ILLMProvider:
    """Get the Smart Tier LLM provider (e.g. 70B model)."""
    return get_llm_provider(
        provider=provider, mode="smart", model=model,
        api_key=api_key, timeout=timeout,
    )


@lru_cache
def get_default_llm_provider() -> ILLMProvider:
    """
    Get cached default LLM provider.

    Use this for the most common case of needing a single
    provider instance throughout the application.
    """
    return get_llm_provider()
