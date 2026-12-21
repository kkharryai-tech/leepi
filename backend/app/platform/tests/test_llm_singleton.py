"""
Tests for LLM provider singleton cache.

Verifies that get_llm_provider() returns the same instance for identical
config (provider + mode + model) so that httpx.AsyncClient connections
are reused instead of creating a new TCP pool per request.
"""

import pytest


class TestLLMProviderSingleton:
    """Tests for LLM provider caching."""

    def setup_method(self):
        """Reset provider cache before each test."""
        from app.platform.llm.factory import reset_provider_cache
        reset_provider_cache()

    def teardown_method(self):
        """Reset provider cache after each test."""
        from app.platform.llm.factory import reset_provider_cache
        reset_provider_cache()

    def test_same_config_returns_same_instance(self):
        """Same (provider, mode, model) must return the same object."""
        from app.platform.llm.factory import get_llm_provider

        p1 = get_llm_provider(provider="groq", mode="smart")
        p2 = get_llm_provider(provider="groq", mode="smart")

        assert p1 is p2, (
            "get_llm_provider() returned different instances for same config — "
            "this creates a new httpx.AsyncClient per request"
        )

    def test_different_mode_returns_different_instance(self):
        """Different modes must return different providers."""
        from app.platform.llm.factory import get_llm_provider

        smart = get_llm_provider(provider="groq", mode="smart")
        fast = get_llm_provider(provider="groq", mode="fast")

        assert smart is not fast

    def test_different_provider_returns_different_instance(self):
        """Different providers must return different instances."""
        from app.platform.llm.factory import get_llm_provider

        groq = get_llm_provider(provider="groq", mode="smart")
        openai = get_llm_provider(provider="openai", mode="smart")

        assert groq is not openai

    def test_many_calls_same_config_returns_same_instance(self):
        """Simulate per-request DI — all must return same instance."""
        from app.platform.llm.factory import get_llm_provider

        instances = [
            get_llm_provider(provider="groq", mode="smart")
            for _ in range(50)
        ]
        first = instances[0]

        for i, inst in enumerate(instances):
            assert inst is first, f"Call {i} returned a different instance"

    def test_reset_provider_cache_clears_singleton(self):
        """reset_provider_cache() must allow fresh instances."""
        from app.platform.llm.factory import get_llm_provider, reset_provider_cache

        p1 = get_llm_provider(provider="groq", mode="smart")
        reset_provider_cache()
        p2 = get_llm_provider(provider="groq", mode="smart")

        assert p1 is not p2

    def test_explicit_api_key_bypasses_cache(self):
        """Explicit api_key override must NOT use cached instance.

        When a caller passes a custom api_key, they expect a provider
        configured with that specific key, not the cached default.
        """
        from app.platform.llm.factory import get_llm_provider

        default = get_llm_provider(provider="groq", mode="smart")
        custom = get_llm_provider(
            provider="groq", mode="smart", api_key="custom-key-123"
        )

        assert default is not custom

    def test_explicit_model_override_bypasses_cache(self):
        """Explicit model override must NOT use cached instance."""
        from app.platform.llm.factory import get_llm_provider

        default = get_llm_provider(provider="groq", mode="smart")
        custom = get_llm_provider(
            provider="groq", mode="smart", model="custom-model-xyz"
        )

        assert default is not custom
