"""Tests for dependencies.py reading config from settings.

Validates that the DI hub (dependencies.py) reads previously-hardcoded
values from get_settings() and passes them to component constructors.
"""

from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Patch target: dependencies.py uses lazy import `from app.platform.config import get_settings`
# inside function bodies, so we patch the source module.
PATCH_GET_SETTINGS = "app.platform.config.get_settings"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_mock_settings(**overrides):
    """Create a mock settings object with sensible defaults + overrides."""
    defaults = {
        "rag_context_max_tokens": 4000,
        "rag_context_diversity_threshold": 0.8,
        "rag_synthesizer_temperature": 0.7,
        "rag_synthesizer_max_tokens": 1000,
        "rag_semantic_cache_threshold": 0.95,
        "rag_semantic_cache_max_entries": 1000,
        "rag_semantic_cache_ttl_hours": 24,
        "rag_query_expansion_count": 2,
        "rag_multi_hop_per_query_top_k": 5,
        "rag_multi_hop_followup_temperature": 0.3,
        "rag_guardrail_min_citation_coverage": 0.3,
        "rag_guardrail_min_keyword_overlap": 0.2,
        "rag_retriever_fetch_multiplier": 2,
        "rag_max_hops": 3,
        "rag_auto_optimize_enabled": True,
        "rag_query_router_use_llm": True,
        "rag_router_confidence_threshold": 0.8,
        "cache_enabled": False,
        "cache_default_ttl": 300,
    }
    defaults.update(overrides)
    mock = MagicMock()
    for k, v in defaults.items():
        setattr(mock, k, v)
    return mock


# ---------------------------------------------------------------------------
# Tests: Context Builder
# ---------------------------------------------------------------------------

class TestContextBuilderDI:
    """Verify get_adaptive_context_builder reads from settings."""

    @pytest.mark.asyncio
    async def test_context_builder_uses_settings_max_tokens(self):
        """AdaptiveContextBuilder receives max_tokens from settings."""
        mock_settings = make_mock_settings(rag_context_max_tokens=8000)

        with patch(PATCH_GET_SETTINGS, return_value=mock_settings):
            from app.business.rag.dependencies import get_adaptive_context_builder
            builder = await get_adaptive_context_builder()
            assert builder._max_tokens == 8000

    @pytest.mark.asyncio
    async def test_context_builder_uses_settings_diversity(self):
        """AdaptiveContextBuilder receives diversity_threshold from settings."""
        mock_settings = make_mock_settings(rag_context_diversity_threshold=0.9)

        with patch(PATCH_GET_SETTINGS, return_value=mock_settings):
            from app.business.rag.dependencies import get_adaptive_context_builder
            builder = await get_adaptive_context_builder()
            assert builder._diversity_threshold == 0.9


# ---------------------------------------------------------------------------
# Tests: Semantic Cache
# ---------------------------------------------------------------------------

class TestSemanticCacheDI:
    """Verify get_semantic_cache reads from settings."""

    def test_semantic_cache_uses_settings_threshold(self):
        """SemanticCache receives threshold from settings."""
        import app.business.rag.dependencies as deps
        # Reset singleton so it re-creates with new settings
        deps._semantic_cache_instance = None

        mock_settings = make_mock_settings(rag_semantic_cache_threshold=0.90)

        with patch(PATCH_GET_SETTINGS, return_value=mock_settings):
            cache = deps.get_semantic_cache()
            assert cache.threshold == 0.90

        # Clean up singleton
        deps._semantic_cache_instance = None

    def test_semantic_cache_uses_settings_max_entries(self):
        """SemanticCache receives max_entries from settings."""
        import app.business.rag.dependencies as deps
        deps._semantic_cache_instance = None

        mock_settings = make_mock_settings(rag_semantic_cache_max_entries=500)

        with patch(PATCH_GET_SETTINGS, return_value=mock_settings):
            cache = deps.get_semantic_cache()
            assert cache.max_entries == 500

        deps._semantic_cache_instance = None

    def test_semantic_cache_uses_settings_ttl(self):
        """SemanticCache receives ttl_hours from settings."""
        import app.business.rag.dependencies as deps
        deps._semantic_cache_instance = None

        mock_settings = make_mock_settings(rag_semantic_cache_ttl_hours=48)

        with patch(PATCH_GET_SETTINGS, return_value=mock_settings):
            cache = deps.get_semantic_cache()
            assert cache.ttl == timedelta(hours=48)

        deps._semantic_cache_instance = None


# ---------------------------------------------------------------------------
# Tests: Strategy Factory (QueryOptimizer)
# ---------------------------------------------------------------------------

class TestStrategyFactoryDI:
    """Verify get_initialized_strategy_factory reads expansion_count from settings."""

    @pytest.mark.asyncio
    async def test_strategy_factory_uses_expansion_count(self):
        """QueryOptimizer receives expansion_count from settings."""
        mock_settings = make_mock_settings(rag_query_expansion_count=4)

        with patch(PATCH_GET_SETTINGS, return_value=mock_settings), \
             patch("app.business.rag.dependencies.Retriever"), \
             patch("app.business.rag.dependencies.AdaptiveContextBuilder"), \
             patch("app.business.rag.dependencies.Synthesizer"), \
             patch("app.business.rag.dependencies.EnhancedCitationExtractor"), \
             patch("app.business.rag.dependencies.get_prompt_factory"), \
             patch("app.business.rag.dependencies.QueryOptimizer") as MockQO, \
             patch("app.business.rag.dependencies.initialize_strategy_factory"):

            from app.business.rag.dependencies import get_initialized_strategy_factory
            mock_search = AsyncMock()
            mock_llm = AsyncMock()

            # Call directly (FastAPI Depends are just default values)
            await get_initialized_strategy_factory(mock_search, mock_llm)

            # Verify QueryOptimizer was called with expansion_count from settings
            MockQO.assert_called_once()
            call_kwargs = MockQO.call_args
            assert call_kwargs.kwargs.get("expansion_count") == 4

    @pytest.mark.asyncio
    async def test_strategy_factory_passes_context_settings(self):
        """AdaptiveContextBuilder receives settings via strategy factory."""
        mock_settings = make_mock_settings(
            rag_context_max_tokens=6000,
            rag_context_diversity_threshold=0.7,
            rag_multi_document_grouping=True,
            rag_multi_doc_max_token_share=0.7,
            rag_summary_max_display_chars=200,
        )

        with patch(PATCH_GET_SETTINGS, return_value=mock_settings), \
             patch("app.business.rag.dependencies.Retriever"), \
             patch("app.business.rag.dependencies.AdaptiveContextBuilder") as MockACB, \
             patch("app.business.rag.dependencies.Synthesizer"), \
             patch("app.business.rag.dependencies.EnhancedCitationExtractor"), \
             patch("app.business.rag.dependencies.get_prompt_factory"), \
             patch("app.business.rag.dependencies.QueryOptimizer"), \
             patch("app.business.rag.dependencies.initialize_strategy_factory"):

            from app.business.rag.dependencies import get_initialized_strategy_factory
            await get_initialized_strategy_factory(AsyncMock(), AsyncMock())

            MockACB.assert_called_once_with(
                max_tokens=6000,
                diversity_threshold=0.7,
                enable_multi_doc_grouping=True,
                max_token_share=0.7,
                summary_max_display_chars=200,
            )
