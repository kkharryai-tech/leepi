"""Tests for query optimizer and query router reading config from settings.

Validates that get_query_optimizer and get_query_router in dependencies.py
read expansion_count, confidence_threshold, etc. from settings.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

PATCH_GET_SETTINGS = "app.platform.config.get_settings"


def make_mock_settings(**overrides):
    """Create a mock settings object with sensible defaults + overrides."""
    defaults = {
        "rag_query_expansion_count": 2,
        "rag_query_router_use_llm": True,
        "rag_router_confidence_threshold": 0.8,
    }
    defaults.update(overrides)
    mock = MagicMock()
    for k, v in defaults.items():
        setattr(mock, k, v)
    return mock


class TestQueryOptimizerDI:
    """Verify get_query_optimizer reads expansion_count from settings."""

    @pytest.mark.asyncio
    async def test_query_optimizer_uses_settings_expansion_count(self):
        """QueryOptimizer receives expansion_count from settings."""
        mock_settings = make_mock_settings(rag_query_expansion_count=4)

        with patch(PATCH_GET_SETTINGS, return_value=mock_settings):
            from app.business.rag.dependencies import get_query_optimizer
            optimizer = await get_query_optimizer(llm_provider=AsyncMock())
            assert optimizer._expansion_count == 4


class TestQueryRouterDI:
    """Verify get_query_router reads from settings."""

    @pytest.mark.asyncio
    async def test_query_router_uses_settings_confidence_threshold(self):
        """QueryRouter receives confidence_threshold from settings."""
        mock_settings = make_mock_settings(rag_router_confidence_threshold=0.6)

        with patch(PATCH_GET_SETTINGS, return_value=mock_settings):
            from app.business.rag.dependencies import get_query_router
            router = await get_query_router(llm_provider=AsyncMock())
            assert router.confidence_threshold == 0.6

    @pytest.mark.asyncio
    async def test_query_router_uses_settings_use_llm(self):
        """QueryRouter receives use_llm_fallback from settings."""
        mock_settings = make_mock_settings(rag_query_router_use_llm=False)

        with patch(PATCH_GET_SETTINGS, return_value=mock_settings):
            from app.business.rag.dependencies import get_query_router
            router = await get_query_router(llm_provider=AsyncMock())
            assert router.use_llm_fallback is False
