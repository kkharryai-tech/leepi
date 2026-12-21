"""Tests for hybrid search engine reading rrf_k from settings.

Validates that SearchEngineFactory passes rrf_k and fetch_multiplier
from settings to HybridSearchEngine constructor.
"""

from unittest.mock import MagicMock, patch

import pytest

PATCH_GET_SETTINGS = "app.business.search.engines.factory.get_settings"


def make_mock_settings(**overrides):
    """Create a mock settings object with defaults + overrides."""
    defaults = {
        "hybrid_search_semantic_weight": 0.6,
        "hybrid_search_rrf_k": 60,
        "hybrid_search_fetch_multiplier": 3,
    }
    defaults.update(overrides)
    mock = MagicMock()
    for k, v in defaults.items():
        setattr(mock, k, v)
    return mock


class TestHybridSearchSettings:
    """Verify SearchEngineFactory passes rrf_k from settings."""

    def test_rrf_k_from_settings(self):
        """HybridSearchEngine receives rrf_k from settings via factory."""
        from app.business.search.engines.factory import SearchEngineFactory

        # Reset singleton
        SearchEngineFactory._instance = None
        SearchEngineFactory._hybrid_engine = None
        SearchEngineFactory._semantic_engine = None
        SearchEngineFactory._bm25_engine = None

        mock_settings = make_mock_settings(hybrid_search_rrf_k=40)

        with patch(PATCH_GET_SETTINGS, return_value=mock_settings), \
             patch("app.business.search.engines.factory.SemanticSearchEngine"), \
             patch("app.business.search.engines.factory.HybridSearchEngine") as MockHybrid:

            factory = SearchEngineFactory()
            # Configure with mock dependencies
            factory._vector_store = MagicMock()
            factory._embedding_service = MagicMock()

            factory.get_hybrid_engine()

            # Verify HybridSearchEngine received rrf_k from settings
            MockHybrid.assert_called_once()
            call_kwargs = MockHybrid.call_args.kwargs
            assert call_kwargs.get("rrf_k") == 40

        # Clean up singleton
        SearchEngineFactory._instance = None

    def test_rrf_k_default_from_settings(self):
        """HybridSearchEngine gets default rrf_k=60 from settings."""
        from app.business.search.engines.factory import SearchEngineFactory

        SearchEngineFactory._instance = None
        SearchEngineFactory._hybrid_engine = None
        SearchEngineFactory._semantic_engine = None
        SearchEngineFactory._bm25_engine = None

        mock_settings = make_mock_settings()  # default rrf_k=60

        with patch(PATCH_GET_SETTINGS, return_value=mock_settings), \
             patch("app.business.search.engines.factory.SemanticSearchEngine"), \
             patch("app.business.search.engines.factory.HybridSearchEngine") as MockHybrid:

            factory = SearchEngineFactory()
            factory._vector_store = MagicMock()
            factory._embedding_service = MagicMock()

            factory.get_hybrid_engine()

            MockHybrid.assert_called_once()
            call_kwargs = MockHybrid.call_args.kwargs
            assert call_kwargs.get("rrf_k") == 60

        SearchEngineFactory._instance = None
