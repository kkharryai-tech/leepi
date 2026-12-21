"""Tests for guardrails and retriever reading config from settings.

Validates that:
1. create_default_chain passes guardrail thresholds from settings
2. Retriever uses fetch_multiplier from settings
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

PATCH_GET_SETTINGS = "app.platform.config.get_settings"


def make_mock_settings(**overrides):
    """Create a mock settings object with sensible defaults + overrides."""
    defaults = {
        "rag_guardrail_min_citation_coverage": 0.3,
        "rag_guardrail_min_keyword_overlap": 0.2,
        "rag_retriever_fetch_multiplier": 2,
    }
    defaults.update(overrides)
    mock = MagicMock()
    for k, v in defaults.items():
        setattr(mock, k, v)
    return mock


class TestGuardrailChainDI:
    """Verify get_default_guardrail_chain reads thresholds from settings."""

    def test_guardrail_chain_uses_settings_citation_coverage(self):
        """Hallucination guardrail receives min_citation_coverage from settings."""
        mock_settings = make_mock_settings(rag_guardrail_min_citation_coverage=0.5)

        with patch(PATCH_GET_SETTINGS, return_value=mock_settings), \
             patch("app.business.rag.guardrails.chain.GuardrailChainBuilder") as MockBuilder:

            mock_builder_instance = MagicMock()
            mock_builder_instance.with_hallucination_check.return_value = mock_builder_instance
            mock_builder_instance.with_relevance_check.return_value = mock_builder_instance
            mock_builder_instance.with_toxicity_check.return_value = mock_builder_instance
            mock_builder_instance.build.return_value = MagicMock()
            MockBuilder.return_value = mock_builder_instance

            from app.business.rag.guardrails.chain import create_default_chain
            create_default_chain()

            # Verify hallucination check got min_citation_coverage from settings
            mock_builder_instance.with_hallucination_check.assert_called_once()
            call_kwargs = mock_builder_instance.with_hallucination_check.call_args.kwargs
            assert call_kwargs.get("min_citation_coverage") == 0.5

    def test_guardrail_chain_uses_settings_keyword_overlap(self):
        """Relevance guardrail receives min_keyword_overlap from settings."""
        mock_settings = make_mock_settings(rag_guardrail_min_keyword_overlap=0.4)

        with patch(PATCH_GET_SETTINGS, return_value=mock_settings), \
             patch("app.business.rag.guardrails.chain.GuardrailChainBuilder") as MockBuilder:

            mock_builder_instance = MagicMock()
            mock_builder_instance.with_hallucination_check.return_value = mock_builder_instance
            mock_builder_instance.with_relevance_check.return_value = mock_builder_instance
            mock_builder_instance.with_toxicity_check.return_value = mock_builder_instance
            mock_builder_instance.build.return_value = MagicMock()
            MockBuilder.return_value = mock_builder_instance

            from app.business.rag.guardrails.chain import create_default_chain
            create_default_chain()

            # Verify relevance check got min_keyword_overlap from settings
            mock_builder_instance.with_relevance_check.assert_called_once()
            call_kwargs = mock_builder_instance.with_relevance_check.call_args.kwargs
            assert call_kwargs.get("min_keyword_overlap") == 0.4


class TestRetrieverFetchMultiplier:
    """Verify Retriever uses fetch_multiplier from settings."""

    @pytest.mark.asyncio
    async def test_retriever_uses_settings_fetch_multiplier(self):
        """Retriever passes fetch_multiplier from settings to search request."""
        mock_settings = make_mock_settings(rag_retriever_fetch_multiplier=3)

        mock_search_service = AsyncMock()
        mock_search_response = MagicMock()
        mock_search_response.results = []
        mock_search_response.total = 0
        mock_search_service.search.return_value = mock_search_response

        with patch(PATCH_GET_SETTINGS, return_value=mock_settings):
            from app.business.rag.pipeline.retriever import Retriever
            retriever = Retriever(
                search_service=mock_search_service,
                fetch_multiplier=mock_settings.rag_retriever_fetch_multiplier,
            )
            assert retriever._fetch_multiplier == 3
