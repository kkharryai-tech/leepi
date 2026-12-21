"""Tests for SufficiencyChecker and QueryRouter reading config from settings.

Round 2: Validates that LLM call params and classification thresholds
are accepted via constructor args and used correctly.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

PATCH_GET_SETTINGS = "app.platform.config.get_settings"


def make_mock_settings(**overrides):
    defaults = {
        "rag_sufficiency_max_tokens": 200,
        "rag_sufficiency_preview_chars": 2000,
        "rag_router_vague_word_threshold": 3,
        "rag_router_simple_word_threshold": 10,
        "rag_router_classify_max_tokens": 150,
        "rag_query_router_use_llm": True,
        "rag_router_confidence_threshold": 0.8,
    }
    defaults.update(overrides)
    mock = MagicMock()
    for k, v in defaults.items():
        setattr(mock, k, v)
    return mock


class TestSufficiencyCheckerConstructorArgs:
    """Verify SufficiencyChecker accepts and stores config params."""

    def test_max_tokens_stored(self):
        from app.business.rag.optimization.sufficiency_checker import SufficiencyChecker
        sc = SufficiencyChecker(
            llm_provider=AsyncMock(),
            sufficiency_max_tokens=300,
        )
        assert sc._sufficiency_max_tokens == 300

    def test_preview_chars_stored(self):
        from app.business.rag.optimization.sufficiency_checker import SufficiencyChecker
        sc = SufficiencyChecker(
            llm_provider=AsyncMock(),
            preview_chars=4000,
        )
        assert sc._preview_chars == 4000

    @pytest.mark.asyncio
    async def test_check_sufficiency_uses_stored_max_tokens(self):
        """check_sufficiency passes stored max_tokens to LLM call."""
        from app.business.rag.optimization.sufficiency_checker import SufficiencyChecker

        mock_llm = AsyncMock()
        mock_response = MagicMock()
        mock_response.content = '{"is_sufficient": true, "confidence": 0.9, "missing_info": [], "reasoning": "ok"}'
        mock_llm.generate = AsyncMock(return_value=mock_response)

        sc = SufficiencyChecker(
            llm_provider=mock_llm,
            sufficiency_max_tokens=300,
        )

        await sc.check_sufficiency("test query", "some context")

        call_kwargs = mock_llm.generate.call_args.kwargs
        assert call_kwargs["max_tokens"] == 300

    def test_build_prompt_uses_stored_preview_chars(self):
        """_build_sufficiency_prompt truncates using stored preview_chars."""
        from app.business.rag.optimization.sufficiency_checker import SufficiencyChecker

        sc = SufficiencyChecker(
            llm_provider=AsyncMock(),
            preview_chars=50,
        )

        long_context = "x" * 200
        prompt = sc._build_sufficiency_prompt("test", long_context, [])
        # Context should be truncated to 50 chars + truncation marker
        assert "x" * 50 in prompt
        assert "[truncated]" in prompt


class TestQueryRouterConstructorArgs:
    """Verify QueryRouter accepts and stores classification thresholds."""

    def test_vague_word_threshold_stored(self):
        from app.business.rag.optimization.query_router import QueryRouter
        router = QueryRouter(
            llm_provider=AsyncMock(),
            vague_word_threshold=5,
        )
        assert router._vague_word_threshold == 5

    def test_simple_word_threshold_stored(self):
        from app.business.rag.optimization.query_router import QueryRouter
        router = QueryRouter(
            llm_provider=AsyncMock(),
            simple_word_threshold=15,
        )
        assert router._simple_word_threshold == 15

    def test_classify_max_tokens_stored(self):
        from app.business.rag.optimization.query_router import QueryRouter
        router = QueryRouter(
            llm_provider=AsyncMock(),
            classify_max_tokens=200,
        )
        assert router._classify_max_tokens == 200

    def test_vague_threshold_affects_classification(self):
        """Changing vague_word_threshold changes what's classified as vague."""
        from app.business.rag.optimization.query_router import QueryRouter

        # With default threshold=3, "what is AI" (3 words) → vague
        router_default = QueryRouter(llm_provider=AsyncMock(), vague_word_threshold=3)
        result_default = router_default._classify_spacy_based("what is AI")
        assert result_default["complexity"] == "vague"

        # With threshold=2, "what is AI" (3 words) should NOT be vague
        router_strict = QueryRouter(llm_provider=AsyncMock(), vague_word_threshold=2)
        result_strict = router_strict._classify_spacy_based("what is AI")
        assert result_strict["complexity"] != "vague"

    def test_simple_threshold_affects_classification(self):
        """Changing simple_word_threshold changes simple classification."""
        from app.business.rag.optimization.query_router import QueryRouter

        # With default threshold=10, "what is photosynthesis" (3 words) → simple
        router = QueryRouter(llm_provider=AsyncMock(), vague_word_threshold=2, simple_word_threshold=10)
        result = router._classify_spacy_based("what is photosynthesis")
        assert result["complexity"] == "simple"

        # With threshold=2, "what is photosynthesis" (3 words > 2) skips simple pattern
        # match and falls to default path with low confidence (0.6 vs 0.95)
        router_strict = QueryRouter(llm_provider=AsyncMock(), vague_word_threshold=2, simple_word_threshold=2)
        result_strict = router_strict._classify_spacy_based("what is photosynthesis")
        assert result_strict["confidence"] < 0.95

    @pytest.mark.asyncio
    async def test_classify_llm_uses_stored_max_tokens(self):
        """_classify_llm_based passes stored max_tokens to LLM call."""
        from app.business.rag.optimization.query_router import QueryRouter

        mock_llm = AsyncMock()
        mock_response = MagicMock()
        mock_response.content = '{"complexity": "SIMPLE", "reasoning": "test", "enable_expansion": false, "enable_hyde": false}'
        mock_llm.generate = AsyncMock(return_value=mock_response)

        router = QueryRouter(
            llm_provider=mock_llm,
            classify_max_tokens=200,
        )

        await router._classify_llm_based("test query")

        call_kwargs = mock_llm.generate.call_args.kwargs
        assert call_kwargs["max_tokens"] == 200


class TestDependenciesWiring:
    """Verify dependencies.py passes settings to constructors."""

    @pytest.mark.asyncio
    async def test_get_query_router_passes_thresholds(self):
        mock_settings = make_mock_settings(
            rag_router_vague_word_threshold=5,
            rag_router_simple_word_threshold=15,
            rag_router_classify_max_tokens=200,
        )
        with patch(PATCH_GET_SETTINGS, return_value=mock_settings):
            from app.business.rag.dependencies import get_query_router
            router = await get_query_router(llm_provider=AsyncMock())
            assert router._vague_word_threshold == 5
            assert router._simple_word_threshold == 15
            assert router._classify_max_tokens == 200
