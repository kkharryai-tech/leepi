"""
Unit tests for QueryRouter.

Tests spaCy POS + regex classification, LLM fallback, caching, and edge cases.
4 query types: simple, complex, comparison, vague.
"""

import pytest
from unittest.mock import AsyncMock, Mock, patch

from app.business.rag.optimization.query_router import QueryRouter
from app.platform.llm import ILLMProvider, LLMResponse, Message


@pytest.fixture
def mock_llm_provider():
    """Mock LLM provider for testing."""
    provider = Mock(spec=ILLMProvider)
    return provider


@pytest.fixture
def query_router(mock_llm_provider):
    """QueryRouter instance for testing."""
    return QueryRouter(
        llm_provider=mock_llm_provider,
        use_llm_fallback=True,
        confidence_threshold=0.8,
    )


class TestSpacyClassification:
    """Test spaCy POS + regex classification (Tier 1 + 2)."""

    # ── SIMPLE ──

    @pytest.mark.asyncio
    async def test_simple_what_is(self, query_router):
        result = await query_router.route("What is machine learning?")
        assert result["complexity"] == "simple"
        assert result["strategy"] == "simple"
        assert result["confidence"] == 0.95

    @pytest.mark.asyncio
    async def test_simple_who_is(self, query_router):
        result = await query_router.route("Who is Alan Turing?")
        assert result["complexity"] == "simple"
        assert result["strategy"] == "simple"

    # ── COMPLEX ──

    @pytest.mark.asyncio
    async def test_complex_how_did(self, query_router):
        result = await query_router.route("How did the Industrial Revolution lead to urbanization?")
        assert result["complexity"] == "complex"
        assert result["strategy"] == "multi_hop"
        assert result["enable_expansion"] is True
        assert result["enable_hyde"] is True

    @pytest.mark.asyncio
    async def test_complex_why_did(self, query_router):
        result = await query_router.route("Why did the Roman Empire fall?")
        assert result["complexity"] == "complex"
        assert result["strategy"] == "multi_hop"

    # ── COMPARISON (spaCy POS) ──

    @pytest.mark.asyncio
    async def test_comparison_comparative_adjective(self, query_router):
        """spaCy detects JJR tag ('faster') → comparison."""
        result = await query_router.route("Is Python faster than Java for web development?")
        assert result["complexity"] == "comparison"
        assert result["strategy"] == "sub_question"

    @pytest.mark.asyncio
    async def test_comparison_superlative_plus_signal(self, query_router):
        """Superlative (+1) with implicit phrase (+1) → score 2 → comparison."""
        result = await query_router.route("Which is the best approach both in terms of speed?")
        assert result["complexity"] == "comparison"
        assert result["strategy"] == "sub_question"

    # ── COMPARISON (structural regex) ──

    @pytest.mark.asyncio
    async def test_comparison_vs_keyword(self, query_router):
        result = await query_router.route("What are pros and cons of remote work?")
        assert result["complexity"] == "comparison"
        assert result["strategy"] == "sub_question"

    @pytest.mark.asyncio
    async def test_comparison_compare_keyword(self, query_router):
        result = await query_router.route("Compare the GDP of France and Germany")
        assert result["complexity"] == "comparison"
        assert result["strategy"] == "sub_question"

    # ── VAGUE ──

    @pytest.mark.asyncio
    async def test_vague_short_query(self, query_router):
        result = await query_router.route("AI")
        assert result["complexity"] == "vague"
        assert result["strategy"] == "multi_hop"
        assert result["enable_expansion"] is True
        assert result["confidence"] == 0.9

    @pytest.mark.asyncio
    async def test_vague_pronouns(self, query_router):
        result = await query_router.route("can you show them the relevant results please")
        assert result["complexity"] == "vague"
        assert result["strategy"] == "multi_hop"
        assert result["confidence"] == 0.85


class TestSpacyGracefulDegradation:
    """Test fallback when spaCy is unavailable."""

    @pytest.mark.asyncio
    async def test_spacy_unavailable_falls_to_regex(self, query_router):
        """If spaCy fails to load, regex still catches comparison patterns."""
        with patch("app.business.rag.optimization.query_router._get_spacy", side_effect=OSError("model not found")):
            result = await query_router.route("Compare Python and Java")
            assert result["complexity"] == "comparison"


class TestLLMFallback:
    """Test LLM fallback classification (Tier 3)."""

    @pytest.mark.asyncio
    async def test_llm_fallback_on_low_confidence(self, mock_llm_provider):
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(
            model="test-model",
            content='{"complexity": "COMPLEX", "reasoning": "Multi-step question", "enable_expansion": true, "enable_hyde": false}',
            total_tokens=50,
        ))
        router = QueryRouter(
            llm_provider=mock_llm_provider,
            use_llm_fallback=True,
            confidence_threshold=0.8,
        )
        result = await router.route("The situation regarding the matter")
        assert mock_llm_provider.generate.called
        assert result["complexity"] == "complex"
        assert result["confidence"] == 0.95

    @pytest.mark.asyncio
    async def test_llm_fallback_disabled(self, mock_llm_provider):
        router = QueryRouter(
            llm_provider=mock_llm_provider,
            use_llm_fallback=False,
            confidence_threshold=0.8,
        )
        result = await router.route("The situation regarding the matter")
        mock_llm_provider.generate.assert_not_called()
        assert result["confidence"] <= 0.8

    @pytest.mark.asyncio
    async def test_llm_fallback_error_handling(self, mock_llm_provider):
        mock_llm_provider.generate = AsyncMock(side_effect=Exception("LLM error"))
        router = QueryRouter(
            llm_provider=mock_llm_provider,
            use_llm_fallback=True,
            confidence_threshold=0.8,
        )
        result = await router.route("The situation regarding the matter at hand currently")
        assert result["complexity"] == "complex"
        assert result["strategy"] == "multi_hop"
        assert result["confidence"] == 0.7
        assert "LLM classification failed" in result["reasoning"]


class TestLLMFallbackHyDE:
    """Test that LLM fallback enables HyDE for complex and vague queries."""

    @pytest.mark.asyncio
    async def test_llm_fallback_enables_hyde_for_complex(self, mock_llm_provider):
        """When LLM classifies as COMPLEX, enable_hyde must be True."""
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(
            model="test-model",
            content='{"complexity": "COMPLEX", "reasoning": "Multi-step question", "enable_expansion": true, "enable_hyde": false}',
            total_tokens=50,
        ))
        router = QueryRouter(
            llm_provider=mock_llm_provider,
            use_llm_fallback=True,
            confidence_threshold=0.8,
        )
        result = await router.route("The situation regarding the matter at hand currently")
        assert result["strategy"] == "multi_hop"
        assert result["enable_hyde"] is True

    @pytest.mark.asyncio
    async def test_llm_fallback_enables_hyde_for_vague(self, mock_llm_provider):
        """When LLM classifies as VAGUE, enable_hyde must be True."""
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(
            model="test-model",
            content='{"complexity": "VAGUE", "reasoning": "Ambiguous query", "enable_expansion": true, "enable_hyde": false}',
            total_tokens=50,
        ))
        router = QueryRouter(
            llm_provider=mock_llm_provider,
            use_llm_fallback=True,
            confidence_threshold=0.8,
        )
        result = await router.route("The situation regarding the matter at hand currently")
        assert result["strategy"] == "multi_hop"
        assert result["enable_hyde"] is True

    @pytest.mark.asyncio
    async def test_llm_fallback_error_enables_hyde(self, mock_llm_provider):
        """When LLM fails, error fallback must have enable_hyde=True."""
        mock_llm_provider.generate = AsyncMock(side_effect=Exception("LLM error"))
        router = QueryRouter(
            llm_provider=mock_llm_provider,
            use_llm_fallback=True,
            confidence_threshold=0.8,
        )
        result = await router.route("The situation regarding the matter at hand currently")
        assert result["strategy"] == "multi_hop"
        assert result["enable_hyde"] is True


class TestCaching:
    """Test caching behavior."""

    @pytest.mark.asyncio
    async def test_cache_hit(self, mock_llm_provider):
        router = QueryRouter(
            llm_provider=mock_llm_provider,
            use_llm_fallback=True,
            confidence_threshold=0.8,
        )
        result1 = await router.route("What is Python?")
        result2 = await router.route("What is Python?")
        assert result1 == result2
        mock_llm_provider.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_cache_case_insensitive(self, query_router):
        result1 = await query_router.route("What is AI?")
        result2 = await query_router.route("what is ai?")
        result3 = await query_router.route("WHAT IS AI?")
        assert result1 == result2 == result3

    @pytest.mark.asyncio
    async def test_cache_clear(self, query_router):
        await query_router.route("What is Python?")
        count = query_router.clear_cache()
        assert count == 1
        assert query_router._cache == {}

    @pytest.mark.asyncio
    async def test_get_cache_stats(self, query_router):
        await query_router.route("What is Python?")
        await query_router.route("What is Java?")
        stats = query_router.get_cache_stats()
        assert stats["size"] == 2
        assert len(stats["entries"]) == 2


class TestStrategyRecommendations:
    """Test 4-type → strategy mapping."""

    @pytest.mark.asyncio
    async def test_simple_no_optimization(self, query_router):
        result = await query_router.route("What is Python programming language?")
        assert result["strategy"] == "simple"
        assert result["enable_expansion"] is False
        assert result["enable_hyde"] is False

    @pytest.mark.asyncio
    async def test_complex_multi_hop(self, query_router):
        result = await query_router.route("How did smartphones revolutionize communication?")
        assert result["strategy"] == "multi_hop"
        assert result["enable_expansion"] is True
        assert result["enable_hyde"] is True

    @pytest.mark.asyncio
    async def test_comparison_sub_question(self, query_router):
        result = await query_router.route("What are pros and cons of remote work?")
        assert result["strategy"] == "sub_question"
        assert result["enable_expansion"] is False

    @pytest.mark.asyncio
    async def test_vague_multi_hop_with_expansion(self, query_router):
        result = await query_router.route("it")
        assert result["strategy"] == "multi_hop"
        assert result["enable_expansion"] is True
        assert result["enable_hyde"] is True


class TestConfidenceThresholds:
    """Test confidence threshold behavior."""

    @pytest.mark.asyncio
    async def test_high_threshold_triggers_llm(self, mock_llm_provider):
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(
            model="test-model",
            content='{"complexity": "SIMPLE", "reasoning": "Basic question", "enable_expansion": false, "enable_hyde": false}',
            total_tokens=50,
        ))
        router = QueryRouter(
            llm_provider=mock_llm_provider,
            use_llm_fallback=True,
            confidence_threshold=0.95,
        )
        await router.route("Compare Python and Java")
        assert mock_llm_provider.generate.called

    @pytest.mark.asyncio
    async def test_low_threshold_avoids_llm(self, mock_llm_provider):
        router = QueryRouter(
            llm_provider=mock_llm_provider,
            use_llm_fallback=True,
            confidence_threshold=0.5,
        )
        await router.route("Compare Python and Java")
        mock_llm_provider.generate.assert_not_called()


class TestEdgeCases:
    """Test edge cases and error handling."""

    @pytest.mark.asyncio
    async def test_empty_query(self, query_router):
        result = await query_router.route("")
        assert result["complexity"] == "vague"
        assert result["strategy"] == "multi_hop"

    @pytest.mark.asyncio
    async def test_very_long_query(self, query_router):
        long_query = " ".join(["word"] * 100)
        result = await query_router.route(long_query)
        assert "complexity" in result
        assert "strategy" in result

    @pytest.mark.asyncio
    async def test_unicode_query(self, query_router):
        result = await query_router.route("什么是人工智能？")
        assert "complexity" in result
        assert "strategy" in result

    @pytest.mark.asyncio
    async def test_malformed_llm_response(self, mock_llm_provider):
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(
            model="test-model",
            content="This is not valid JSON",
            total_tokens=50,
        ))
        router = QueryRouter(
            llm_provider=mock_llm_provider,
            use_llm_fallback=True,
            confidence_threshold=0.8,
        )
        result = await router.route("The situation regarding the matter at hand currently")
        assert result["complexity"] == "complex"
        assert result["strategy"] == "multi_hop"
        assert "failed" in result["reasoning"].lower()
