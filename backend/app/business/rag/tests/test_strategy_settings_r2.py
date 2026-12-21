"""Tests for Multi-Hop and Sub-Question strategy settings wiring.

Round 2: Validates that strategy constructor args for LLM call params
and preview truncation are accepted and used correctly.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest


class TestMultiHopConstructorArgs:
    """Verify MultiHopStrategy accepts and stores config params."""

    def test_context_preview_chars_stored(self):
        from app.business.rag.strategies.multi_hop import MultiHopStrategy
        strategy = MultiHopStrategy(
            retriever=MagicMock(),
            context_builder=MagicMock(),
            synthesizer=MagicMock(),
            citation_extractor=MagicMock(),
            llm_provider=AsyncMock(),
            query_optimizer=MagicMock(),
            prompt_factory=MagicMock(),
            context_preview_chars=2000,
        )
        assert strategy._context_preview_chars == 2000

    def test_followup_max_tokens_stored(self):
        from app.business.rag.strategies.multi_hop import MultiHopStrategy
        strategy = MultiHopStrategy(
            retriever=MagicMock(),
            context_builder=MagicMock(),
            synthesizer=MagicMock(),
            citation_extractor=MagicMock(),
            llm_provider=AsyncMock(),
            query_optimizer=MagicMock(),
            prompt_factory=MagicMock(),
            followup_max_tokens=200,
        )
        assert strategy._followup_max_tokens == 200

    def test_per_query_top_k_stored(self):
        from app.business.rag.strategies.multi_hop import MultiHopStrategy
        strategy = MultiHopStrategy(
            retriever=MagicMock(),
            context_builder=MagicMock(),
            synthesizer=MagicMock(),
            citation_extractor=MagicMock(),
            llm_provider=AsyncMock(),
            query_optimizer=MagicMock(),
            prompt_factory=MagicMock(),
            per_query_top_k=10,
        )
        assert strategy._per_query_top_k == 10

    def test_followup_temperature_stored(self):
        from app.business.rag.strategies.multi_hop import MultiHopStrategy
        strategy = MultiHopStrategy(
            retriever=MagicMock(),
            context_builder=MagicMock(),
            synthesizer=MagicMock(),
            citation_extractor=MagicMock(),
            llm_provider=AsyncMock(),
            query_optimizer=MagicMock(),
            prompt_factory=MagicMock(),
            followup_temperature=0.5,
        )
        assert strategy._followup_temperature == 0.5

    @pytest.mark.asyncio
    async def test_generate_followup_uses_stored_params(self):
        """_generate_followup uses stored max_tokens and temperature."""
        from app.business.rag.strategies.multi_hop import MultiHopStrategy

        mock_llm = AsyncMock()
        mock_response = MagicMock()
        mock_response.content = "follow-up question"
        mock_llm.generate = AsyncMock(return_value=mock_response)

        strategy = MultiHopStrategy(
            retriever=MagicMock(),
            context_builder=MagicMock(),
            synthesizer=MagicMock(),
            citation_extractor=MagicMock(),
            llm_provider=mock_llm,
            query_optimizer=MagicMock(),
            prompt_factory=MagicMock(),
            followup_max_tokens=200,
            followup_temperature=0.5,
        )

        await strategy._generate_followup("original", "context", ["missing"])

        call_kwargs = mock_llm.generate.call_args.kwargs
        assert call_kwargs["max_tokens"] == 200
        assert call_kwargs["temperature"] == 0.5

    @pytest.mark.asyncio
    async def test_generate_followup_uses_stored_preview_chars(self):
        """_generate_followup truncates context using stored preview_chars."""
        from app.business.rag.strategies.multi_hop import MultiHopStrategy

        mock_llm = AsyncMock()
        mock_response = MagicMock()
        mock_response.content = "follow-up"
        mock_llm.generate = AsyncMock(return_value=mock_response)

        strategy = MultiHopStrategy(
            retriever=MagicMock(),
            context_builder=MagicMock(),
            synthesizer=MagicMock(),
            citation_extractor=MagicMock(),
            llm_provider=mock_llm,
            query_optimizer=MagicMock(),
            prompt_factory=MagicMock(),
            context_preview_chars=50,
        )

        long_context = "x" * 200
        await strategy._generate_followup("original", long_context, [])

        # Verify prompt contains truncated context (50 chars)
        call_args = mock_llm.generate.call_args
        prompt_content = call_args.kwargs["messages"][0].content
        assert "[truncated]" in prompt_content


class TestSubQuestionConstructorArgs:
    """Verify SubQuestionStrategy accepts and stores config params."""

    def test_decompose_max_tokens_stored(self):
        from app.business.rag.strategies.sub_question import SubQuestionStrategy
        strategy = SubQuestionStrategy(
            retriever=MagicMock(),
            context_builder=MagicMock(),
            synthesizer=MagicMock(),
            citation_extractor=MagicMock(),
            prompt_factory=MagicMock(),
            llm_provider=AsyncMock(),
            decompose_max_tokens=500,
        )
        assert strategy._decompose_max_tokens == 500

    def test_confidence_citation_target_stored(self):
        from app.business.rag.strategies.sub_question import SubQuestionStrategy
        strategy = SubQuestionStrategy(
            retriever=MagicMock(),
            context_builder=MagicMock(),
            synthesizer=MagicMock(),
            citation_extractor=MagicMock(),
            prompt_factory=MagicMock(),
            llm_provider=AsyncMock(),
            confidence_citation_target=5.0,
        )
        assert strategy._confidence_citation_target == 5.0

    @pytest.mark.asyncio
    async def test_decompose_query_uses_stored_max_tokens(self):
        """_decompose_query passes stored max_tokens to LLM call."""
        from app.business.rag.strategies.sub_question import SubQuestionStrategy

        mock_llm = AsyncMock()
        mock_response = MagicMock()
        mock_response.content = '["sub q 1", "sub q 2"]'
        mock_llm.generate = AsyncMock(return_value=mock_response)

        strategy = SubQuestionStrategy(
            retriever=MagicMock(),
            context_builder=MagicMock(),
            synthesizer=MagicMock(),
            citation_extractor=MagicMock(),
            prompt_factory=MagicMock(),
            llm_provider=mock_llm,
            decompose_max_tokens=500,
        )

        await strategy._decompose_query("compare X and Y")

        call_kwargs = mock_llm.generate.call_args.kwargs
        assert call_kwargs["max_tokens"] == 500

    def test_calculate_confidence_uses_stored_target(self):
        """_calculate_confidence uses stored confidence_citation_target."""
        from app.business.rag.strategies.sub_question import SubQuestionStrategy

        strategy = SubQuestionStrategy(
            retriever=MagicMock(),
            context_builder=MagicMock(),
            synthesizer=MagicMock(),
            citation_extractor=MagicMock(),
            prompt_factory=MagicMock(),
            llm_provider=AsyncMock(),
            confidence_citation_target=5.0,
        )

        # Create mock context with tokens_used and max_tokens
        mock_context = MagicMock()
        mock_context.tokens_used = 100
        mock_context.max_tokens = 200

        # Create mock chunk
        mock_chunk = MagicMock()
        mock_chunk.score = 0.8

        # With citation_target=5.0, 3 citations per 100 tokens gives 3/5=0.6 factor
        # vs default target=3.0 which gives 3/3=1.0 factor
        confidence_strict = strategy._calculate_confidence(
            chunks=[mock_chunk],
            context=mock_context,
            citation_count=3,
        )

        # With default target (3.0), same setup gives higher confidence
        strategy_default = SubQuestionStrategy(
            retriever=MagicMock(),
            context_builder=MagicMock(),
            synthesizer=MagicMock(),
            citation_extractor=MagicMock(),
            prompt_factory=MagicMock(),
            llm_provider=AsyncMock(),
            confidence_citation_target=3.0,
        )

        confidence_default = strategy_default._calculate_confidence(
            chunks=[mock_chunk],
            context=mock_context,
            citation_count=3,
        )

        assert confidence_strict < confidence_default
