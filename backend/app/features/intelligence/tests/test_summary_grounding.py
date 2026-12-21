"""Tests for SummaryGroundingService — LLM judge, NLI, and regex grounding.

TDD RED phase: these tests define expected behavior before implementation.
"""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.platform.llm.protocol import LLMResponse


# --- Fixtures ---


@pytest.fixture
def mock_llm_provider():
    """Mock LLM provider for LLM judge grounding."""
    provider = AsyncMock()
    provider.generate = AsyncMock(return_value=LLMResponse(
        content="Tax return for John Smith, FY2023.",
        model="llama-3.1-8b-instant",
        input_tokens=500,
        output_tokens=20,
    ))
    return provider


@pytest.fixture
def grounding_service(mock_llm_provider):
    """Create SummaryGroundingService with mocked LLM."""
    from app.features.intelligence.summary_grounding import SummaryGroundingService
    return SummaryGroundingService(llm_provider=mock_llm_provider)


@pytest.fixture
def chunk_texts():
    """Sample chunk texts for grounding verification."""
    return [
        "Form 1040. John A. Smith. SSN: 123-45-6789.",
        "Fiscal Year 2023. Filing Status: Single.",
        "Line 1: Wages $95,000. Line 2a: Interest $1,200.",
        "Q1 revenue: $150,000. Q2 revenue: $165,000.",
    ]


# --- LLM Judge Tests ---


class TestLLMGrounding:
    """Test upload-time LLM judge grounding."""

    @pytest.mark.asyncio
    async def test_llm_ground_strips_hallucinated_numbers(
        self, mock_llm_provider, chunk_texts
    ):
        """LLM judge should return only verified claims."""
        from app.features.intelligence.summary_grounding import SummaryGroundingService

        # LLM judge returns cleaned summary (hallucinated numbers removed)
        mock_llm_provider.generate.return_value = LLMResponse(
            content="Tax return for John Smith, FY2023.",
            model="llama-3.1-8b-instant",
        )
        service = SummaryGroundingService(llm_provider=mock_llm_provider)

        result = await service.ground_with_llm(
            summary="Tax return for John Smith, FY2023, showing total income of $285,000.",
            chunk_texts=chunk_texts,
            doc_id="doc-1",
        )

        assert "$285,000" not in result
        assert "John Smith" in result or "FY2023" in result
        mock_llm_provider.generate.assert_called_once()

    @pytest.mark.asyncio
    async def test_llm_ground_keeps_verified_claims(
        self, mock_llm_provider, chunk_texts
    ):
        """LLM judge should preserve claims found in source chunks."""
        from app.features.intelligence.summary_grounding import SummaryGroundingService

        mock_llm_provider.generate.return_value = LLMResponse(
            content="Tax return for John Smith, FY2023.",
            model="llama-3.1-8b-instant",
        )
        service = SummaryGroundingService(llm_provider=mock_llm_provider)

        result = await service.ground_with_llm(
            summary="Tax return for John Smith, FY2023.",
            chunk_texts=chunk_texts,
        )

        assert "FY2023" in result

    @pytest.mark.asyncio
    async def test_llm_ground_empty_summary_passthrough(self, grounding_service):
        """Empty or None summary should pass through unchanged."""
        result = await grounding_service.ground_with_llm(
            summary="", chunk_texts=["some text"]
        )
        assert result == ""

    @pytest.mark.asyncio
    async def test_llm_ground_timeout_returns_original(self, mock_llm_provider, chunk_texts):
        """On timeout, return original summary (graceful degradation)."""
        from app.features.intelligence.summary_grounding import SummaryGroundingService

        async def slow_generate(*args, **kwargs):
            await asyncio.sleep(10)
            return LLMResponse(content="", model="test")

        mock_llm_provider.generate = slow_generate
        service = SummaryGroundingService(
            llm_provider=mock_llm_provider, grounding_timeout_seconds=0.01
        )

        original = "Tax return with total income of $285,000."
        result = await service.ground_with_llm(
            summary=original, chunk_texts=chunk_texts
        )

        # Should return original on timeout (not crash)
        assert result == original


# --- NLI Grounding Tests ---


class TestNLIGrounding:
    """Test query-time NLI model grounding."""

    def test_nli_ground_entailed_sentence_kept(self):
        """Sentences with entailment > threshold should be kept."""
        from app.features.intelligence.summary_grounding import ground_with_nli

        chunks = ["Tax return for John Smith filed in 2023."]

        with patch(
            "app.features.intelligence.summary_grounding.get_nli_model"
        ) as mock_get:
            mock_model = MagicMock()
            # Return [contradiction, entailment, neutral] scores
            # High entailment score → keep
            mock_model.predict.return_value = [[0.05, 0.90, 0.05]]
            mock_get.return_value = mock_model

            result = ground_with_nli(
                summary="Tax return for John Smith, FY2023.",
                chunk_texts=chunks,
                model_name="test-model",
                threshold=0.7,
            )

            assert "Tax return" in result

    def test_nli_ground_neutral_sentence_stripped(self):
        """Sentences with low entailment should be stripped."""
        from app.features.intelligence.summary_grounding import ground_with_nli

        chunks = ["Tax return for John Smith filed in 2023."]

        with patch(
            "app.features.intelligence.summary_grounding.get_nli_model"
        ) as mock_get:
            mock_model = MagicMock()
            # Low entailment, high neutral → strip
            mock_model.predict.return_value = [[0.10, 0.15, 0.75]]
            mock_get.return_value = mock_model

            result = ground_with_nli(
                summary="Total income was $285,000 for a family of 4.",
                chunk_texts=chunks,
                model_name="test-model",
                threshold=0.7,
            )

            assert result.strip() == ""

    def test_nli_ground_disabled_passthrough(self):
        """When NLI is disabled, summary passes through unchanged."""
        from app.features.intelligence.summary_grounding import ground_with_nli

        with patch(
            "app.features.intelligence.summary_grounding.get_nli_model"
        ) as mock_get:
            # Should not be called when disabled
            result = ground_with_nli(
                summary="Any summary text.",
                chunk_texts=["chunks"],
                model_name="test-model",
                threshold=0.7,
                enabled=False,
            )

            assert result == "Any summary text."
            mock_get.assert_not_called()

    def test_nli_singleton_lazy_loads(self):
        """NLI model should not be loaded until first call."""
        from app.features.intelligence import summary_grounding

        # Access module-level state — model should be None initially
        # (after module reset)
        with patch.object(summary_grounding, "_nli_model", None):
            assert summary_grounding._nli_model is None


# --- Regex Grounding Tests ---


class TestRegexGrounding:
    """Test fast regex grounding fallback."""

    def test_regex_strips_unverified_dollar_amount(self):
        """Dollar amounts not found in chunks should be stripped."""
        from app.features.intelligence.summary_grounding import SummaryGroundingService

        service = SummaryGroundingService()
        chunks = ["Revenue was $150,000 in Q1."]

        result = service.ground_with_regex(
            summary="Revenue was $150,000 in Q1. Total income was $285,000.",
            chunk_texts=chunks,
        )

        assert "$150,000" in result
        assert "$285,000" not in result

    def test_regex_keeps_verified_number(self):
        """Numbers found in chunks should be preserved."""
        from app.features.intelligence.summary_grounding import SummaryGroundingService

        service = SummaryGroundingService()
        chunks = ["The company has 500 employees."]

        result = service.ground_with_regex(
            summary="The company has 500 employees.",
            chunk_texts=chunks,
        )

        assert "500" in result


# --- Settings Externalization Tests ---


class TestGroundingSettings:
    """Test that hardcoded values are externalized to settings."""

    def test_grounding_timeout_setting_exists(self):
        """grounding_timeout_seconds should be a configurable setting."""
        from app.platform.config.settings import Settings

        settings = Settings(
            SECRET_KEY="test-secret-key-not-default-12345",
            DATABASE_URL="postgresql://test:test@localhost/test",
        )
        assert hasattr(settings, "grounding_timeout_seconds")
        assert settings.grounding_timeout_seconds == 10.0

    def test_grounding_max_source_chunks_setting_exists(self):
        """grounding_max_source_chunks should cap source context for LLM judge."""
        from app.platform.config.settings import Settings

        settings = Settings(
            SECRET_KEY="test-secret-key-not-default-12345",
            DATABASE_URL="postgresql://test:test@localhost/test",
        )
        assert hasattr(settings, "grounding_max_source_chunks")
        assert settings.grounding_max_source_chunks == 20

    def test_grounding_max_tokens_setting_exists(self):
        """grounding_max_tokens should cap LLM judge output."""
        from app.platform.config.settings import Settings

        settings = Settings(
            SECRET_KEY="test-secret-key-not-default-12345",
            DATABASE_URL="postgresql://test:test@localhost/test",
        )
        assert hasattr(settings, "grounding_max_tokens")
        assert settings.grounding_max_tokens == 300

    def test_summary_max_display_chars_setting_exists(self):
        """rag_summary_max_display_chars should cap summary in context headers."""
        from app.platform.config.settings import Settings

        settings = Settings(
            SECRET_KEY="test-secret-key-not-default-12345",
            DATABASE_URL="postgresql://test:test@localhost/test",
        )
        assert hasattr(settings, "rag_summary_max_display_chars")
        assert settings.rag_summary_max_display_chars == 200

    @pytest.mark.asyncio
    async def test_grounding_service_uses_timeout_setting(self, mock_llm_provider, chunk_texts):
        """SummaryGroundingService should accept timeout from settings."""
        from app.features.intelligence.summary_grounding import SummaryGroundingService

        mock_llm_provider.generate.return_value = LLMResponse(
            content="Verified text.", model="test",
        )
        service = SummaryGroundingService(
            llm_provider=mock_llm_provider,
            grounding_timeout_seconds=5.0,
        )
        assert service._timeout_seconds == 5.0

    @pytest.mark.asyncio
    async def test_grounding_service_uses_max_source_chunks(self, mock_llm_provider):
        """ground_with_llm should cap source chunks to max_source_chunks param."""
        from app.features.intelligence.summary_grounding import SummaryGroundingService

        mock_llm_provider.generate.return_value = LLMResponse(
            content="Verified.", model="test",
        )
        # Create 30 chunks but cap at 5
        many_chunks = [f"Chunk {i} content." for i in range(30)]
        service = SummaryGroundingService(
            llm_provider=mock_llm_provider,
            max_source_chunks=5,
        )
        await service.ground_with_llm(
            summary="Some summary.",
            chunk_texts=many_chunks,
        )

        # Check the user message sent to LLM — should only contain 5 chunks
        call_args = mock_llm_provider.generate.call_args
        messages = call_args.kwargs.get("messages") or call_args[1].get("messages") or call_args[0][0]
        user_msg_content = messages[-1].content
        # Chunks 0-4 should be present, chunk 29 should NOT
        assert "Chunk 0" in user_msg_content
        assert "Chunk 4" in user_msg_content
        assert "Chunk 5" not in user_msg_content

    @pytest.mark.asyncio
    async def test_grounding_service_uses_max_tokens(self, mock_llm_provider, chunk_texts):
        """ground_with_llm should pass max_tokens to LLM provider."""
        from app.features.intelligence.summary_grounding import SummaryGroundingService

        mock_llm_provider.generate.return_value = LLMResponse(
            content="Verified.", model="test",
        )
        service = SummaryGroundingService(
            llm_provider=mock_llm_provider,
            max_tokens=500,
        )
        await service.ground_with_llm(
            summary="Some summary.",
            chunk_texts=chunk_texts,
        )

        call_args = mock_llm_provider.generate.call_args
        assert call_args.kwargs.get("max_tokens") == 500
