"""Tests for DocumentIntelligenceService — LLM document summary, vertical, and type.

TDD RED phase: these tests define expected behavior before implementation.
"""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.platform.llm.protocol import LLMResponse, Message


@pytest.fixture
def mock_llm_provider():
    """Mock LLM provider that returns valid JSON by default."""
    provider = AsyncMock()
    provider.generate = AsyncMock(return_value=LLMResponse(
        content=json.dumps({
            "summary": "A medical report about patient vitals.",
            "vertical": "healthcare",
            "document_type": "medical_report",
        }),
        model="llama-3.3-70b-versatile",
        input_tokens=500,
        output_tokens=100,
    ))
    return provider


@pytest.fixture
def service(mock_llm_provider):
    """Create DocumentIntelligenceService with mocked LLM."""
    from app.features.intelligence.document_intelligence import DocumentIntelligenceService
    return DocumentIntelligenceService(
        llm_provider=mock_llm_provider,
        timeout_seconds=30,
        max_input_chars=8000,
    )


class TestAnalyze:
    """Test the main analyze() method."""

    @pytest.mark.asyncio
    async def test_analyze_valid_json_returns_correct_fields(self, service, mock_llm_provider):
        chunks = ["Patient presented with elevated blood pressure.", "Medications include metformin."]
        metadata = [{"entities_person": ["John"]}, {"entities_drug": ["metformin"]}]

        result = await service.analyze(chunks, metadata, doc_id="doc-1")

        assert result.summary == "A medical report about patient vitals."
        assert result.vertical == "healthcare"
        assert result.document_type == "medical_report"
        mock_llm_provider.generate.assert_called_once()

    @pytest.mark.asyncio
    async def test_analyze_malformed_json_returns_fallback_defaults(self, service, mock_llm_provider):
        mock_llm_provider.generate.return_value = LLMResponse(
            content="This is not JSON at all, just plain text.",
            model="llama-3.3-70b-versatile",
        )

        result = await service.analyze(["some text"], [{}], doc_id="doc-2")

        assert result.vertical == "general"
        assert result.document_type == "document"
        assert len(result.summary) > 0

    @pytest.mark.asyncio
    async def test_llm_called_with_system_and_user_messages(self, service, mock_llm_provider):
        await service.analyze(["chunk text"], [{}], doc_id="doc-3")

        call_args = mock_llm_provider.generate.call_args
        messages = call_args.kwargs.get("messages") or call_args.args[0]
        assert len(messages) == 2
        assert messages[0].role == "system"
        assert messages[1].role == "user"

    @pytest.mark.asyncio
    async def test_timeout_raises_asyncio_timeout_error(self, mock_llm_provider):
        from app.features.intelligence.document_intelligence import DocumentIntelligenceService

        async def slow_generate(*args, **kwargs):
            await asyncio.sleep(10)
            return LLMResponse(content="{}", model="test")

        mock_llm_provider.generate = slow_generate
        svc = DocumentIntelligenceService(
            llm_provider=mock_llm_provider,
            timeout_seconds=0.01,
            max_input_chars=8000,
        )

        with pytest.raises(asyncio.TimeoutError):
            await svc.analyze(["text"], [{}], doc_id="doc-4")

    @pytest.mark.asyncio
    async def test_empty_chunks_returns_minimal_result(self, service):
        result = await service.analyze([], [], doc_id="doc-5")

        assert result.vertical == "general"
        assert result.document_type == "document"
        assert "No content" in result.summary or len(result.summary) > 0


class TestSampleChunks:
    """Test chunk sampling strategy."""

    def test_sample_chunks_5_or_fewer_returns_all(self, service):
        chunks = ["a", "b", "c", "d", "e"]
        result = service._sample_chunks(chunks)
        assert result == chunks

    def test_sample_chunks_20_returns_bookends_plus_middle(self, service):
        chunks = [f"chunk_{i}" for i in range(20)]
        result = service._sample_chunks(chunks)

        # First 3 + last 2 = 5 full + up to 20 middle excerpts
        assert len(result) > 5
        assert len(result) <= 25  # 3 + 20 + 2
        # First chunk must be present
        assert result[0] == "chunk_0"
        # Last chunk must be present
        assert result[-1] == "chunk_19"

    def test_sample_chunks_middle_uses_500_char_excerpts(self, service):
        """Middle chunks should be truncated to 500 chars (not 150)."""
        long_text = "x" * 1000
        chunks = [f"first_{i}" for i in range(3)] + [long_text] * 10 + ["last_0", "last_1"]
        result = service._sample_chunks(chunks)

        # Middle chunks should be truncated to middle_excerpt_chars (500)
        for chunk in result[3:-2]:
            assert len(chunk) <= 500

    def test_sample_chunks_up_to_20_middle_samples(self, service):
        """Should sample up to 20 middle excerpts (not 12)."""
        chunks = [f"chunk_{i}" for i in range(100)]
        result = service._sample_chunks(chunks)

        middle_count = len(result) - 5  # subtract first 3 + last 2
        assert middle_count <= 20
        assert middle_count > 12  # must be more than old limit


class TestBuildContext:
    """Test context building with metadata."""

    def test_build_context_includes_aggregated_entities(self, service):
        chunks = ["Patient has diabetes."]
        metadata = [{"entities_disease": ["diabetes"], "meta_keywords": ["patient", "diabetes"]}]

        context = service._build_context(chunks, metadata)

        assert "diabetes" in context
        assert "Detected Entities" in context

    def test_build_context_truncates_at_max_chars(self):
        from app.features.intelligence.document_intelligence import DocumentIntelligenceService

        provider = AsyncMock()
        svc = DocumentIntelligenceService(
            llm_provider=provider,
            timeout_seconds=30,
            max_input_chars=100,
        )

        chunks = ["x" * 200]
        context = svc._build_context(chunks, [{}])
        assert len(context) <= 200  # Some overhead for metadata headers

    def test_build_context_respects_12k_char_cap(self):
        """Context should respect the configured max_input_chars (default 12000)."""
        from app.features.intelligence.document_intelligence import DocumentIntelligenceService

        provider = AsyncMock()
        svc = DocumentIntelligenceService(
            llm_provider=provider,
            timeout_seconds=30,
            max_input_chars=12000,
        )

        # Many large chunks that would exceed 12K
        chunks = ["y" * 2000 for _ in range(20)]
        context = svc._build_context(chunks, [{}])
        # Context chars should not exceed max_input_chars + overhead
        assert len(context) <= 13000


class TestExtractivePrompt:
    """Test extractive constraint in system prompt."""

    def test_system_prompt_contains_verbatim_instruction(self):
        from app.features.intelligence.document_intelligence import _SYSTEM_PROMPT

        assert "verbatim" in _SYSTEM_PROMPT.lower()

    def test_system_prompt_contains_do_not_infer(self):
        from app.features.intelligence.document_intelligence import _SYSTEM_PROMPT

        assert "do not infer" in _SYSTEM_PROMPT.lower() or "do NOT infer" in _SYSTEM_PROMPT
