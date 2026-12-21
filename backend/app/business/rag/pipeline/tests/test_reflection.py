"""
Tests for ReflectionService — summarizes context between multi-hop iterations.

TDD RED phase: These tests define the expected behavior for the
ReflectionService, which replaces naive truncation with dense LLM summaries
in the multi-hop follow-up generation pipeline.

Tavily-style pattern: Instead of truncating context at 1000 chars (losing
tail chunks), summarize into a ~500 token reflection that preserves ALL
key information for follow-up query generation.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

from app.business.rag.pipeline.reflection import ReflectionService
from app.business.rag.pipeline.base import RetrievedChunk
from app.platform.llm.protocol import LLMResponse


def _make_chunk(chunk_id: str, content: str, score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc-1",
        document_title="Test Doc",
        content=content,
        score=score,
        page_number=1,
        metadata={},
    )


@pytest.fixture
def mock_llm_provider():
    provider = AsyncMock()
    response = MagicMock(spec=LLMResponse)
    response.content = (
        "The documents discuss AI applications in healthcare, "
        "focusing on diagnostic imaging and drug discovery. "
        "Key entities: Mayo Clinic, DeepMind, FDA approval process. "
        "Missing: specific clinical trial results and regulatory timelines."
    )
    provider.generate = AsyncMock(return_value=response)
    return provider


@pytest.fixture
def reflection_service(mock_llm_provider):
    return ReflectionService(
        llm_provider=mock_llm_provider,
        max_tokens=500,
    )


class TestReflectionService:
    """Tests for ReflectionService."""

    @pytest.mark.asyncio
    async def test_reflect_returns_string(
        self, reflection_service, mock_llm_provider,
    ):
        """reflect_context should return a non-empty string summary."""
        chunks = [
            _make_chunk("c1", "AI is transforming healthcare diagnostics."),
            _make_chunk("c2", "DeepMind's AlphaFold predicts protein structures."),
        ]

        result = await reflection_service.reflect_context(
            chunks=chunks,
            original_query="How is AI used in healthcare?",
        )

        assert isinstance(result, str)
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_reflect_calls_llm_with_chunks_and_query(
        self, reflection_service, mock_llm_provider,
    ):
        """LLM should be called with all chunk content and the original query."""
        chunks = [
            _make_chunk("c1", "Chunk one content about topic."),
            _make_chunk("c2", "Chunk two content about topic."),
            _make_chunk("c3", "Chunk three content about topic."),
        ]

        await reflection_service.reflect_context(
            chunks=chunks,
            original_query="What is the topic?",
        )

        mock_llm_provider.generate.assert_called_once()
        call_args = mock_llm_provider.generate.call_args
        messages = call_args.kwargs.get("messages") or call_args.args[0]
        prompt_text = messages[0].content

        # Prompt should contain all chunk content
        assert "Chunk one content" in prompt_text
        assert "Chunk two content" in prompt_text
        assert "Chunk three content" in prompt_text
        # Prompt should contain the original query
        assert "What is the topic?" in prompt_text

    @pytest.mark.asyncio
    async def test_reflect_respects_max_tokens(
        self, mock_llm_provider,
    ):
        """max_tokens should be passed to LLM generate call."""
        service = ReflectionService(
            llm_provider=mock_llm_provider,
            max_tokens=250,
        )
        chunks = [_make_chunk("c1", "Some content.")]

        await service.reflect_context(
            chunks=chunks,
            original_query="test query",
        )

        call_kwargs = mock_llm_provider.generate.call_args.kwargs
        assert call_kwargs["max_tokens"] == 250

    @pytest.mark.asyncio
    async def test_reflect_fallback_on_llm_error(
        self, mock_llm_provider,
    ):
        """On LLM error, should return truncated context as fallback (not raise)."""
        mock_llm_provider.generate = AsyncMock(
            side_effect=RuntimeError("LLM unavailable")
        )
        service = ReflectionService(
            llm_provider=mock_llm_provider,
            max_tokens=500,
        )
        chunks = [
            _make_chunk("c1", "Important content that should be in fallback."),
        ]

        result = await service.reflect_context(
            chunks=chunks,
            original_query="test query",
        )

        # Should return something (fallback), not raise
        assert isinstance(result, str)
        assert len(result) > 0
        # Fallback should contain chunk content (truncated)
        assert "Important content" in result

    @pytest.mark.asyncio
    async def test_reflect_empty_chunks_returns_empty(
        self, reflection_service,
    ):
        """Empty chunk list should return empty string without calling LLM."""
        result = await reflection_service.reflect_context(
            chunks=[],
            original_query="test query",
        )

        assert result == ""
