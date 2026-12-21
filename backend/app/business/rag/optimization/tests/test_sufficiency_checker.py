"""
Unit tests for SufficiencyChecker.

Tests sufficiency evaluation, missing information detection, and error handling.
"""

import pytest
from unittest.mock import AsyncMock, Mock

from app.business.rag.optimization.sufficiency_checker import SufficiencyChecker
from app.platform.llm import ILLMProvider, LLMResponse


@pytest.fixture
def mock_llm_provider():
    """Mock LLM provider for testing."""
    provider = Mock(spec=ILLMProvider)
    return provider


@pytest.fixture
def sufficiency_checker(mock_llm_provider):
    """SufficiencyChecker instance for testing."""
    return SufficiencyChecker(llm_provider=mock_llm_provider)


class TestSufficiencyCheckerBasicEvaluation:
    """Test basic sufficiency evaluation."""

    @pytest.mark.asyncio
    async def test_sufficient_context(self, mock_llm_provider):
        """Test sufficient context is correctly identified."""
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(model="test-model", 
            content='{"is_sufficient": true, "confidence": 0.9, "missing_info": [], "reasoning": "All information present"}',
            total_tokens=100,
        ))

        checker = SufficiencyChecker(mock_llm_provider)

        result = await checker.check_sufficiency(
            query="What is Python?",
            context="Python is a high-level programming language created by Guido van Rossum...",
        )

        assert result["is_sufficient"] is True
        assert result["confidence"] == 0.9
        assert result["missing_info"] == []
        assert "All information present" in result["reasoning"]

    @pytest.mark.asyncio
    async def test_insufficient_context(self, mock_llm_provider):
        """Test insufficient context is correctly identified."""
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(model="test-model", 
            content='{"is_sufficient": false, "confidence": 0.8, "missing_info": ["creator name", "year created"], "reasoning": "Missing key details"}',
            total_tokens=100,
        ))

        checker = SufficiencyChecker(mock_llm_provider)

        result = await checker.check_sufficiency(
            query="Who created Python and when?",
            context="Python is a popular programming language.",
        )

        assert result["is_sufficient"] is False
        assert result["confidence"] == 0.8
        assert len(result["missing_info"]) == 2
        assert "creator name" in result["missing_info"]
        assert "year created" in result["missing_info"]

    @pytest.mark.asyncio
    async def test_borderline_sufficient(self, mock_llm_provider):
        """Test borderline sufficient context."""
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(model="test-model", 
            content='{"is_sufficient": true, "confidence": 0.6, "missing_info": ["more details"], "reasoning": "Core answer present but could be more complete"}',
            total_tokens=100,
        ))

        checker = SufficiencyChecker(mock_llm_provider)

        result = await checker.check_sufficiency(
            query="Explain how Python works",
            context="Python is an interpreted language that executes code line by line.",
        )

        assert result["is_sufficient"] is True
        assert result["confidence"] < 0.7


class TestSufficiencyCheckerMissingInformation:
    """Test missing information detection."""

    @pytest.mark.asyncio
    async def test_identifies_missing_details(self, mock_llm_provider):
        """Test identifies specific missing information."""
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(model="test-model", 
            content='{"is_sufficient": false, "confidence": 0.75, "missing_info": ["impact on tech industry", "market size", "growth trends"], "reasoning": "Missing business impact details"}',
            total_tokens=100,
        ))

        checker = SufficiencyChecker(mock_llm_provider)

        result = await checker.check_sufficiency(
            query="How did the iPhone change the smartphone industry?",
            context="The iPhone was released in 2007 by Apple.",
        )

        assert result["is_sufficient"] is False
        assert len(result["missing_info"]) == 3
        assert "impact on tech industry" in result["missing_info"]

    @pytest.mark.asyncio
    async def test_empty_missing_info_when_sufficient(self, mock_llm_provider):
        """Test missing_info is empty when context is sufficient."""
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(model="test-model", 
            content='{"is_sufficient": true, "confidence": 0.95, "missing_info": [], "reasoning": "Complete answer"}',
            total_tokens=100,
        ))

        checker = SufficiencyChecker(mock_llm_provider)

        result = await checker.check_sufficiency(
            query="What is 2+2?",
            context="2+2 equals 4.",
        )

        assert result["missing_info"] == []


class TestSufficiencyCheckerPreviousQueries:
    """Test handling of previous follow-up queries."""

    @pytest.mark.asyncio
    async def test_considers_previous_queries(self, mock_llm_provider, sufficiency_checker):
        """Test previous queries are included in prompt."""
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(model="test-model", 
            content='{"is_sufficient": true, "confidence": 0.8, "missing_info": [], "reasoning": "Sufficient after follow-ups"}',
            total_tokens=100,
        ))

        result = await sufficiency_checker.check_sufficiency(
            query="How did Google start?",
            context="Google was founded in 1998...",
            previous_queries=["Who founded Google?", "Where is Google based?"],
        )

        # Check that prompt included previous queries
        call_args = mock_llm_provider.generate.call_args
        prompt_sent = call_args[1]["messages"][0].content
        assert "Previous Follow-up Queries" in prompt_sent
        assert "Who founded Google?" in prompt_sent

    @pytest.mark.asyncio
    async def test_lenient_after_multiple_hops(self, mock_llm_provider):
        """Test becomes more lenient after 2+ follow-ups."""
        # Simulate 2+ previous queries
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(model="test-model", 
            content='{"is_sufficient": true, "confidence": 0.7, "missing_info": [], "reasoning": "Lenient after 2 hops"}',
            total_tokens=100,
        ))

        checker = SufficiencyChecker(mock_llm_provider)

        result = await checker.check_sufficiency(
            query="How did Google start?",
            context="Partial information...",
            previous_queries=["query1", "query2"],  # 2+ hops
        )

        # Should be more lenient (guidelines mention this)
        call_args = mock_llm_provider.generate.call_args
        prompt_sent = call_args[1]["messages"][0].content
        assert "if we've already done 2+ follow-ups, be lenient" in prompt_sent


class TestSufficiencyCheckerContextTruncation:
    """Test context truncation for long contexts."""

    @pytest.mark.asyncio
    async def test_truncates_long_context(self, mock_llm_provider, sufficiency_checker):
        """Test long context is truncated to 2000 chars."""
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(model="test-model", 
            content='{"is_sufficient": true, "confidence": 0.8, "missing_info": [], "reasoning": "Sufficient"}',
            total_tokens=100,
        ))

        long_context = "A" * 3000  # 3000 characters

        await sufficiency_checker.check_sufficiency(
            query="Test query",
            context=long_context,
        )

        # Check that prompt includes truncation indicator
        call_args = mock_llm_provider.generate.call_args
        prompt_sent = call_args[1]["messages"][0].content
        assert "[truncated]" in prompt_sent
        # Context should be limited to 2000 chars + truncation message
        assert "A" * 2000 in prompt_sent

    @pytest.mark.asyncio
    async def test_short_context_not_truncated(self, mock_llm_provider, sufficiency_checker):
        """Test short context is not truncated."""
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(model="test-model", 
            content='{"is_sufficient": true, "confidence": 0.9, "missing_info": [], "reasoning": "Sufficient"}',
            total_tokens=100,
        ))

        short_context = "Short context"

        await sufficiency_checker.check_sufficiency(
            query="Test query",
            context=short_context,
        )

        call_args = mock_llm_provider.generate.call_args
        prompt_sent = call_args[1]["messages"][0].content
        assert "[truncated]" not in prompt_sent


class TestSufficiencyCheckerErrorHandling:
    """Test error handling and fallbacks."""

    @pytest.mark.asyncio
    async def test_llm_error_fallback(self, mock_llm_provider):
        """Test falls back to sufficient on LLM error."""
        mock_llm_provider.generate = AsyncMock(side_effect=Exception("LLM connection error"))

        checker = SufficiencyChecker(mock_llm_provider)

        result = await checker.check_sufficiency(
            query="Test query",
            context="Test context",
        )

        # Should assume sufficient to prevent infinite loops
        assert result["is_sufficient"] is True
        assert result["confidence"] == 0.5
        assert "assuming sufficient to prevent infinite loops" in result["reasoning"]

    @pytest.mark.asyncio
    async def test_json_parse_error_fallback(self, mock_llm_provider):
        """Test handles malformed JSON response."""
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(model="test-model", 
            content="This is not valid JSON",
            total_tokens=100,
        ))

        checker = SufficiencyChecker(mock_llm_provider)

        result = await checker.check_sufficiency(
            query="Test query",
            context="Test context",
        )

        # Should assume sufficient on parse error
        assert result["is_sufficient"] is True
        assert result["confidence"] == 0.5

    @pytest.mark.asyncio
    async def test_handles_markdown_wrapped_json(self, mock_llm_provider):
        """Test handles JSON wrapped in markdown code blocks."""
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(model="test-model", 
            content='```json\n{"is_sufficient": true, "confidence": 0.9, "missing_info": [], "reasoning": "Complete"}\n```',
            total_tokens=100,
        ))

        checker = SufficiencyChecker(mock_llm_provider)

        result = await checker.check_sufficiency(
            query="Test query",
            context="Test context",
        )

        # Should successfully parse despite markdown wrapping
        assert result["is_sufficient"] is True
        assert result["confidence"] == 0.9

    @pytest.mark.asyncio
    async def test_handles_incomplete_json_fields(self, mock_llm_provider):
        """Test handles JSON with missing fields."""
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(model="test-model", 
            content='{"is_sufficient": true}',  # Missing other fields
            total_tokens=100,
        ))

        checker = SufficiencyChecker(mock_llm_provider)

        result = await checker.check_sufficiency(
            query="Test query",
            context="Test context",
        )

        # Should fill in defaults for missing fields
        assert result["is_sufficient"] is True
        assert result["confidence"] == 0.5  # Default
        assert result["missing_info"] == []  # Default
        assert result["reasoning"] == "Sufficiency check completed"  # Default


class TestSufficiencyCheckerPromptConstruction:
    """Test prompt construction and parameters."""

    @pytest.mark.asyncio
    async def test_prompt_includes_query(self, mock_llm_provider, sufficiency_checker):
        """Test prompt includes the user query."""
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(model="test-model", 
            content='{"is_sufficient": true, "confidence": 0.8, "missing_info": [], "reasoning": "Complete"}',
            total_tokens=100,
        ))

        await sufficiency_checker.check_sufficiency(
            query="What is Python?",
            context="Python is a programming language.",
        )

        call_args = mock_llm_provider.generate.call_args
        prompt_sent = call_args[1]["messages"][0].content
        assert "What is Python?" in prompt_sent

    @pytest.mark.asyncio
    async def test_uses_zero_temperature(self, mock_llm_provider, sufficiency_checker):
        """Test uses temperature 0 for deterministic evaluation."""
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(model="test-model", 
            content='{"is_sufficient": true, "confidence": 0.9, "missing_info": [], "reasoning": "Complete"}',
            total_tokens=100,
        ))

        await sufficiency_checker.check_sufficiency(
            query="Test",
            context="Context",
        )

        call_args = mock_llm_provider.generate.call_args
        assert call_args[1]["temperature"] == 0.0

    @pytest.mark.asyncio
    async def test_max_tokens_limit(self, mock_llm_provider, sufficiency_checker):
        """Test uses 200 token limit."""
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(model="test-model", 
            content='{"is_sufficient": true, "confidence": 0.9, "missing_info": [], "reasoning": "Complete"}',
            total_tokens=100,
        ))

        await sufficiency_checker.check_sufficiency(
            query="Test",
            context="Context",
        )

        call_args = mock_llm_provider.generate.call_args
        assert call_args[1]["max_tokens"] == 200


class TestSufficiencyCheckerEdgeCases:
    """Test edge cases."""

    @pytest.mark.asyncio
    async def test_empty_query(self, mock_llm_provider):
        """Test handles empty query."""
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(model="test-model", 
            content='{"is_sufficient": true, "confidence": 0.5, "missing_info": [], "reasoning": "Empty query"}',
            total_tokens=100,
        ))

        checker = SufficiencyChecker(mock_llm_provider)

        result = await checker.check_sufficiency(
            query="",
            context="Context",
        )

        assert "is_sufficient" in result
        assert "confidence" in result

    @pytest.mark.asyncio
    async def test_empty_context(self, mock_llm_provider):
        """Test handles empty context."""
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(model="test-model", 
            content='{"is_sufficient": false, "confidence": 0.9, "missing_info": ["all information"], "reasoning": "No context"}',
            total_tokens=100,
        ))

        checker = SufficiencyChecker(mock_llm_provider)

        result = await checker.check_sufficiency(
            query="What is Python?",
            context="",
        )

        assert result["is_sufficient"] is False
        assert len(result["missing_info"]) > 0

    @pytest.mark.asyncio
    async def test_no_previous_queries_default(self, mock_llm_provider, sufficiency_checker):
        """Test handles None for previous_queries."""
        mock_llm_provider.generate = AsyncMock(return_value=LLMResponse(model="test-model", 
            content='{"is_sufficient": true, "confidence": 0.9, "missing_info": [], "reasoning": "Complete"}',
            total_tokens=100,
        ))

        result = await sufficiency_checker.check_sufficiency(
            query="Test",
            context="Context",
            previous_queries=None,  # Explicit None
        )

        # Should work fine with None (converts to empty list)
        assert result["is_sufficient"] is True

        call_args = mock_llm_provider.generate.call_args
        prompt_sent = call_args[1]["messages"][0].content
        # Should not have "Previous Follow-up Queries" section
        assert "Previous Follow-up Queries" not in prompt_sent
