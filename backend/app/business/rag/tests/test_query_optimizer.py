"""
Tests for Query Optimizer.

Test Coverage:
- Query expansion generation
- HyDE (Hypothetical Document Embeddings) generation
- Combined optimization
- Error handling
- Batch optimization
"""

import pytest
from unittest.mock import Mock, AsyncMock, patch
from app.business.rag.optimization import QueryOptimizer
from app.platform.llm import LLMResponse


class TestQueryOptimizer:
    """Test suite for QueryOptimizer."""

    @pytest.fixture
    def mock_llm_provider(self):
        """Create a mock LLM provider."""
        provider = Mock()
        provider.generate = AsyncMock()
        return provider

    @pytest.fixture
    def optimizer(self, mock_llm_provider):
        """Create a query optimizer instance."""
        return QueryOptimizer(
            llm_provider=mock_llm_provider,
            enable_expansion=True,
            enable_hyde=True,
            expansion_count=2,
        )

    @pytest.mark.asyncio
    async def test_expand_query_success(self, optimizer, mock_llm_provider):
        """Test successful query expansion."""
        # Mock LLM response
        mock_llm_provider.generate.return_value = LLMResponse(
            content="artificial intelligence definition\nwhat does AI mean",
            model="test-model",
        )

        expansions = await optimizer.expand_query("What is AI?")

        assert len(expansions) == 2
        assert "artificial intelligence" in expansions[0].lower()
        assert "what does ai mean" in expansions[1].lower()
        mock_llm_provider.generate.assert_called_once()

    @pytest.mark.asyncio
    async def test_expand_query_with_numbered_list(self, optimizer, mock_llm_provider):
        """Test query expansion with numbered list response."""
        # Mock LLM response with numbers
        mock_llm_provider.generate.return_value = LLMResponse(
            content="1. artificial intelligence definition\n2. what does AI mean\n3. machine learning vs AI",
            model="test-model",
        )

        expansions = await optimizer.expand_query("What is AI?")

        # Should strip numbers
        assert len(expansions) == 2  # Only takes first N (expansion_count=2)
        assert all(not exp.startswith("1.") for exp in expansions)
        assert all(not exp.startswith("2.") for exp in expansions)

    @pytest.mark.asyncio
    async def test_expand_query_failure(self, optimizer, mock_llm_provider):
        """Test query expansion error handling."""
        # Mock LLM failure
        mock_llm_provider.generate.side_effect = Exception("LLM error")

        expansions = await optimizer.expand_query("What is AI?")

        # Should return empty list on error
        assert expansions == []

    @pytest.mark.asyncio
    async def test_generate_hyde_success(self, optimizer, mock_llm_provider):
        """Test successful HyDE generation."""
        # Mock LLM response
        hyde_answer = "Artificial intelligence (AI) is the simulation of human intelligence by machines. It encompasses machine learning, natural language processing, and computer vision."
        mock_llm_provider.generate.return_value = LLMResponse(
            content=hyde_answer,
            model="test-model",
        )

        result = await optimizer.generate_hyde("What is AI?")

        assert result == hyde_answer
        mock_llm_provider.generate.assert_called_once()

        # Verify temperature is low (factual)
        call_args = mock_llm_provider.generate.call_args
        assert call_args.kwargs.get("temperature", 0) <= 0.5

    @pytest.mark.asyncio
    async def test_generate_hyde_failure(self, optimizer, mock_llm_provider):
        """Test HyDE generation error handling."""
        # Mock LLM failure
        mock_llm_provider.generate.side_effect = Exception("LLM error")

        result = await optimizer.generate_hyde("What is AI?")

        # Should return original query on error
        assert result == "What is AI?"

    @pytest.mark.asyncio
    async def test_optimize_for_search_full(self, optimizer, mock_llm_provider):
        """Test full optimization with both expansion and HyDE."""
        # Mock LLM responses
        mock_llm_provider.generate.side_effect = [
            LLMResponse(content="artificial intelligence definition\nwhat does AI mean", model="test-model"),  # Expansion
            LLMResponse(content="AI is the simulation of human intelligence...", model="test-model"),  # HyDE
        ]

        result = await optimizer.optimize_for_search("What is AI?")

        assert result["original"] == "What is AI?"
        assert len(result["expanded"]) == 2
        assert result["hyde"] is not None
        assert "AI is" in result["hyde"]

        # Should have called LLM twice
        assert mock_llm_provider.generate.call_count == 2

    @pytest.mark.asyncio
    async def test_optimize_for_search_expansion_only(self, optimizer, mock_llm_provider):
        """Test optimization with only expansion enabled."""
        mock_llm_provider.generate.return_value = LLMResponse(
            content="artificial intelligence\nwhat is AI",
            model="test-model",
        )

        result = await optimizer.optimize_for_search(
            "What is AI?",
            use_expansion=True,
            use_hyde=False
        )

        assert result["original"] == "What is AI?"
        assert len(result["expanded"]) == 2
        assert result["hyde"] is None

        # Should only call LLM once (for expansion)
        assert mock_llm_provider.generate.call_count == 1

    @pytest.mark.asyncio
    async def test_optimize_for_search_hyde_only(self, optimizer, mock_llm_provider):
        """Test optimization with only HyDE enabled."""
        mock_llm_provider.generate.return_value = LLMResponse(
            content="AI is the simulation...",
            model="test-model",
        )

        result = await optimizer.optimize_for_search(
            "What is AI?",
            use_expansion=False,
            use_hyde=True
        )

        assert result["original"] == "What is AI?"
        assert result["expanded"] == []
        assert result["hyde"] is not None

        # Should only call LLM once (for HyDE)
        assert mock_llm_provider.generate.call_count == 1

    @pytest.mark.asyncio
    async def test_optimize_for_search_disabled(self, optimizer, mock_llm_provider):
        """Test optimization when both are disabled."""
        result = await optimizer.optimize_for_search(
            "What is AI?",
            use_expansion=False,
            use_hyde=False
        )

        assert result["original"] == "What is AI?"
        assert result["expanded"] == []
        assert result["hyde"] is None

        # Should not call LLM
        assert mock_llm_provider.generate.call_count == 0

    @pytest.mark.asyncio
    async def test_optimize_batch(self, optimizer, mock_llm_provider):
        """Test batch optimization."""
        queries = ["What is AI?", "What is Python?", "What is cloud computing?"]

        # Mock LLM responses
        mock_llm_provider.generate.side_effect = [
            LLMResponse(content="expansion1\nexpansion2", model="test-model"),  # Query 1 expansion
            LLMResponse(content="hyde1", model="test-model"),  # Query 1 HyDE
            LLMResponse(content="expansion3\nexpansion4", model="test-model"),  # Query 2 expansion
            LLMResponse(content="hyde2", model="test-model"),  # Query 2 HyDE
            LLMResponse(content="expansion5\nexpansion6", model="test-model"),  # Query 3 expansion
            LLMResponse(content="hyde3", model="test-model"),  # Query 3 HyDE
        ]

        results = await optimizer.optimize_batch(queries)

        assert len(results) == 3
        for i, result in enumerate(results):
            assert result["original"] == queries[i]
            assert len(result["expanded"]) > 0 or result["hyde"] is not None

    @pytest.mark.asyncio
    async def test_get_all_query_variations(self, optimizer):
        """Test extracting all query variations."""
        optimized = {
            "original": "What is AI?",
            "expanded": ["artificial intelligence", "AI definition"],
            "hyde": "AI is the simulation..."
        }

        variations = optimizer.get_all_query_variations(optimized)

        # Should include original + expanded, but NOT HyDE
        assert len(variations) == 3
        assert variations[0] == "What is AI?"
        assert "artificial intelligence" in variations
        assert "AI definition" in variations
        assert "AI is the simulation..." not in variations

    @pytest.mark.asyncio
    async def test_get_hyde_query(self, optimizer):
        """Test extracting HyDE query."""
        optimized = {
            "original": "What is AI?",
            "expanded": ["artificial intelligence"],
            "hyde": "AI is the simulation..."
        }

        hyde = optimizer.get_hyde_query(optimized)

        assert hyde == "AI is the simulation..."

    @pytest.mark.asyncio
    async def test_get_hyde_query_missing(self, optimizer):
        """Test extracting HyDE when not present."""
        optimized = {
            "original": "What is AI?",
            "expanded": ["artificial intelligence"],
            "hyde": None
        }

        hyde = optimizer.get_hyde_query(optimized)

        assert hyde is None

    @pytest.mark.asyncio
    async def test_expansion_count_respected(self, optimizer, mock_llm_provider):
        """Test that expansion_count limit is respected."""
        # Mock LLM response with many variations
        mock_llm_provider.generate.return_value = LLMResponse(
            content="1. variation 1\n2. variation 2\n3. variation 3\n4. variation 4\n5. variation 5",
            model="test-model",
        )

        expansions = await optimizer.expand_query("Test query")

        # Should only return expansion_count (2) variations
        assert len(expansions) <= 2

    @pytest.mark.asyncio
    async def test_disabled_expansion(self):
        """Test optimizer with expansion disabled."""
        mock_llm = Mock()
        mock_llm.generate = AsyncMock(return_value=LLMResponse(content="hyde answer", model="test-model"))

        optimizer = QueryOptimizer(
            llm_provider=mock_llm,
            enable_expansion=False,
            enable_hyde=True,
        )

        result = await optimizer.optimize_for_search("What is AI?")

        # Expansion should be empty even if use_expansion=True
        assert result["expanded"] == []
        assert result["hyde"] is not None

    @pytest.mark.asyncio
    async def test_disabled_hyde(self):
        """Test optimizer with HyDE disabled."""
        mock_llm = Mock()
        mock_llm.generate = AsyncMock(return_value=LLMResponse(content="expansion1\nexpansion2", model="test-model"))

        optimizer = QueryOptimizer(
            llm_provider=mock_llm,
            enable_expansion=True,
            enable_hyde=False,
        )

        result = await optimizer.optimize_for_search("What is AI?")

        # HyDE should be None even if use_hyde=True
        assert result["hyde"] is None
        assert len(result["expanded"]) > 0
