"""
Tests for RAG Pydantic schemas.

Tests validation, serialization, and defaults for:
- RAGQueryRequest
- RAGResponse
- Citation
- PromptTemplate schemas
- RAGConfig schemas
"""

import pytest
from datetime import datetime
from pydantic import ValidationError

from app.business.rag.schemas import (
    RAGQueryRequest,
    RAGStreamRequest,
    RAGResponse,
    RAGStreamChunk,
    Citation,
    SuggestedQuestion,
    GuardrailResult,
    RAGQuerySummary,
    RAGQueryHistoryResponse,
    RAGQueryDetailResponse,
    PromptTemplateCreateRequest,
    PromptTemplateUpdateRequest,
    PromptTemplateResponse,
    TemplateVariable,
    RAGConfigUpdateRequest,
    RAGConfigResponse,
    RAGStatsResponse,
    RAGStrategy,
    TemplateType,
    GuardrailType,
    GuardrailAction,
)


# =============================================================================
# RAGQueryRequest Tests
# =============================================================================


class TestRAGQueryRequest:
    """Tests for RAGQueryRequest schema."""

    def test_minimal_valid_request(self):
        """Test creating request with only required fields."""
        request = RAGQueryRequest(query="What is Python?")
        assert request.query == "What is Python?"
        assert request.top_k == 10  # Default
        assert request.strategy == RAGStrategy.SIMPLE  # Default
        assert request.include_citations is True  # Default

    def test_full_request(self):
        """Test creating request with all fields."""
        request = RAGQueryRequest(
            query="Explain Python features",
            session_id="session-123",
            document_ids=["doc-1", "doc-2"],
            collection_ids=["col-1"],
            top_k=5,
            rerank=True,
            min_relevance_score=0.7,
            model="gpt-4",
            temperature=0.5,
            max_tokens=500,
            strategy=RAGStrategy.ITERATIVE,
            include_citations=True,
            include_confidence=True,
            include_reasoning=True,
            stream=False,
            template_id="template-1",
        )
        assert request.query == "Explain Python features"
        assert request.session_id == "session-123"
        assert len(request.document_ids) == 2
        assert request.strategy == RAGStrategy.ITERATIVE

    def test_rejects_empty_query(self):
        """Test that empty query is rejected."""
        with pytest.raises(ValidationError):
            RAGQueryRequest(query="")

    def test_include_debug_defaults_false(self):
        """Test that include_debug defaults to False."""
        request = RAGQueryRequest(query="test")
        assert request.include_debug is False

    def test_include_debug_true(self):
        """Test that include_debug accepts True."""
        request = RAGQueryRequest(query="test", include_debug=True)
        assert request.include_debug is True

    def test_rejects_whitespace_only_query(self):
        """Test that whitespace-only query is rejected."""
        with pytest.raises(ValidationError):
            RAGQueryRequest(query="   ")

    def test_rejects_too_long_query(self):
        """Test that too long query is rejected."""
        with pytest.raises(ValidationError):
            RAGQueryRequest(query="x" * 2001)

    def test_top_k_bounds(self):
        """Test top_k parameter bounds."""
        # Valid
        request = RAGQueryRequest(query="test", top_k=1)
        assert request.top_k == 1

        request = RAGQueryRequest(query="test", top_k=50)
        assert request.top_k == 50

        # Invalid
        with pytest.raises(ValidationError):
            RAGQueryRequest(query="test", top_k=0)

        with pytest.raises(ValidationError):
            RAGQueryRequest(query="test", top_k=51)

    def test_temperature_bounds(self):
        """Test temperature parameter bounds."""
        # Valid
        request = RAGQueryRequest(query="test", temperature=0.0)
        assert request.temperature == 0.0

        request = RAGQueryRequest(query="test", temperature=2.0)
        assert request.temperature == 2.0

        # Invalid
        with pytest.raises(ValidationError):
            RAGQueryRequest(query="test", temperature=-0.1)

        with pytest.raises(ValidationError):
            RAGQueryRequest(query="test", temperature=2.1)

    def test_min_relevance_score_bounds(self):
        """Test min_relevance_score bounds."""
        request = RAGQueryRequest(query="test", min_relevance_score=0.0)
        assert request.min_relevance_score == 0.0

        request = RAGQueryRequest(query="test", min_relevance_score=1.0)
        assert request.min_relevance_score == 1.0

        with pytest.raises(ValidationError):
            RAGQueryRequest(query="test", min_relevance_score=-0.1)

    def test_strategy_enum_values(self):
        """Test RAGStrategy enum values."""
        assert RAGStrategy.SIMPLE.value == "simple"
        assert RAGStrategy.ITERATIVE.value == "iterative"

        request = RAGQueryRequest(query="test", strategy=RAGStrategy.SIMPLE)
        assert request.strategy == RAGStrategy.SIMPLE


class TestRAGStreamRequest:
    """Tests for RAGStreamRequest schema."""

    def test_stream_always_true(self):
        """Test that stream is always True for streaming requests."""
        request = RAGStreamRequest(query="test", stream=False)
        assert request.stream is True

    def test_inherits_from_query_request(self):
        """Test that RAGStreamRequest inherits RAGQueryRequest fields."""
        request = RAGStreamRequest(
            query="test",
            top_k=5,
            strategy=RAGStrategy.ITERATIVE,
        )
        assert request.query == "test"
        assert request.top_k == 5


# =============================================================================
# Citation Tests
# =============================================================================


class TestCitation:
    """Tests for Citation schema."""

    def test_valid_citation(self):
        """Test creating a valid citation."""
        citation = Citation(
            index=1,
            chunk_id="chunk-123",
            document_id="doc-456",
            document_title="Test Document",
            text="Sample text from document",
            page_number=5,
            relevance_score=0.95,
            highlight_color="#FFE082",
        )
        assert citation.index == 1
        assert citation.chunk_id == "chunk-123"
        assert citation.relevance_score == 0.95

    def test_citation_index_bounds(self):
        """Test citation index bounds."""
        # Valid
        citation = Citation(
            index=1,
            chunk_id="c1",
            document_id="d1",
            document_title="Title",
            text="Text",
            relevance_score=0.5,
            highlight_color="#FFF",
        )
        assert citation.index == 1

        # Invalid (index must be >= 1)
        with pytest.raises(ValidationError):
            Citation(
                index=0,
                chunk_id="c1",
                document_id="d1",
                document_title="Title",
                text="Text",
                relevance_score=0.5,
                highlight_color="#FFF",
            )

    def test_relevance_score_bounds(self):
        """Test relevance score bounds."""
        with pytest.raises(ValidationError):
            Citation(
                index=1,
                chunk_id="c1",
                document_id="d1",
                document_title="Title",
                text="Text",
                relevance_score=1.5,  # > 1
                highlight_color="#FFF",
            )

    def test_optional_page_number(self):
        """Test that page_number is optional."""
        citation = Citation(
            index=1,
            chunk_id="c1",
            document_id="d1",
            document_title="Title",
            text="Text",
            relevance_score=0.5,
            highlight_color="#FFF",
        )
        assert citation.page_number is None


# =============================================================================
# RAGResponse Tests
# =============================================================================


class TestRAGResponse:
    """Tests for RAGResponse schema."""

    def test_valid_response(self):
        """Test creating a valid response."""
        response = RAGResponse(
            query_id="query-123",
            query="What is Python?",
            response="Python is a programming language.",
            citations=[],
            model_used="gpt-4",
            strategy_used="simple",
            chunks_retrieved=10,
            chunks_used=3,
            retrieval_latency_ms=50,
            generation_latency_ms=200,
            total_latency_ms=250,
            tokens_used=150,
        )
        assert response.query_id == "query-123"
        assert response.total_latency_ms == 250

    def test_response_with_citations(self):
        """Test response with citations."""
        citations = [
            Citation(
                index=1,
                chunk_id="c1",
                document_id="d1",
                document_title="Title",
                text="Text",
                relevance_score=0.9,
                highlight_color="#FFE082",
            )
        ]
        response = RAGResponse(
            query_id="q1",
            query="Question",
            response="Answer [1].",
            citations=citations,
            model_used="gpt-4",
            strategy_used="simple",
            chunks_retrieved=5,
            chunks_used=1,
            retrieval_latency_ms=30,
            generation_latency_ms=100,
            total_latency_ms=130,
            tokens_used=50,
        )
        assert len(response.citations) == 1

    def test_debug_defaults_none(self):
        """Test that debug defaults to None."""
        response = RAGResponse(
            query_id="q1",
            query="Question",
            response="Answer",
            citations=[],
            model_used="gpt-4",
            strategy_used="simple",
            chunks_retrieved=0,
            chunks_used=0,
            retrieval_latency_ms=0,
            generation_latency_ms=0,
            total_latency_ms=0,
            tokens_used=0,
        )
        assert response.debug is None

    def test_debug_accepts_dict(self):
        """Test that debug accepts a dict with pipeline trace data."""
        debug_data = {
            "routing_complexity": "simple",
            "routing_confidence": 0.95,
            "context_tokens": 3200,
            "context_truncated": False,
            "finish_reason": "stop",
            "chunks_detail": [
                {"chunk_id": "c1", "score": 0.92, "rerank_score": 0.88},
            ],
        }
        response = RAGResponse(
            query_id="q1",
            query="Question",
            response="Answer",
            citations=[],
            model_used="gpt-4",
            strategy_used="simple",
            chunks_retrieved=5,
            chunks_used=3,
            retrieval_latency_ms=50,
            generation_latency_ms=200,
            total_latency_ms=250,
            tokens_used=150,
            debug=debug_data,
        )
        assert response.debug is not None
        assert response.debug["routing_complexity"] == "simple"
        assert response.debug["context_tokens"] == 3200
        assert len(response.debug["chunks_detail"]) == 1

    def test_optional_confidence_score(self):
        """Test that confidence_score is optional."""
        response = RAGResponse(
            query_id="q1",
            query="Question",
            response="Answer",
            citations=[],
            model_used="gpt-4",
            strategy_used="simple",
            chunks_retrieved=0,
            chunks_used=0,
            retrieval_latency_ms=0,
            generation_latency_ms=0,
            total_latency_ms=0,
            tokens_used=0,
        )
        assert response.confidence_score is None


# =============================================================================
# RAGStreamChunk Tests
# =============================================================================


class TestRAGStreamChunk:
    """Tests for RAGStreamChunk schema."""

    def test_text_chunk(self):
        """Test text type chunk."""
        chunk = RAGStreamChunk(
            type="text",
            content="Hello",
        )
        assert chunk.type == "text"
        assert chunk.content == "Hello"

    def test_citation_chunk(self):
        """Test citation type chunk."""
        citation = Citation(
            index=1,
            chunk_id="c1",
            document_id="d1",
            document_title="Title",
            text="Text",
            relevance_score=0.9,
            highlight_color="#FFF",
        )
        chunk = RAGStreamChunk(
            type="citation",
            citation=citation,
        )
        assert chunk.type == "citation"
        assert chunk.citation.index == 1

    def test_done_chunk(self):
        """Test done type chunk."""
        chunk = RAGStreamChunk(
            type="done",
            total_tokens=150,
            total_latency_ms=500,
        )
        assert chunk.type == "done"
        assert chunk.total_tokens == 150

    def test_error_chunk(self):
        """Test error type chunk."""
        chunk = RAGStreamChunk(
            type="error",
            error="Something went wrong",
        )
        assert chunk.type == "error"
        assert chunk.error == "Something went wrong"

    def test_invalid_type(self):
        """Test that invalid type is rejected."""
        with pytest.raises(ValidationError):
            RAGStreamChunk(type="invalid")


# =============================================================================
# PromptTemplate Tests
# =============================================================================


class TestPromptTemplateCreateRequest:
    """Tests for PromptTemplateCreateRequest schema."""

    def test_valid_template(self):
        """Test creating a valid template."""
        request = PromptTemplateCreateRequest(
            name="My Template",
            description="A custom template",
            system_prompt="You are a helpful assistant.",
            user_prompt_template="Question: {query}\nContext: {context}\nAnswer:",
            template_type=TemplateType.QA,
            variables=[],
        )
        assert request.name == "My Template"
        assert "{query}" in request.user_prompt_template
        assert "{context}" in request.user_prompt_template

    def test_rejects_missing_query_placeholder(self):
        """Test that missing {query} placeholder is rejected."""
        with pytest.raises(ValidationError):
            PromptTemplateCreateRequest(
                name="Template",
                system_prompt="System prompt",
                user_prompt_template="Context: {context}",  # Missing {query}
            )

    def test_rejects_missing_context_placeholder(self):
        """Test that missing {context} placeholder is rejected."""
        with pytest.raises(ValidationError):
            PromptTemplateCreateRequest(
                name="Template",
                system_prompt="System prompt",
                user_prompt_template="Query: {query}",  # Missing {context}
            )

    def test_template_with_variables(self):
        """Test template with custom variables."""
        request = PromptTemplateCreateRequest(
            name="Template",
            system_prompt="You are a helpful assistant.",  # Min 10 chars required
            user_prompt_template="{query}\n{context}\n{custom_var}",
            variables=[
                TemplateVariable(
                    name="custom_var",
                    description="A custom variable",
                    required=False,
                    default="default value",
                )
            ],
        )
        assert len(request.variables) == 1

    def test_template_type_enum(self):
        """Test TemplateType enum values."""
        assert TemplateType.QA.value == "qa"
        assert TemplateType.SUMMARY.value == "summary"
        assert TemplateType.EXTRACTION.value == "extraction"
        assert TemplateType.CUSTOM.value == "custom"


class TestPromptTemplateUpdateRequest:
    """Tests for PromptTemplateUpdateRequest schema."""

    def test_partial_update(self):
        """Test partial update with only some fields."""
        request = PromptTemplateUpdateRequest(name="New Name")
        assert request.name == "New Name"
        assert request.system_prompt is None

    def test_validates_placeholder_on_update(self):
        """Test that placeholder validation applies on update too."""
        with pytest.raises(ValidationError):
            PromptTemplateUpdateRequest(
                user_prompt_template="Missing placeholders"
            )


# =============================================================================
# RAGConfigUpdateRequest Tests
# =============================================================================


class TestRAGConfigUpdateRequest:
    """Tests for RAGConfigUpdateRequest schema."""

    def test_partial_config_update(self):
        """Test partial configuration update."""
        request = RAGConfigUpdateRequest(
            default_top_k=15,
            hallucination_check_enabled=False,
        )
        assert request.default_top_k == 15
        assert request.hallucination_check_enabled is False
        assert request.default_model is None  # Not updated

    def test_config_bounds(self):
        """Test configuration parameter bounds."""
        # Valid bounds
        request = RAGConfigUpdateRequest(
            default_top_k=50,
            min_relevance_score=1.0,
            default_temperature=2.0,
        )
        assert request.default_top_k == 50

        # Invalid bounds
        with pytest.raises(ValidationError):
            RAGConfigUpdateRequest(default_top_k=51)

        with pytest.raises(ValidationError):
            RAGConfigUpdateRequest(min_relevance_score=1.1)


# =============================================================================
# RAGStatsResponse Tests
# =============================================================================


class TestRAGStatsResponse:
    """Tests for RAGStatsResponse schema."""

    def test_valid_stats_response(self):
        """Test creating a valid stats response."""
        stats = RAGStatsResponse(
            total_queries=1000,
            queries_today=50,
            successful_queries=950,
            failed_queries=50,
            avg_latency_ms=250.5,
            avg_retrieval_latency_ms=50.0,
            avg_generation_latency_ms=200.5,
            p95_latency_ms=500.0,
            avg_confidence_score=0.85,
            avg_citations_per_query=2.5,
            avg_chunks_used=5.0,
            total_tokens_used=500000,
            estimated_cost_usd=25.50,
            queries_by_strategy=[],
            queries_by_model=[],
            guardrail_failures=[],
            period_days=30,
        )
        assert stats.total_queries == 1000
        assert stats.avg_confidence_score == 0.85


# =============================================================================
# Enum Tests
# =============================================================================


class TestEnums:
    """Tests for enum definitions."""

    def test_rag_strategy_values(self):
        """Test RAGStrategy enum values."""
        assert RAGStrategy.SIMPLE.value == "simple"
        assert RAGStrategy.ITERATIVE.value == "iterative"
        assert RAGStrategy.TREE_OF_THOUGHTS.value == "tree_of_thoughts"

    def test_guardrail_type_values(self):
        """Test GuardrailType enum values."""
        assert GuardrailType.HALLUCINATION.value == "hallucination"
        assert GuardrailType.RELEVANCE.value == "relevance"
        assert GuardrailType.TOXICITY.value == "toxicity"

    def test_guardrail_action_values(self):
        """Test GuardrailAction enum values."""
        assert GuardrailAction.PASS.value == "pass"
        assert GuardrailAction.BLOCK.value == "block"
        assert GuardrailAction.MODIFY.value == "modify"
        assert GuardrailAction.WARN.value == "warn"
