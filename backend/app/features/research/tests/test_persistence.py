"""
Tests for Research Vector DB Persistence.

Covers:
- Q&A pair extraction
- Vector DB storage
- Semantic search
- Error handling
"""

import pytest
from unittest.mock import Mock, AsyncMock, patch
from datetime import datetime

from app.features.research.persistence.vector_db import (
    ResearchPersistenceService,
    SavedQAPair,
    SaveResult,
)
from app.features.research.models import ResearchMessage, MessageRole


pytestmark = pytest.mark.asyncio


class TestResearchPersistenceService:
    """Tests for ResearchPersistenceService."""

    @pytest.fixture
    def mock_vector_store(self):
        """Create mock vector store."""
        mock = Mock()
        mock.upsert = AsyncMock(return_value=None)
        mock.search = AsyncMock(return_value=[])
        return mock

    @pytest.fixture
    def mock_llm_provider(self):
        """Create mock LLM provider."""
        mock = Mock()
        mock.create_embeddings = AsyncMock(
            return_value=[[0.1, 0.2, 0.3]]  # Mock embedding
        )
        mock.model_name = "test-embedding-model"
        return mock

    @pytest.fixture
    def persistence_service(self, mock_vector_store, mock_llm_provider):
        """Create persistence service with mocks."""
        return ResearchPersistenceService(
            vector_store=mock_vector_store,
            llm_provider=mock_llm_provider,
        )

    @pytest.fixture
    def sample_messages(self):
        """Create sample research messages."""
        return [
            ResearchMessage(
                id="msg1",
                org_id="org1",
                session_id="session1",
                role=MessageRole.USER,
                query="What is machine learning?",
                created_at=datetime.utcnow(),
            ),
            ResearchMessage(
                id="msg2",
                org_id="org1",
                session_id="session1",
                role=MessageRole.ASSISTANT,
                response="Machine learning is a subset of artificial intelligence...",
                sources=[
                    {"type": "document", "title": "AI Textbook", "snippet": "..."},
                    {"type": "web", "title": "Wikipedia", "url": "https://...", "snippet": "..."},
                ],
                confidence_score=0.9,
                tokens_used=150,
                created_at=datetime.utcnow(),
            ),
            ResearchMessage(
                id="msg3",
                org_id="org1",
                session_id="session1",
                role=MessageRole.USER,
                query="What are neural networks?",
                created_at=datetime.utcnow(),
            ),
            ResearchMessage(
                id="msg4",
                org_id="org1",
                session_id="session1",
                role=MessageRole.ASSISTANT,
                response="Neural networks are computing systems inspired by biological neural networks...",
                sources=[
                    {"type": "document", "title": "Deep Learning Book", "snippet": "..."},
                ],
                confidence_score=0.85,
                tokens_used=200,
                created_at=datetime.utcnow(),
            ),
        ]

    async def test_extract_qa_pairs(self, persistence_service, sample_messages):
        """Test Q&A pair extraction from messages."""
        qa_pairs = persistence_service._extract_qa_pairs(sample_messages)

        assert len(qa_pairs) == 2

        # First pair
        user_msg1, assistant_msg1 = qa_pairs[0]
        assert user_msg1.query == "What is machine learning?"
        assert "Machine learning" in assistant_msg1.response
        assert len(assistant_msg1.sources) == 2

        # Second pair
        user_msg2, assistant_msg2 = qa_pairs[1]
        assert user_msg2.query == "What are neural networks?"
        assert "Neural networks" in assistant_msg2.response
        assert len(assistant_msg2.sources) == 1

    async def test_extract_qa_pairs_empty_messages(self, persistence_service):
        """Test extraction with no messages."""
        qa_pairs = persistence_service._extract_qa_pairs([])
        assert len(qa_pairs) == 0

    async def test_extract_qa_pairs_no_assistant_responses(self, persistence_service):
        """Test extraction with only user messages."""
        messages = [
            ResearchMessage(
                id="msg1",
                org_id="org1",
                session_id="session1",
                role=MessageRole.USER,
                query="Question 1",
            ),
            ResearchMessage(
                id="msg2",
                org_id="org1",
                session_id="session1",
                role=MessageRole.USER,
                query="Question 2",
            ),
        ]

        qa_pairs = persistence_service._extract_qa_pairs(messages)
        assert len(qa_pairs) == 0

    async def test_extract_qa_pairs_missing_content(self, persistence_service):
        """Test extraction skips pairs with missing content."""
        messages = [
            ResearchMessage(
                id="msg1",
                org_id="org1",
                session_id="session1",
                role=MessageRole.USER,
                query="Question 1",
            ),
            ResearchMessage(
                id="msg2",
                org_id="org1",
                session_id="session1",
                role=MessageRole.ASSISTANT,
                response=None,  # Missing response
            ),
            ResearchMessage(
                id="msg3",
                org_id="org1",
                session_id="session1",
                role=MessageRole.USER,
                query=None,  # Missing query
            ),
            ResearchMessage(
                id="msg4",
                org_id="org1",
                session_id="session1",
                role=MessageRole.ASSISTANT,
                response="Answer",
            ),
        ]

        qa_pairs = persistence_service._extract_qa_pairs(messages)
        assert len(qa_pairs) == 0

    async def test_save_qa_pairs_success(
        self,
        persistence_service,
        sample_messages,
        mock_vector_store,
        mock_llm_provider,
    ):
        """Test successful Q&A pair saving."""
        result = await persistence_service.save_qa_pairs(
            session_id="session1",
            messages=sample_messages,
            org_id="org1",
        )

        assert result.success is True
        assert result.session_id == "session1"
        assert result.pairs_saved == 2
        assert len(result.vector_ids) == 2
        assert result.collection_name == "research_qa"
        assert result.error is None

        # Verify embeddings were created
        mock_llm_provider.create_embeddings.assert_called_once()
        call_args = mock_llm_provider.create_embeddings.call_args[0][0]
        assert len(call_args) == 2  # 2 questions
        assert "What is machine learning?" in call_args
        assert "What are neural networks?" in call_args

        # Verify vector store upsert was called
        mock_vector_store.upsert.assert_called_once()
        upsert_call = mock_vector_store.upsert.call_args

        assert upsert_call.kwargs["collection_name"] == "research_qa"
        assert len(upsert_call.kwargs["ids"]) == 2
        assert len(upsert_call.kwargs["embeddings"]) == 2
        assert len(upsert_call.kwargs["metadatas"]) == 2

        # Check metadata structure
        metadata = upsert_call.kwargs["metadatas"][0]
        assert metadata["session_id"] == "session1"
        assert metadata["org_id"] == "org1"
        assert "question" in metadata
        assert "answer" in metadata
        assert "sources" in metadata
        assert metadata["sources_count"] == 2
        assert metadata["rag_sources"] == 1
        assert metadata["web_sources"] == 1

    async def test_save_qa_pairs_empty_messages(
        self,
        persistence_service,
        mock_vector_store,
        mock_llm_provider,
    ):
        """Test saving with no messages."""
        result = await persistence_service.save_qa_pairs(
            session_id="session1",
            messages=[],
            org_id="org1",
        )

        assert result.success is True
        assert result.pairs_saved == 0
        assert len(result.vector_ids) == 0

        # Should not call vector store
        mock_vector_store.upsert.assert_not_called()
        mock_llm_provider.create_embeddings.assert_not_called()

    async def test_save_qa_pairs_vector_store_error(
        self,
        persistence_service,
        sample_messages,
        mock_vector_store,
    ):
        """Test handling of vector store errors."""
        # Make vector store fail
        mock_vector_store.upsert.side_effect = Exception("Vector store connection failed")

        result = await persistence_service.save_qa_pairs(
            session_id="session1",
            messages=sample_messages,
            org_id="org1",
        )

        assert result.success is False
        assert result.pairs_saved == 0
        assert result.error == "Vector store connection failed"

    async def test_save_qa_pairs_embedding_error(
        self,
        persistence_service,
        sample_messages,
        mock_llm_provider,
    ):
        """Test handling of embedding generation errors."""
        # Make embedding fail
        mock_llm_provider.create_embeddings.side_effect = Exception("Embedding model unavailable")

        result = await persistence_service.save_qa_pairs(
            session_id="session1",
            messages=sample_messages,
            org_id="org1",
        )

        assert result.success is False
        assert result.pairs_saved == 0
        assert "Embedding model unavailable" in result.error

    async def test_search_similar_qa_success(
        self,
        persistence_service,
        mock_vector_store,
        mock_llm_provider,
    ):
        """Test successful semantic search for similar Q&A."""
        # Setup mock search results
        mock_search_result = Mock()
        mock_search_result.id = "session1_msg1_msg2"
        mock_search_result.score = 0.85
        mock_search_result.metadata = {
            "session_id": "session1",
            "org_id": "org1",
            "question": "What is machine learning?",
            "answer": "Machine learning is...",
            "sources_count": 2,
            "rag_sources": 1,
            "web_sources": 1,
        }

        mock_vector_store.search.return_value = [mock_search_result]

        results = await persistence_service.search_similar_qa(
            query="Tell me about ML",
            org_id="org1",
            limit=5,
            min_score=0.7,
        )

        assert len(results) == 1

        qa_pair = results[0]
        assert isinstance(qa_pair, SavedQAPair)
        assert qa_pair.question == "What is machine learning?"
        assert qa_pair.answer == "Machine learning is..."
        assert qa_pair.session_id == "session1"
        assert qa_pair.org_id == "org1"
        assert qa_pair.sources_count == 2
        assert qa_pair.rag_sources == 1
        assert qa_pair.web_sources == 1

        # Verify search was called correctly
        mock_llm_provider.create_embeddings.assert_called_once_with(["Tell me about ML"])
        mock_vector_store.search.assert_called_once()

        search_call = mock_vector_store.search.call_args
        assert search_call.kwargs["collection_name"] == "research_qa"
        assert search_call.kwargs["limit"] == 5
        assert search_call.kwargs["filters"]["org_id"] == "org1"

    async def test_search_similar_qa_min_score_filter(
        self,
        persistence_service,
        mock_vector_store,
        mock_llm_provider,
    ):
        """Test that results below min_score are filtered out."""
        # Setup mock search results with low scores
        mock_result1 = Mock()
        mock_result1.id = "result1"
        mock_result1.score = 0.9  # Above threshold
        mock_result1.metadata = {
            "session_id": "session1",
            "org_id": "org1",
            "question": "Question 1",
            "answer": "Answer 1",
            "sources_count": 1,
            "rag_sources": 1,
            "web_sources": 0,
        }

        mock_result2 = Mock()
        mock_result2.id = "result2"
        mock_result2.score = 0.6  # Below threshold
        mock_result2.metadata = {
            "session_id": "session2",
            "org_id": "org1",
            "question": "Question 2",
            "answer": "Answer 2",
            "sources_count": 1,
            "rag_sources": 1,
            "web_sources": 0,
        }

        mock_vector_store.search.return_value = [mock_result1, mock_result2]

        results = await persistence_service.search_similar_qa(
            query="Test query",
            org_id="org1",
            limit=5,
            min_score=0.7,  # Only result1 should pass
        )

        assert len(results) == 1
        assert results[0].question == "Question 1"

    async def test_search_similar_qa_empty_results(
        self,
        persistence_service,
        mock_vector_store,
        mock_llm_provider,
    ):
        """Test search with no results."""
        mock_vector_store.search.return_value = []

        results = await persistence_service.search_similar_qa(
            query="Obscure query",
            org_id="org1",
            limit=5,
        )

        assert len(results) == 0

    async def test_search_similar_qa_error_handling(
        self,
        persistence_service,
        mock_vector_store,
        mock_llm_provider,
    ):
        """Test search error handling."""
        # Make vector store fail
        mock_vector_store.search.side_effect = Exception("Search failed")

        results = await persistence_service.search_similar_qa(
            query="Test query",
            org_id="org1",
        )

        # Should return empty list on error
        assert len(results) == 0

    async def test_vector_id_format(
        self,
        persistence_service,
        sample_messages,
        mock_vector_store,
    ):
        """Test that vector IDs have correct format."""
        result = await persistence_service.save_qa_pairs(
            session_id="session1",
            messages=sample_messages,
            org_id="org1",
        )

        assert result.success is True

        # Check vector ID format: {session_id}_{user_msg_id}_{assistant_msg_id}
        vector_ids = result.vector_ids
        assert len(vector_ids) == 2

        assert vector_ids[0] == "session1_msg1_msg2"
        assert vector_ids[1] == "session1_msg3_msg4"

    async def test_metadata_completeness(
        self,
        persistence_service,
        sample_messages,
        mock_vector_store,
    ):
        """Test that all required metadata fields are included."""
        await persistence_service.save_qa_pairs(
            session_id="session1",
            messages=sample_messages,
            org_id="org1",
        )

        upsert_call = mock_vector_store.upsert.call_args
        metadata = upsert_call.kwargs["metadatas"][0]

        # Check all required fields
        required_fields = [
            "session_id",
            "org_id",
            "user_message_id",
            "assistant_message_id",
            "question",
            "answer",
            "sources",
            "sources_count",
            "rag_sources",
            "web_sources",
            "confidence_score",
            "tokens_used",
            "created_at",
        ]

        for field in required_fields:
            assert field in metadata, f"Missing field: {field}"
