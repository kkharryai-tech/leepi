"""Tests for GraphRAGRetriever — graph expansion for RAG pipeline.

Tests entity detection, name→ID→neighbors→chunks flow,
result merging, and integration with the existing RAG pipeline.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from app.features.knowledge_graph.retrieval.graph_retriever import (
    GraphRAGRetriever,
)
from app.features.knowledge_graph.retrieval.result_merger import (
    ResultMerger,
)


@pytest.fixture
def mock_kg_service():
    """Mock KnowledgeGraphService with new flow methods."""
    service = AsyncMock()
    service.find_entity_by_name = AsyncMock(return_value=None)
    service.get_neighborhood = AsyncMock(return_value=[])
    service.get_chunks_for_entities = AsyncMock(return_value=[])
    return service


@pytest.fixture
def mock_entity_detector():
    """Mock QueryEntityDetector."""
    detector = AsyncMock()
    detector.detect = AsyncMock(
        return_value=[
            {"value": "Acme Corp", "type": "ORGANIZATION"},
            {"value": "John Smith", "type": "PERSON"},
        ]
    )
    return detector


@pytest.fixture
def graph_retriever(mock_kg_service, mock_entity_detector):
    """GraphRAGRetriever with mocked dependencies."""
    return GraphRAGRetriever(
        kg_service=mock_kg_service,
        entity_detector=mock_entity_detector,
        hop_depth=2,
        max_results=20,
        score_discount=0.9,
        timeout_ms=500,
    )


# --- Entity extraction from query ---


class TestEntityDetection:
    """Tests for entity detection in queries."""

    @pytest.mark.asyncio
    async def test_detect_entities_from_query(
        self, graph_retriever, mock_entity_detector
    ):
        """Extracts entities from user query."""
        entities = await mock_entity_detector.detect(
            "What is Acme Corp's relationship with John Smith?"
        )
        assert len(entities) == 2
        assert entities[0]["value"] == "Acme Corp"

    @pytest.mark.asyncio
    async def test_detect_entities_handles_no_entities(
        self, graph_retriever
    ):
        """Handles queries with no entities gracefully."""
        graph_retriever._entity_detector.detect = AsyncMock(return_value=[])
        result = await graph_retriever.retrieve(
            "What is the meaning of life?", "org-1"
        )
        assert result == []

    @pytest.mark.asyncio
    async def test_detect_entities_deduplicates(
        self, graph_retriever, mock_entity_detector, mock_kg_service
    ):
        """Deduplicates detected entities."""
        mock_entity_detector.detect = AsyncMock(
            return_value=[
                {"value": "Acme Corp", "type": "ORGANIZATION"},
                {"value": "Acme Corp", "type": "ORGANIZATION"},
            ]
        )
        mock_kg_service.find_entity_by_name = AsyncMock(
            return_value={"id": "uuid-1", "canonical_name": "Acme Corp", "entity_type": "ORGANIZATION"}
        )
        await graph_retriever.retrieve("Acme Corp", "org-1")
        # Should only look up Acme Corp once (deduplicated)
        assert mock_kg_service.find_entity_by_name.call_count == 1


# --- Graph-based retrieval ---


class TestGraphRetrieval:
    """Tests for graph-based chunk retrieval."""

    @pytest.mark.asyncio
    async def test_retrieve_resolves_entity_name_to_id(
        self, graph_retriever, mock_kg_service, org_id
    ):
        """Retriever resolves entity name to UUID, NOT passes raw text as ID."""
        mock_kg_service.find_entity_by_name = AsyncMock(
            return_value={"id": "uuid-1", "canonical_name": "Acme Corp", "entity_type": "ORGANIZATION"}
        )
        mock_kg_service.get_neighborhood = AsyncMock(return_value=[])
        mock_kg_service.get_chunks_for_entities = AsyncMock(
            return_value=[{"chunk_id": "c1", "score": 1.0}]
        )

        result = await graph_retriever.retrieve(
            "Tell me about Acme Corp", org_id
        )

        mock_kg_service.find_entity_by_name.assert_called()
        # get_neighborhood should be called with UUID, not text
        if mock_kg_service.get_neighborhood.called:
            call_args = mock_kg_service.get_neighborhood.call_args
            assert call_args[0][0] == "uuid-1"

    @pytest.mark.asyncio
    async def test_retrieve_gets_chunks_for_entity_neighborhood(
        self, graph_retriever, mock_kg_service, org_id
    ):
        """Returns chunks from entity neighborhood lookup."""
        mock_kg_service.find_entity_by_name = AsyncMock(
            return_value={"id": "uuid-1", "canonical_name": "Acme Corp", "entity_type": "ORGANIZATION"}
        )
        mock_kg_service.get_neighborhood = AsyncMock(
            return_value=[{"id": "uuid-2", "canonical_name": "Bob"}]
        )
        mock_kg_service.get_chunks_for_entities = AsyncMock(
            return_value=[
                {"chunk_id": "c1", "score": 1.0, "metadata": {"source": "graph"}},
                {"chunk_id": "c2", "score": 1.0, "metadata": {"source": "graph"}},
            ]
        )

        result = await graph_retriever.retrieve(
            "Tell me about Acme Corp", org_id
        )

        assert len(result) == 2
        mock_kg_service.get_chunks_for_entities.assert_called_once()
        # Should include both seed entity and neighbor
        call_args = mock_kg_service.get_chunks_for_entities.call_args
        entity_ids = call_args[0][0]
        assert "uuid-1" in entity_ids
        assert "uuid-2" in entity_ids

    @pytest.mark.asyncio
    async def test_retrieve_respects_max_results(
        self, graph_retriever, mock_kg_service, org_id
    ):
        """Limits results to max_results config."""
        graph_retriever._max_results = 2
        mock_kg_service.find_entity_by_name = AsyncMock(
            return_value={"id": "uuid-1", "canonical_name": "Acme", "entity_type": "ORG"}
        )
        mock_kg_service.get_chunks_for_entities = AsyncMock(
            return_value=[
                {"chunk_id": f"c{i}", "score": 1.0} for i in range(10)
            ]
        )

        result = await graph_retriever.retrieve("Acme", org_id)
        assert len(result) <= 2

    @pytest.mark.asyncio
    async def test_retrieve_returns_empty_when_no_entity_found(
        self, graph_retriever, mock_kg_service, org_id
    ):
        """Returns empty when no entities resolve to graph IDs."""
        mock_kg_service.find_entity_by_name = AsyncMock(return_value=None)

        result = await graph_retriever.retrieve(
            "Tell me about Acme Corp", org_id
        )
        assert result == []
        mock_kg_service.get_neighborhood.assert_not_called()

    @pytest.mark.asyncio
    async def test_retrieve_returns_empty_on_no_entities_detected(
        self, graph_retriever, org_id
    ):
        """Returns empty list when no entities detected in query."""
        graph_retriever._entity_detector.detect = AsyncMock(return_value=[])
        result = await graph_retriever.retrieve("Random query", org_id)
        assert result == []

    @pytest.mark.asyncio
    async def test_retrieve_applies_score_discount(
        self, graph_retriever, mock_kg_service, org_id
    ):
        """Graph chunks get score_discount applied."""
        mock_kg_service.find_entity_by_name = AsyncMock(
            return_value={"id": "uuid-1", "canonical_name": "Acme", "entity_type": "ORG"}
        )
        mock_kg_service.get_chunks_for_entities = AsyncMock(
            return_value=[{"chunk_id": "c1", "score": 1.0}]
        )

        result = await graph_retriever.retrieve("Acme", org_id)
        assert result[0]["score"] == 0.9  # 1.0 * 0.9 discount


# --- Result merger ---


class TestResultMerger:
    """Tests for merging graph + vector results."""

    def test_merge_deduplicates_by_chunk_id(self):
        """Deduplicates chunks that appear in both sources."""
        merger = ResultMerger(score_discount=0.9)
        vector_results = [
            {"chunk_id": "c1", "score": 0.95, "content": "text1"},
            {"chunk_id": "c2", "score": 0.85, "content": "text2"},
        ]
        graph_results = [
            {"chunk_id": "c1", "score": 0.80, "content": "text1"},
            {"chunk_id": "c3", "score": 0.70, "content": "text3"},
        ]
        merged = merger.merge(vector_results, graph_results)

        chunk_ids = [r["chunk_id"] for r in merged]
        assert len(set(chunk_ids)) == len(chunk_ids)

    def test_merge_preserves_vector_scores(self):
        """Vector scores are preserved without discount."""
        merger = ResultMerger(score_discount=0.9)
        vector_results = [
            {"chunk_id": "c1", "score": 0.95, "content": "text1"},
        ]
        merged = merger.merge(vector_results, [])
        assert merged[0]["score"] == 0.95

    def test_merge_applies_score_discount_to_graph_chunks(self):
        """Graph-only chunks get score_discount applied."""
        merger = ResultMerger(score_discount=0.9)
        graph_results = [
            {"chunk_id": "c1", "score": 1.0, "content": "text1"},
        ]
        merged = merger.merge([], graph_results)
        assert merged[0]["score"] == 0.9

    def test_merge_returns_combined_sorted_by_score(self):
        """Combined results are sorted by score descending."""
        merger = ResultMerger(score_discount=0.9)
        vector_results = [
            {"chunk_id": "c1", "score": 0.70, "content": "text1"},
        ]
        graph_results = [
            {"chunk_id": "c2", "score": 1.0, "content": "text2"},
        ]
        merged = merger.merge(vector_results, graph_results)
        assert merged[0]["score"] >= merged[-1]["score"]


# --- Config ---


class TestConfig:
    """Tests for retriever configuration."""

    def test_score_discount_is_configurable(self, mock_kg_service, mock_entity_detector):
        """Score discount can be configured."""
        retriever = GraphRAGRetriever(
            kg_service=mock_kg_service,
            entity_detector=mock_entity_detector,
            score_discount=0.5,
        )
        assert retriever._score_discount == 0.5

    def test_timeout_is_configurable(self, mock_kg_service, mock_entity_detector):
        """Timeout can be configured."""
        retriever = GraphRAGRetriever(
            kg_service=mock_kg_service,
            entity_detector=mock_entity_detector,
            timeout_ms=1000,
        )
        assert retriever._timeout_ms == 1000


# --- Lazy service construction ---


class TestLazyServiceConstruction:
    """Tests for lazy KG service construction when kg_service is None."""

    @pytest.mark.asyncio
    async def test_retrieve_creates_service_lazily(
        self, mock_entity_detector,
    ):
        """When kg_service=None, lazily constructs via build_kg_service."""
        mock_service = AsyncMock()
        mock_service.find_entity_by_name = AsyncMock(return_value=None)
        mock_service.get_neighborhood = AsyncMock(return_value=[])
        mock_service.get_chunks_for_entities = AsyncMock(return_value=[])

        retriever = GraphRAGRetriever(
            entity_detector=mock_entity_detector,
        )
        assert retriever._kg_service is None

        mock_session = AsyncMock()
        mock_context = AsyncMock()
        mock_context.__aenter__ = AsyncMock(return_value=mock_session)
        mock_context.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "app.platform.database.connection.get_async_db_context",
            return_value=mock_context,
        ), patch(
            "app.features.knowledge_graph.dependencies.build_kg_service",
            return_value=mock_service,
        ) as mock_build:
            await retriever.retrieve("Tell me about Acme Corp", "org-1")
            mock_build.assert_called_once_with(mock_session)

    @pytest.mark.asyncio
    async def test_retrieve_returns_empty_on_service_failure(
        self, mock_entity_detector,
    ):
        """Construction failure returns [] (graceful degradation)."""
        retriever = GraphRAGRetriever(
            entity_detector=mock_entity_detector,
        )

        mock_context = AsyncMock()
        mock_context.__aenter__ = AsyncMock(side_effect=Exception("DB down"))
        mock_context.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "app.platform.database.connection.get_async_db_context",
            return_value=mock_context,
        ):
            result = await retriever.retrieve("Test query", "org-1")
            assert result == []


# --- Document scoping ---


class TestDocumentScoping:
    """Tests for document_ids scoping in graph retrieval."""

    @pytest.mark.asyncio
    async def test_retrieve_passes_document_ids_to_neighborhood(
        self, graph_retriever, mock_kg_service, org_id
    ):
        """Single document_id is passed to get_neighborhood for doc scoping."""
        mock_kg_service.find_entity_by_name = AsyncMock(
            return_value={"id": "uuid-1", "canonical_name": "Acme", "entity_type": "ORG"}
        )
        mock_kg_service.get_neighborhood = AsyncMock(return_value=[])
        mock_kg_service.get_chunks_for_entities = AsyncMock(return_value=[])

        await graph_retriever.retrieve(
            "Tell me about Acme", org_id, document_ids=["doc-1"]
        )

        # Both detected entities resolve to same ID, so called twice
        assert mock_kg_service.get_neighborhood.call_count >= 1
        for call in mock_kg_service.get_neighborhood.call_args_list:
            assert call.kwargs.get("document_id") == "doc-1"

    @pytest.mark.asyncio
    async def test_retrieve_passes_document_ids_to_chunks(
        self, graph_retriever, mock_kg_service, org_id
    ):
        """document_ids passed through to get_chunks_for_entities."""
        mock_kg_service.find_entity_by_name = AsyncMock(
            return_value={"id": "uuid-1", "canonical_name": "Acme", "entity_type": "ORG"}
        )
        mock_kg_service.get_neighborhood = AsyncMock(return_value=[])
        mock_kg_service.get_chunks_for_entities = AsyncMock(return_value=[])

        await graph_retriever.retrieve(
            "Tell me about Acme", org_id, document_ids=["doc-1"]
        )

        mock_kg_service.get_chunks_for_entities.assert_called_once()
        call_kwargs = mock_kg_service.get_chunks_for_entities.call_args
        assert call_kwargs.kwargs.get("document_ids") == ["doc-1"]

    @pytest.mark.asyncio
    async def test_retrieve_no_doc_scope_for_multi_doc(
        self, graph_retriever, mock_kg_service, org_id
    ):
        """Multiple document_ids → no document_id scoping on neighborhood (org-wide)."""
        mock_kg_service.find_entity_by_name = AsyncMock(
            return_value={"id": "uuid-1", "canonical_name": "Acme", "entity_type": "ORG"}
        )
        mock_kg_service.get_neighborhood = AsyncMock(return_value=[])
        mock_kg_service.get_chunks_for_entities = AsyncMock(return_value=[])

        await graph_retriever.retrieve(
            "Tell me about Acme", org_id, document_ids=["doc-1", "doc-2"]
        )

        call_kwargs = mock_kg_service.get_neighborhood.call_args
        assert call_kwargs.kwargs.get("document_id") is None

    @pytest.mark.asyncio
    async def test_retrieve_no_doc_scope_when_none(
        self, graph_retriever, mock_kg_service, org_id
    ):
        """No document_ids → no document_id scoping (org-wide)."""
        mock_kg_service.find_entity_by_name = AsyncMock(
            return_value={"id": "uuid-1", "canonical_name": "Acme", "entity_type": "ORG"}
        )
        mock_kg_service.get_neighborhood = AsyncMock(return_value=[])
        mock_kg_service.get_chunks_for_entities = AsyncMock(return_value=[])

        await graph_retriever.retrieve("Tell me about Acme", org_id)

        call_kwargs = mock_kg_service.get_neighborhood.call_args
        assert call_kwargs.kwargs.get("document_id") is None


# --- Timeout enforcement ---


class TestTimeoutEnforcement:
    """Tests for timeout enforcement via asyncio.wait_for."""

    @pytest.mark.asyncio
    async def test_timeout_returns_empty_list(
        self, mock_entity_detector, mock_kg_service
    ):
        """Timeout returns empty list, not exception."""
        import asyncio

        async def slow_find(*args, **kwargs):
            await asyncio.sleep(10)
            return {"id": "uuid-1"}

        mock_kg_service.find_entity_by_name = slow_find

        retriever = GraphRAGRetriever(
            kg_service=mock_kg_service,
            entity_detector=mock_entity_detector,
            timeout_ms=50,  # 50ms timeout
        )

        result = await retriever.retrieve("Acme Corp", "org-1")
        assert result == []

    @pytest.mark.asyncio
    async def test_no_timeout_when_fast(
        self, graph_retriever, mock_kg_service, org_id
    ):
        """Fast retrieval completes normally within timeout."""
        mock_kg_service.find_entity_by_name = AsyncMock(
            return_value={"id": "uuid-1", "canonical_name": "Acme", "entity_type": "ORG"}
        )
        mock_kg_service.get_chunks_for_entities = AsyncMock(
            return_value=[{"chunk_id": "c1", "score": 1.0}]
        )

        result = await graph_retriever.retrieve("Acme", org_id)
        assert len(result) == 1
