"""
Tests for two-stage retrieval in the Retriever.

Tests the _resolve_parents method: search children -> dedup by parent -> fetch parents.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from dataclasses import dataclass

from app.business.rag.pipeline.base import RetrievedChunk, RetrievalResult
from app.business.rag.pipeline.retriever import Retriever


@dataclass
class MockParentChunk:
    """Mock parent chunk from PostgreSQL."""

    id: str
    content: str


@pytest.fixture
def mock_search_service():
    return AsyncMock()


@pytest.fixture
def mock_chunk_repo():
    repo = AsyncMock()
    return repo


@pytest.fixture
def retriever(mock_search_service, mock_chunk_repo):
    return Retriever(
        search_service=mock_search_service,
        chunk_repo=mock_chunk_repo,
    )


def make_child_chunk(
    chunk_id: str,
    parent_id: str,
    score: float,
    content: str = "child content",
    doc_id: str = "doc-1",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        document_title="Test Doc",
        content=content,
        score=score,
        metadata={"parent_chunk_id": parent_id},
    )


def make_v1_chunk(
    chunk_id: str,
    score: float,
    content: str = "v1 content",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc-1",
        document_title="Test Doc",
        content=content,
        score=score,
        metadata={},  # No parent_chunk_id
    )


class TestResolveParents:
    """Tests for the _resolve_parents method."""

    @pytest.mark.asyncio
    async def test_deduplicates_by_parent_id(self, retriever, mock_chunk_repo):
        """Multiple children from same parent should produce one result."""
        children = [
            make_child_chunk("c1", "p1", 0.95),
            make_child_chunk("c2", "p1", 0.90),  # Same parent
            make_child_chunk("c3", "p2", 0.85),
        ]

        mock_chunk_repo.get_by_ids.return_value = [
            MockParentChunk(id="p1", content="Parent 1 full content"),
            MockParentChunk(id="p2", content="Parent 2 full content"),
        ]

        result = await retriever._resolve_parents(children, top_k=10)

        # Should have 2 results (one per unique parent)
        parent_results = [r for r in result if r.metadata.get("is_parent")]
        assert len(parent_results) == 2

    @pytest.mark.asyncio
    async def test_keeps_highest_scoring_child_per_parent(self, retriever, mock_chunk_repo):
        """Should keep the best-scoring child for each parent."""
        children = [
            make_child_chunk("c1", "p1", 0.95),
            make_child_chunk("c2", "p1", 0.90),
        ]

        mock_chunk_repo.get_by_ids.return_value = [
            MockParentChunk(id="p1", content="Parent content"),
        ]

        result = await retriever._resolve_parents(children, top_k=10)
        # Should use c1's score (0.95), not c2's (0.90)
        assert result[0].score == 0.95

    @pytest.mark.asyncio
    async def test_returns_parent_content(self, retriever, mock_chunk_repo):
        """Result should contain parent's content, not child's."""
        children = [
            make_child_chunk("c1", "p1", 0.95, content="small child text"),
        ]

        mock_chunk_repo.get_by_ids.return_value = [
            MockParentChunk(id="p1", content="This is the full parent content with much more detail"),
        ]

        result = await retriever._resolve_parents(children, top_k=10)
        assert result[0].content == "This is the full parent content with much more detail"

    @pytest.mark.asyncio
    async def test_metadata_includes_retrieval_type(self, retriever, mock_chunk_repo):
        children = [make_child_chunk("c1", "p1", 0.95)]
        mock_chunk_repo.get_by_ids.return_value = [
            MockParentChunk(id="p1", content="parent"),
        ]

        result = await retriever._resolve_parents(children, top_k=10)
        assert result[0].metadata["retrieval_type"] == "two_stage"
        assert result[0].metadata["is_parent"] is True
        assert result[0].metadata["child_chunk_id"] == "c1"

    @pytest.mark.asyncio
    async def test_v1_chunks_pass_through(self, retriever, mock_chunk_repo):
        """V1 chunks (no parent_chunk_id) should be passed through unchanged."""
        children = [
            make_child_chunk("c1", "p1", 0.95),
            make_v1_chunk("v1_chunk", 0.80),
        ]

        mock_chunk_repo.get_by_ids.return_value = [
            MockParentChunk(id="p1", content="parent"),
        ]

        result = await retriever._resolve_parents(children, top_k=10)
        v1_results = [r for r in result if r.chunk_id == "v1_chunk"]
        assert len(v1_results) == 1
        assert v1_results[0].content == "v1 content"

    @pytest.mark.asyncio
    async def test_all_v1_chunks_returns_unchanged(self, retriever, mock_chunk_repo):
        """If no chunks have parent_chunk_id, return original list."""
        children = [
            make_v1_chunk("v1", 0.90),
            make_v1_chunk("v2", 0.85),
        ]

        result = await retriever._resolve_parents(children, top_k=10)
        assert result == children
        mock_chunk_repo.get_by_ids.assert_not_called()

    @pytest.mark.asyncio
    async def test_respects_top_k_limit(self, retriever, mock_chunk_repo):
        """Should stop collecting parents after reaching top_k."""
        children = [
            make_child_chunk("c1", "p1", 0.95),
            make_child_chunk("c2", "p2", 0.90),
            make_child_chunk("c3", "p3", 0.85),
        ]

        mock_chunk_repo.get_by_ids.return_value = [
            MockParentChunk(id="p1", content="p1"),
            MockParentChunk(id="p2", content="p2"),
        ]

        result = await retriever._resolve_parents(children, top_k=2)
        # Should have fetched only 2 parent IDs
        called_ids = mock_chunk_repo.get_by_ids.call_args[0][0]
        assert len(called_ids) == 2

    @pytest.mark.asyncio
    async def test_fallback_on_db_error(self, retriever, mock_chunk_repo):
        """If parent fetch fails, return child content as-is."""
        children = [make_child_chunk("c1", "p1", 0.95)]
        mock_chunk_repo.get_by_ids.side_effect = Exception("DB error")

        result = await retriever._resolve_parents(children, top_k=10)
        # Should fall back to original children
        assert result == children

    @pytest.mark.asyncio
    async def test_missing_parent_uses_child(self, retriever, mock_chunk_repo):
        """If parent not found in DB, use child content."""
        children = [
            make_child_chunk("c1", "p1", 0.95, content="child text"),
            make_child_chunk("c2", "p2", 0.90, content="another child"),
        ]

        # Only p1 found, p2 missing
        mock_chunk_repo.get_by_ids.return_value = [
            MockParentChunk(id="p1", content="parent text"),
        ]

        result = await retriever._resolve_parents(children, top_k=10)
        # p1 -> parent content, p2 -> child content (fallback)
        contents = {r.content for r in result}
        assert "parent text" in contents
        assert "another child" in contents

    @pytest.mark.asyncio
    async def test_chunk_id_set_to_parent_id(self, retriever, mock_chunk_repo):
        children = [make_child_chunk("c1", "p1", 0.95)]
        mock_chunk_repo.get_by_ids.return_value = [
            MockParentChunk(id="p1", content="parent"),
        ]

        result = await retriever._resolve_parents(children, top_k=10)
        assert result[0].chunk_id == "p1"

    @pytest.mark.asyncio
    async def test_preserves_document_info(self, retriever, mock_chunk_repo):
        children = [make_child_chunk("c1", "p1", 0.95, doc_id="doc-42")]
        mock_chunk_repo.get_by_ids.return_value = [
            MockParentChunk(id="p1", content="parent"),
        ]

        result = await retriever._resolve_parents(children, top_k=10)
        assert result[0].document_id == "doc-42"
        assert result[0].document_title == "Test Doc"


class TestRetrieverWithTwoStage:
    """Integration-level tests for Retriever.retrieve() with two-stage enabled."""

    @pytest.mark.asyncio
    async def test_retrieve_calls_resolve_parents_when_enabled(
        self, retriever, mock_search_service, mock_chunk_repo
    ):
        """When two-stage is enabled, retrieve should call _resolve_parents."""
        mock_search_response = MagicMock()
        mock_search_response.results = []
        mock_search_service.search.return_value = mock_search_response

        with patch.object(retriever, "_resolve_parents", new_callable=AsyncMock) as mock_resolve:
            mock_resolve.return_value = []

            mock_settings = MagicMock()
            mock_settings.enable_two_stage_retrieval = True

            with patch(
                "app.business.rag.pipeline.retriever.get_settings",
                return_value=mock_settings,
            ):
                result = await retriever.retrieve("test query", org_id="org-1")
                mock_resolve.assert_called_once()

    @pytest.mark.asyncio
    async def test_retrieve_skips_parents_when_disabled(
        self, retriever, mock_search_service, mock_chunk_repo
    ):
        """When two-stage is disabled, retrieve should NOT call _resolve_parents."""
        mock_search_response = MagicMock()
        mock_search_response.results = []
        mock_search_service.search.return_value = mock_search_response

        with patch.object(retriever, "_resolve_parents", new_callable=AsyncMock) as mock_resolve:
            mock_settings = MagicMock()
            mock_settings.enable_two_stage_retrieval = False

            with patch(
                "app.business.rag.pipeline.retriever.get_settings",
                return_value=mock_settings,
            ):
                result = await retriever.retrieve("test query", org_id="org-1")
                mock_resolve.assert_not_called()

    @pytest.mark.asyncio
    async def test_retrieve_skips_parents_when_no_chunk_repo(
        self, mock_search_service
    ):
        """When chunk_repo is None, two-stage should be skipped."""
        retriever_no_repo = Retriever(
            search_service=mock_search_service,
            chunk_repo=None,
        )

        mock_search_response = MagicMock()
        mock_search_response.results = []
        mock_search_service.search.return_value = mock_search_response

        mock_settings = MagicMock()
        mock_settings.enable_two_stage_retrieval = True

        with patch(
            "app.business.rag.pipeline.retriever.get_settings",
            return_value=mock_settings,
        ):
            result = await retriever_no_repo.retrieve("test query", org_id="org-1")
            assert isinstance(result, RetrievalResult)
