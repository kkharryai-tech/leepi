"""Tests for document-scoped positional fallback in the Retriever.

When vector search returns 0 results for document-scoped queries (document_ids
provided but Qdrant returns nothing), the retriever should fall back to
positional chunk retrieval from PostgreSQL.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from app.business.rag.pipeline.retriever import Retriever
from app.business.rag.pipeline.base import RetrievedChunk, RetrievalResult
from app.business.documents.models import DocumentChunk


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_search_response(results: list) -> MagicMock:
    """Wrap results in a search response object."""
    resp = MagicMock()
    resp.results = results
    resp.total = len(results)
    return resp


def _make_search_result(chunk_id: str, score: float, doc_id: str = "doc-1") -> MagicMock:
    """Create a mock SearchResult."""
    r = MagicMock()
    r.chunk_id = chunk_id
    r.document_id = doc_id
    r.document_title = "Test Doc"
    r.content = f"Content for {chunk_id}"
    r.score = score
    r.page_number = 1
    r.chunk_index = 0
    r.document_type = "text"
    r.semantic_score = score
    r.bm25_score = 0.0
    r.rerank_score = score
    r.highlights = []
    r.metadata = {}
    return r


def _make_doc_chunk(doc_id: str, org_id: str, index: int, content: str = "") -> DocumentChunk:
    """Create a DocumentChunk for fallback."""
    return DocumentChunk(
        id=str(uuid4()),
        org_id=org_id,
        document_id=doc_id,
        content=content or f"Positional chunk {index} from {doc_id[:8]}",
        content_hash=f"hash_{uuid4().hex[:8]}",
        chunk_index=index,
        chunk_type="text",
        chunking_strategy="recursive",
        token_count=50,
        metadata_json={},
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_search_service():
    service = AsyncMock()
    return service


@pytest.fixture
def mock_doc_repo():
    repo = AsyncMock()
    return repo


@pytest.fixture
def mock_doc_chunk_repo():
    repo = AsyncMock()
    return repo


@pytest.fixture
def retriever_with_fallback(mock_search_service, mock_doc_repo, mock_doc_chunk_repo):
    """Retriever with doc repos wired for fallback."""
    return Retriever(
        search_service=mock_search_service,
        doc_repo=mock_doc_repo,
        doc_chunk_repo=mock_doc_chunk_repo,
    )


@pytest.fixture
def retriever_no_fallback(mock_search_service):
    """Retriever WITHOUT doc repos — no fallback capability."""
    return Retriever(search_service=mock_search_service)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestDocumentScopedFallback:
    """Tests for positional chunk fallback."""

    @pytest.mark.asyncio
    async def test_fallback_activates_when_zero_results_with_document_ids(
        self, retriever_with_fallback, mock_search_service, mock_doc_chunk_repo, mock_doc_repo,
    ):
        """When search returns 0 results AND document_ids are set, fallback should activate."""
        doc_id = str(uuid4())
        org_id = "org-1"

        mock_search_service.search = AsyncMock(return_value=_make_search_response([]))
        mock_doc_chunk_repo.get_top_chunks_by_documents = AsyncMock(
            return_value=[_make_doc_chunk(doc_id, org_id, 0), _make_doc_chunk(doc_id, org_id, 1)],
        )
        mock_doc_repo.get_metadata_by_ids = AsyncMock(
            return_value=[{"id": doc_id, "title": "Test Doc", "auto_summary": "A summary", "document_type": "report", "file_type": "pdf"}],
        )

        result = await retriever_with_fallback.retrieve(
            query="what are the documents about?",
            org_id=org_id,
            document_ids=[doc_id],
            rerank=False,
        )

        assert len(result.chunks) == 2
        assert result.is_fallback is True
        mock_doc_chunk_repo.get_top_chunks_by_documents.assert_called_once()

    @pytest.mark.asyncio
    async def test_fallback_does_not_activate_without_document_ids(
        self, retriever_with_fallback, mock_search_service, mock_doc_chunk_repo,
    ):
        """When no document_ids are set, fallback should NOT activate even on 0 results."""
        mock_search_service.search = AsyncMock(return_value=_make_search_response([]))

        result = await retriever_with_fallback.retrieve(
            query="what is this about?",
            org_id="org-1",
            document_ids=None,
            rerank=False,
        )

        assert len(result.chunks) == 0
        assert result.is_fallback is False
        mock_doc_chunk_repo.get_top_chunks_by_documents.assert_not_called()

    @pytest.mark.asyncio
    async def test_fallback_does_not_activate_when_results_exist(
        self, retriever_with_fallback, mock_search_service, mock_doc_chunk_repo,
    ):
        """When search returns results, fallback should NOT activate."""
        doc_id = str(uuid4())
        results = [_make_search_result("c1", 0.8, doc_id)]
        mock_search_service.search = AsyncMock(return_value=_make_search_response(results))

        result = await retriever_with_fallback.retrieve(
            query="what is the revenue?",
            org_id="org-1",
            document_ids=[doc_id],
            min_score=0.5,
            rerank=False,
        )

        assert len(result.chunks) == 1
        assert result.is_fallback is False
        mock_doc_chunk_repo.get_top_chunks_by_documents.assert_not_called()

    @pytest.mark.asyncio
    async def test_fallback_returns_positional_chunks(
        self, retriever_with_fallback, mock_search_service, mock_doc_chunk_repo, mock_doc_repo,
    ):
        """Fallback should return chunks with synthetic low scores."""
        doc_id = str(uuid4())
        org_id = "org-1"

        mock_search_service.search = AsyncMock(return_value=_make_search_response([]))
        mock_doc_chunk_repo.get_top_chunks_by_documents = AsyncMock(
            return_value=[_make_doc_chunk(doc_id, org_id, 0, "First chunk content")],
        )
        mock_doc_repo.get_metadata_by_ids = AsyncMock(return_value=[])

        result = await retriever_with_fallback.retrieve(
            query="tell me about these", org_id=org_id,
            document_ids=[doc_id], rerank=False,
        )

        assert len(result.chunks) == 1
        assert result.chunks[0].content == "First chunk content"
        assert result.chunks[0].score == 0.1  # Synthetic low score
        assert result.chunks[0].metadata.get("retrieval_type") == "positional_fallback"

    @pytest.mark.asyncio
    async def test_fallback_includes_document_metadata_context(
        self, retriever_with_fallback, mock_search_service, mock_doc_chunk_repo, mock_doc_repo,
    ):
        """Fallback should populate document_metadata_context on the result."""
        doc_id = str(uuid4())
        org_id = "org-1"

        mock_search_service.search = AsyncMock(return_value=_make_search_response([]))
        mock_doc_chunk_repo.get_top_chunks_by_documents = AsyncMock(
            return_value=[_make_doc_chunk(doc_id, org_id, 0)],
        )
        mock_doc_repo.get_metadata_by_ids = AsyncMock(
            return_value=[{"id": doc_id, "title": "Invoice Q3", "auto_summary": "Q3 financial invoice", "document_type": "invoice", "file_type": "pdf"}],
        )

        result = await retriever_with_fallback.retrieve(
            query="what are these?", org_id=org_id,
            document_ids=[doc_id], rerank=False,
        )

        assert result.document_metadata_context is not None
        assert "Invoice Q3" in result.document_metadata_context
        assert "Q3 financial invoice" in result.document_metadata_context

    @pytest.mark.asyncio
    async def test_fallback_sets_is_fallback_flag(
        self, retriever_with_fallback, mock_search_service, mock_doc_chunk_repo, mock_doc_repo,
    ):
        """is_fallback should be True when positional fallback is used."""
        doc_id = str(uuid4())
        org_id = "org-1"

        mock_search_service.search = AsyncMock(return_value=_make_search_response([]))
        mock_doc_chunk_repo.get_top_chunks_by_documents = AsyncMock(
            return_value=[_make_doc_chunk(doc_id, org_id, 0)],
        )
        mock_doc_repo.get_metadata_by_ids = AsyncMock(return_value=[])

        result = await retriever_with_fallback.retrieve(
            query="test", org_id=org_id,
            document_ids=[doc_id], rerank=False,
        )

        assert result.is_fallback is True

    @pytest.mark.asyncio
    async def test_fallback_graceful_when_repos_not_provided(
        self, retriever_no_fallback, mock_search_service,
    ):
        """When doc repos are not provided, fallback should not crash — just return 0 chunks."""
        mock_search_service.search = AsyncMock(return_value=_make_search_response([]))

        result = await retriever_no_fallback.retrieve(
            query="test", org_id="org-1",
            document_ids=[str(uuid4())], rerank=False,
        )

        assert len(result.chunks) == 0
        assert result.is_fallback is False

    @pytest.mark.asyncio
    @patch("app.business.rag.pipeline.retriever.get_settings")
    async def test_fallback_respects_feature_flag_disabled(
        self, mock_get_settings, retriever_with_fallback, mock_search_service, mock_doc_chunk_repo,
    ):
        """When rag_document_scoped_fallback=False, fallback should not activate."""
        mock_settings = MagicMock()
        mock_settings.rag_document_scoped_fallback = False
        mock_settings.enable_two_stage_retrieval = False
        mock_settings.ENABLE_METADATA_BOOST = False
        mock_settings.kg_graph_score_discount = 0.5
        mock_get_settings.return_value = mock_settings

        mock_search_service.search = AsyncMock(return_value=_make_search_response([]))

        result = await retriever_with_fallback.retrieve(
            query="test", org_id="org-1",
            document_ids=[str(uuid4())], rerank=False,
        )

        assert len(result.chunks) == 0
        assert result.is_fallback is False
        mock_doc_chunk_repo.get_top_chunks_by_documents.assert_not_called()

    @pytest.mark.asyncio
    async def test_metadata_context_format_with_summaries(
        self, retriever_with_fallback, mock_search_service, mock_doc_chunk_repo, mock_doc_repo,
    ):
        """Metadata context should include titles and summaries."""
        doc1_id = str(uuid4())
        doc2_id = str(uuid4())
        org_id = "org-1"

        mock_search_service.search = AsyncMock(return_value=_make_search_response([]))
        mock_doc_chunk_repo.get_top_chunks_by_documents = AsyncMock(
            return_value=[_make_doc_chunk(doc1_id, org_id, 0)],
        )
        mock_doc_repo.get_metadata_by_ids = AsyncMock(return_value=[
            {"id": doc1_id, "title": "Invoice A", "auto_summary": "Financial invoice for Q3", "document_type": "invoice", "file_type": "pdf"},
            {"id": doc2_id, "title": "Report B", "auto_summary": None, "document_type": "report", "file_type": "docx"},
        ])

        result = await retriever_with_fallback.retrieve(
            query="test", org_id=org_id,
            document_ids=[doc1_id, doc2_id], rerank=False,
        )

        ctx = result.document_metadata_context
        assert "Invoice A" in ctx
        assert "Financial invoice for Q3" in ctx
        assert "Report B" in ctx

    @pytest.mark.asyncio
    async def test_metadata_context_format_without_summaries(
        self, retriever_with_fallback, mock_search_service, mock_doc_chunk_repo, mock_doc_repo,
    ):
        """Metadata context should work even without auto_summary."""
        doc_id = str(uuid4())
        org_id = "org-1"

        mock_search_service.search = AsyncMock(return_value=_make_search_response([]))
        mock_doc_chunk_repo.get_top_chunks_by_documents = AsyncMock(
            return_value=[_make_doc_chunk(doc_id, org_id, 0)],
        )
        mock_doc_repo.get_metadata_by_ids = AsyncMock(return_value=[
            {"id": doc_id, "title": "Plain Doc", "auto_summary": None, "document_type": None, "file_type": "txt"},
        ])

        result = await retriever_with_fallback.retrieve(
            query="test", org_id=org_id,
            document_ids=[doc_id], rerank=False,
        )

        ctx = result.document_metadata_context
        assert "Plain Doc" in ctx
