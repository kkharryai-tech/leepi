"""
Tests for document batch fetch methods.

Tests DocumentRepository.get_metadata_by_ids() and
DocumentChunkRepository.get_top_chunks_by_documents().
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4
from datetime import datetime

from app.business.documents.models import Document, DocumentChunk, DocumentStatus
from app.business.documents.repository import (
    DocumentRepository,
    DocumentChunkRepository,
)


@pytest.fixture
def org_id():
    return str(uuid4())


@pytest.fixture
def other_org_id():
    return str(uuid4())


@pytest.fixture
def user_id():
    return str(uuid4())


def _make_document(org_id: str, user_id: str, **kwargs) -> Document:
    """Helper to create a Document with sensible defaults."""
    defaults = dict(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        title="Test Doc",
        filename="test.pdf",
        file_type="pdf",
        file_size=1024,
        mime_type="application/pdf",
        storage_path=f"documents/{org_id}/test.pdf",
        storage_provider="local",
        status=DocumentStatus.COMPLETED,
        metadata_json={},
        version=1,
        is_deleted=False,
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )
    defaults.update(kwargs)
    return Document(**defaults)


def _make_chunk(document_id: str, org_id: str, chunk_index: int, content: str = "") -> DocumentChunk:
    """Helper to create a DocumentChunk."""
    return DocumentChunk(
        id=str(uuid4()),
        org_id=org_id,
        document_id=document_id,
        content=content or f"Chunk {chunk_index} content for doc {document_id[:8]}",
        content_hash=f"hash_{uuid4().hex[:8]}",
        chunk_index=chunk_index,
        chunk_type="text",
        chunking_strategy="recursive",
        token_count=50,
        metadata_json={},
    )


class TestGetMetadataByIds:
    """Tests for DocumentRepository.get_metadata_by_ids()."""

    @pytest.mark.asyncio
    async def test_returns_metadata_for_valid_ids(self, org_id, user_id):
        """Should return id, title, auto_summary, document_type, file_type for matching docs."""
        doc1 = _make_document(org_id, user_id, title="Invoice A", auto_summary="Summary A", document_type="invoice", file_type="pdf")
        doc2 = _make_document(org_id, user_id, title="Report B", auto_summary="Summary B", document_type="report", file_type="docx")

        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.all.return_value = [
            MagicMock(_mapping={"id": doc1.id, "title": doc1.title, "auto_summary": doc1.auto_summary, "document_type": doc1.document_type, "file_type": doc1.file_type}),
            MagicMock(_mapping={"id": doc2.id, "title": doc2.title, "auto_summary": doc2.auto_summary, "document_type": doc2.document_type, "file_type": doc2.file_type}),
        ]
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = DocumentRepository(mock_session)
        result = await repo.get_metadata_by_ids([doc1.id, doc2.id], org_id)

        assert len(result) == 2
        assert result[0]["title"] == "Invoice A"
        assert result[0]["auto_summary"] == "Summary A"
        assert result[1]["title"] == "Report B"
        assert result[1]["file_type"] == "docx"

    @pytest.mark.asyncio
    async def test_excludes_deleted_documents(self, org_id, user_id):
        """Should NOT return soft-deleted documents."""
        doc = _make_document(org_id, user_id, title="Deleted Doc", is_deleted=True)

        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.all.return_value = []  # Deleted doc excluded by query
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = DocumentRepository(mock_session)
        result = await repo.get_metadata_by_ids([doc.id], org_id)

        assert len(result) == 0

    @pytest.mark.asyncio
    async def test_returns_empty_for_nonexistent_ids(self, org_id):
        """Should return empty list for IDs that don't exist."""
        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.all.return_value = []
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = DocumentRepository(mock_session)
        result = await repo.get_metadata_by_ids([str(uuid4()), str(uuid4())], org_id)

        assert result == []

    @pytest.mark.asyncio
    async def test_org_isolation(self, org_id, other_org_id, user_id):
        """Should only return documents belonging to the specified org."""
        doc = _make_document(other_org_id, user_id, title="Other Org Doc")

        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.all.return_value = []  # Doc belongs to other_org_id, not org_id
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = DocumentRepository(mock_session)
        result = await repo.get_metadata_by_ids([doc.id], org_id)

        assert len(result) == 0

    @pytest.mark.asyncio
    async def test_returns_empty_for_empty_ids(self, org_id):
        """Should return empty list when given empty document_ids."""
        mock_session = AsyncMock()
        repo = DocumentRepository(mock_session)
        result = await repo.get_metadata_by_ids([], org_id)

        assert result == []


class TestGetTopChunksByDocuments:
    """Tests for DocumentChunkRepository.get_top_chunks_by_documents()."""

    @pytest.mark.asyncio
    async def test_returns_first_chunks_by_index(self, org_id):
        """Should return chunks ordered by chunk_index."""
        doc_id = str(uuid4())
        chunks = [
            _make_chunk(doc_id, org_id, 0, "First chunk"),
            _make_chunk(doc_id, org_id, 1, "Second chunk"),
            _make_chunk(doc_id, org_id, 2, "Third chunk"),
        ]

        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = chunks
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = DocumentChunkRepository(mock_session)
        result = await repo.get_top_chunks_by_documents([doc_id], org_id, max_total=10)

        assert len(result) == 3
        assert result[0].content == "First chunk"
        assert result[1].content == "Second chunk"
        assert result[2].content == "Third chunk"

    @pytest.mark.asyncio
    async def test_respects_max_total(self, org_id):
        """Should not return more chunks than max_total."""
        doc_id = str(uuid4())
        chunks = [_make_chunk(doc_id, org_id, i) for i in range(5)]

        mock_session = AsyncMock()
        mock_result = MagicMock()
        # DB query already uses LIMIT, so mock returns capped results
        mock_result.scalars.return_value.all.return_value = chunks[:3]
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = DocumentChunkRepository(mock_session)
        result = await repo.get_top_chunks_by_documents([doc_id], org_id, max_total=3)

        assert len(result) <= 3

    @pytest.mark.asyncio
    async def test_empty_when_no_chunks(self, org_id):
        """Should return empty list when documents have no chunks."""
        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = DocumentChunkRepository(mock_session)
        result = await repo.get_top_chunks_by_documents([str(uuid4())], org_id, max_total=10)

        assert result == []

    @pytest.mark.asyncio
    async def test_returns_empty_for_empty_document_ids(self, org_id):
        """Should return empty list when given empty document_ids."""
        mock_session = AsyncMock()
        repo = DocumentChunkRepository(mock_session)
        result = await repo.get_top_chunks_by_documents([], org_id, max_total=10)

        assert result == []

    @pytest.mark.asyncio
    async def test_multiple_documents(self, org_id):
        """Should return chunks from multiple documents."""
        doc1_id = str(uuid4())
        doc2_id = str(uuid4())
        chunks = [
            _make_chunk(doc1_id, org_id, 0, "Doc1 chunk 0"),
            _make_chunk(doc1_id, org_id, 1, "Doc1 chunk 1"),
            _make_chunk(doc2_id, org_id, 0, "Doc2 chunk 0"),
            _make_chunk(doc2_id, org_id, 1, "Doc2 chunk 1"),
        ]

        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = chunks
        mock_session.execute = AsyncMock(return_value=mock_result)

        repo = DocumentChunkRepository(mock_session)
        result = await repo.get_top_chunks_by_documents([doc1_id, doc2_id], org_id, max_total=10)

        assert len(result) == 4
        doc_ids_in_result = {c.document_id for c in result}
        assert doc1_id in doc_ids_in_result
        assert doc2_id in doc_ids_in_result
