"""
Tests for document repositories.

Tests data access layer with mocked database session.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from app.business.documents.repository import (
    DocumentRepository,
    DocumentChunkRepository,
    DocumentCollectionRepository,
    DocumentTagRepository,
)
from app.business.documents.models import (
    Document,
    DocumentChunk,
    DocumentCollection,
    DocumentTag,
    DocumentStatus,
)
from app.business.documents.schemas import (
    DocumentListRequest,
    SortByEnum,
    SortOrderEnum,
    DocumentStatusEnum,
)


class TestDocumentRepository:
    """Tests for DocumentRepository."""

    @pytest.fixture
    def mock_session(self):
        """Create a mock async session."""
        session = AsyncMock(spec=AsyncSession)
        return session

    @pytest.fixture
    def repository(self, mock_session):
        """Create repository with mock session."""
        return DocumentRepository(mock_session)

    @pytest.mark.asyncio
    async def test_create_document(self, repository, mock_session, sample_document):
        """Test creating a document."""
        mock_session.flush = AsyncMock()
        mock_session.refresh = AsyncMock()

        result = await repository.create(sample_document)

        mock_session.add.assert_called_once_with(sample_document)
        mock_session.flush.assert_called_once()
        mock_session.refresh.assert_called_once_with(sample_document)
        assert result == sample_document

    @pytest.mark.asyncio
    async def test_get_by_id_found(self, repository, mock_session, sample_document):
        """Test getting a document by ID when it exists."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_document
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repository.get_by_id(
            sample_document.id, sample_document.org_id
        )

        assert result == sample_document
        mock_session.execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_by_id_not_found(self, repository, mock_session, org_id):
        """Test getting a document by ID when it doesn't exist."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repository.get_by_id("nonexistent-id", org_id)

        assert result is None

    @pytest.mark.asyncio
    async def test_get_by_id_include_deleted(
        self, repository, mock_session, sample_document
    ):
        """Test getting a deleted document with include_deleted=True."""
        sample_document.is_deleted = True
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_document
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repository.get_by_id(
            sample_document.id, sample_document.org_id, include_deleted=True
        )

        assert result == sample_document

    @pytest.mark.asyncio
    async def test_list_documents_basic(self, repository, mock_session, sample_document):
        """Test listing documents with basic pagination."""
        mock_count_result = MagicMock()
        mock_count_result.scalar.return_value = 1

        mock_list_result = MagicMock()
        mock_scalars = MagicMock()
        mock_scalars.unique.return_value.all.return_value = [sample_document]
        mock_list_result.scalars.return_value = mock_scalars

        mock_session.execute = AsyncMock(
            side_effect=[mock_count_result, mock_list_result]
        )

        filters = DocumentListRequest(page=1, page_size=20)
        documents, total = await repository.list(sample_document.org_id, filters)

        assert len(documents) == 1
        assert total == 1

    @pytest.mark.asyncio
    async def test_list_documents_with_status_filter(
        self, repository, mock_session, org_id
    ):
        """Test listing documents filtered by status."""
        mock_count_result = MagicMock()
        mock_count_result.scalar.return_value = 0

        mock_list_result = MagicMock()
        mock_scalars = MagicMock()
        mock_scalars.unique.return_value.all.return_value = []
        mock_list_result.scalars.return_value = mock_scalars

        mock_session.execute = AsyncMock(
            side_effect=[mock_count_result, mock_list_result]
        )

        filters = DocumentListRequest(
            page=1,
            page_size=20,
            status=DocumentStatusEnum.COMPLETED,
        )
        documents, total = await repository.list(org_id, filters)

        assert len(documents) == 0
        assert total == 0

    @pytest.mark.asyncio
    async def test_list_documents_with_search(self, repository, mock_session, org_id):
        """Test listing documents with search filter."""
        mock_count_result = MagicMock()
        mock_count_result.scalar.return_value = 0

        mock_list_result = MagicMock()
        mock_scalars = MagicMock()
        mock_scalars.unique.return_value.all.return_value = []
        mock_list_result.scalars.return_value = mock_scalars

        mock_session.execute = AsyncMock(
            side_effect=[mock_count_result, mock_list_result]
        )

        filters = DocumentListRequest(
            page=1,
            page_size=20,
            search="test",
        )
        documents, total = await repository.list(org_id, filters)

        assert total == 0

    @pytest.mark.asyncio
    async def test_list_documents_sorted_by_title(
        self, repository, mock_session, org_id
    ):
        """Test listing documents sorted by title."""
        mock_count_result = MagicMock()
        mock_count_result.scalar.return_value = 0

        mock_list_result = MagicMock()
        mock_scalars = MagicMock()
        mock_scalars.unique.return_value.all.return_value = []
        mock_list_result.scalars.return_value = mock_scalars

        mock_session.execute = AsyncMock(
            side_effect=[mock_count_result, mock_list_result]
        )

        filters = DocumentListRequest(
            page=1,
            page_size=20,
            sort_by=SortByEnum.TITLE,
            sort_order=SortOrderEnum.ASC,
        )
        documents, total = await repository.list(org_id, filters)

        assert total == 0

    @pytest.mark.asyncio
    async def test_update_document(self, repository, mock_session, sample_document):
        """Test updating a document."""
        mock_session.flush = AsyncMock()
        mock_session.refresh = AsyncMock()

        sample_document.title = "Updated Title"
        result = await repository.update(sample_document)

        mock_session.flush.assert_called_once()
        mock_session.refresh.assert_called_once_with(sample_document)
        assert result == sample_document

    @pytest.mark.asyncio
    async def test_soft_delete_success(self, repository, mock_session, org_id, user_id):
        """Test soft deleting a document."""
        mock_result = MagicMock()
        mock_result.rowcount = 1
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repository.soft_delete("doc-id", org_id, user_id)

        assert result is True
        mock_session.execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_soft_delete_not_found(
        self, repository, mock_session, org_id, user_id
    ):
        """Test soft deleting a nonexistent document."""
        mock_result = MagicMock()
        mock_result.rowcount = 0
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repository.soft_delete("nonexistent-id", org_id, user_id)

        assert result is False

    @pytest.mark.asyncio
    async def test_bulk_soft_delete(self, repository, mock_session, org_id, user_id):
        """Test bulk soft deleting documents."""
        mock_result = MagicMock()
        mock_result.rowcount = 3
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repository.bulk_soft_delete(
            ["doc-1", "doc-2", "doc-3"], org_id, user_id
        )

        assert result == 3

    @pytest.mark.asyncio
    async def test_get_stats(self, repository, mock_session, org_id):
        """Test getting document statistics."""
        # Mock total documents
        mock_total = MagicMock()
        mock_total.scalar.return_value = 100

        # Mock total size
        mock_size = MagicMock()
        mock_size.scalar.return_value = 1024 * 1024

        # Mock by status
        mock_status = MagicMock()
        mock_status.all.return_value = [
            (DocumentStatus.COMPLETED, 80),
            (DocumentStatus.PENDING, 20),
        ]

        # Mock by file type
        mock_type = MagicMock()
        mock_type.all.return_value = [("pdf", 50), ("txt", 50)]

        # Mock total chunks
        mock_chunks = MagicMock()
        mock_chunks.scalar.return_value = 1000

        mock_session.execute = AsyncMock(
            side_effect=[mock_total, mock_size, mock_status, mock_type, mock_chunks]
        )

        stats = await repository.get_stats(org_id)

        assert stats["total_documents"] == 100
        assert stats["total_size_bytes"] == 1024 * 1024
        assert stats["total_chunks"] == 1000

    @pytest.mark.asyncio
    async def test_count_by_status(self, repository, mock_session, org_id):
        """Test counting documents by status."""
        mock_result = MagicMock()
        mock_result.scalar.return_value = 25
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repository.count_by_status(org_id, "completed")

        assert result == 25


class TestDocumentChunkRepository:
    """Tests for DocumentChunkRepository."""

    @pytest.fixture
    def mock_session(self):
        """Create a mock async session."""
        session = AsyncMock(spec=AsyncSession)
        return session

    @pytest.fixture
    def repository(self, mock_session):
        """Create repository with mock session."""
        return DocumentChunkRepository(mock_session)

    @pytest.mark.asyncio
    async def test_create_many(self, repository, mock_session, sample_chunk):
        """Test creating multiple chunks."""
        chunks = [sample_chunk]
        mock_session.flush = AsyncMock()
        mock_session.refresh = AsyncMock()

        result = await repository.create_many(chunks)

        mock_session.add_all.assert_called_once_with(chunks)
        mock_session.flush.assert_called_once()
        assert result == chunks

    @pytest.mark.asyncio
    async def test_get_by_document(self, repository, mock_session, sample_chunk, org_id):
        """Test getting chunks for a document."""
        mock_count_result = MagicMock()
        mock_count_result.scalar.return_value = 1

        mock_list_result = MagicMock()
        mock_list_result.scalars.return_value.all.return_value = [sample_chunk]

        mock_session.execute = AsyncMock(
            side_effect=[mock_count_result, mock_list_result]
        )

        chunks, total = await repository.get_by_document(
            sample_chunk.document_id, org_id
        )

        assert len(chunks) == 1
        assert total == 1

    @pytest.mark.asyncio
    async def test_delete_by_document(self, repository, mock_session):
        """Test deleting chunks for a document."""
        mock_result = MagicMock()
        mock_result.rowcount = 5
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repository.delete_by_document("doc-id")

        assert result == 5

    @pytest.mark.asyncio
    async def test_count_by_document(self, repository, mock_session):
        """Test counting chunks for a document."""
        mock_result = MagicMock()
        mock_result.scalar.return_value = 10
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repository.count_by_document("doc-id")

        assert result == 10

    @pytest.mark.asyncio
    async def test_update_embedding(self, repository, mock_session):
        """Test updating chunk embedding reference."""
        mock_session.execute = AsyncMock()

        await repository.update_embedding(
            "chunk-id", "embedding-id", "text-embedding-ada-002"
        )

        mock_session.execute.assert_called_once()


class TestDocumentCollectionRepository:
    """Tests for DocumentCollectionRepository."""

    @pytest.fixture
    def mock_session(self):
        """Create a mock async session."""
        session = AsyncMock(spec=AsyncSession)
        return session

    @pytest.fixture
    def repository(self, mock_session):
        """Create repository with mock session."""
        return DocumentCollectionRepository(mock_session)

    @pytest.mark.asyncio
    async def test_create_collection(
        self, repository, mock_session, sample_collection
    ):
        """Test creating a collection."""
        mock_session.flush = AsyncMock()
        mock_session.refresh = AsyncMock()

        result = await repository.create(sample_collection)

        mock_session.add.assert_called_once_with(sample_collection)
        assert result == sample_collection

    @pytest.mark.asyncio
    async def test_get_by_id(self, repository, mock_session, sample_collection):
        """Test getting a collection by ID."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_collection
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repository.get_by_id(
            sample_collection.id, sample_collection.org_id
        )

        assert result == sample_collection

    @pytest.mark.asyncio
    async def test_get_by_name(self, repository, mock_session, sample_collection):
        """Test getting a collection by name."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_collection
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repository.get_by_name(
            sample_collection.name, sample_collection.org_id
        )

        assert result == sample_collection

    @pytest.mark.asyncio
    async def test_list_collections(self, repository, mock_session, sample_collection):
        """Test listing collections."""
        mock_count_result = MagicMock()
        mock_count_result.scalar.return_value = 1

        mock_list_result = MagicMock()
        mock_list_result.scalars.return_value.all.return_value = [sample_collection]

        mock_session.execute = AsyncMock(
            side_effect=[mock_count_result, mock_list_result]
        )

        collections, total = await repository.list(sample_collection.org_id)

        assert len(collections) == 1
        assert total == 1

    @pytest.mark.asyncio
    async def test_update_collection(
        self, repository, mock_session, sample_collection
    ):
        """Test updating a collection."""
        mock_session.flush = AsyncMock()
        mock_session.refresh = AsyncMock()

        sample_collection.name = "Updated Collection"
        result = await repository.update(sample_collection)

        mock_session.flush.assert_called_once()
        assert result == sample_collection

    @pytest.mark.asyncio
    async def test_soft_delete_collection(
        self, repository, mock_session, org_id, user_id
    ):
        """Test soft deleting a collection."""
        mock_result = MagicMock()
        mock_result.rowcount = 1
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repository.soft_delete("collection-id", org_id, user_id)

        assert result is True

    @pytest.mark.asyncio
    async def test_add_documents(self, repository, mock_session, user_id):
        """Test adding documents to a collection."""
        mock_result = MagicMock()
        mock_result.rowcount = 2
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.flush = AsyncMock()

        result = await repository.add_documents(
            "collection-id", ["doc-1", "doc-2"], user_id
        )

        assert result == 2

    @pytest.mark.asyncio
    async def test_remove_documents(self, repository, mock_session):
        """Test removing documents from a collection."""
        mock_result = MagicMock()
        mock_result.rowcount = 2
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repository.remove_documents(
            "collection-id", ["doc-1", "doc-2"]
        )

        assert result == 2


class TestDocumentTagRepository:
    """Tests for DocumentTagRepository."""

    @pytest.fixture
    def mock_session(self):
        """Create a mock async session."""
        session = AsyncMock(spec=AsyncSession)
        return session

    @pytest.fixture
    def repository(self, mock_session):
        """Create repository with mock session."""
        return DocumentTagRepository(mock_session)

    @pytest.mark.asyncio
    async def test_create_tag(self, repository, mock_session, sample_tag):
        """Test creating a tag."""
        mock_session.flush = AsyncMock()
        mock_session.refresh = AsyncMock()

        result = await repository.create(sample_tag)

        mock_session.add.assert_called_once_with(sample_tag)
        assert result == sample_tag

    @pytest.mark.asyncio
    async def test_get_by_id(self, repository, mock_session, sample_tag):
        """Test getting a tag by ID."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_tag
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repository.get_by_id(sample_tag.id, sample_tag.org_id)

        assert result == sample_tag

    @pytest.mark.asyncio
    async def test_get_by_name(self, repository, mock_session, sample_tag):
        """Test getting a tag by name."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_tag
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repository.get_by_name(sample_tag.name, sample_tag.org_id)

        assert result == sample_tag

    @pytest.mark.asyncio
    async def test_get_or_create_existing(self, repository, mock_session, sample_tag):
        """Test get_or_create when tag exists."""
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sample_tag
        mock_session.execute = AsyncMock(return_value=mock_result)

        tag, created = await repository.get_or_create(
            sample_tag.name, sample_tag.org_id
        )

        assert tag == sample_tag
        assert created is False

    @pytest.mark.asyncio
    async def test_get_or_create_new(self, repository, mock_session, org_id, user_id):
        """Test get_or_create when tag doesn't exist."""
        # First call returns None (tag doesn't exist)
        mock_result_none = MagicMock()
        mock_result_none.scalar_one_or_none.return_value = None

        # Second call for create
        mock_session.execute = AsyncMock(return_value=mock_result_none)
        mock_session.flush = AsyncMock()
        mock_session.refresh = AsyncMock()
        mock_session.add = MagicMock()

        tag, created = await repository.get_or_create("new-tag", org_id, user_id)

        assert tag is not None
        assert tag.name == "new-tag"
        assert created is True

    @pytest.mark.asyncio
    async def test_list_tags(self, repository, mock_session, sample_tag):
        """Test listing tags."""
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = [sample_tag]
        mock_session.execute = AsyncMock(return_value=mock_result)

        tags = await repository.list(sample_tag.org_id)

        assert len(tags) == 1
        assert tags[0] == sample_tag

    @pytest.mark.asyncio
    async def test_delete_tag(self, repository, mock_session, org_id):
        """Test deleting a tag."""
        mock_delete_assoc = MagicMock()
        mock_delete_tag = MagicMock()
        mock_delete_tag.rowcount = 1
        mock_session.execute = AsyncMock(
            side_effect=[mock_delete_assoc, mock_delete_tag]
        )

        result = await repository.delete("tag-id", org_id)

        assert result is True
        assert mock_session.execute.call_count == 2

    @pytest.mark.asyncio
    async def test_add_to_document(self, repository, mock_session):
        """Test adding a tag to a document."""
        mock_session.execute = AsyncMock()
        mock_session.flush = AsyncMock()

        result = await repository.add_to_document("tag-id", "doc-id")

        assert result is True

    @pytest.mark.asyncio
    async def test_add_to_document_duplicate(self, repository, mock_session):
        """Test adding a duplicate tag to a document."""
        mock_session.execute = AsyncMock(side_effect=Exception("Duplicate"))

        result = await repository.add_to_document("tag-id", "doc-id")

        assert result is False

    @pytest.mark.asyncio
    async def test_remove_from_document(self, repository, mock_session):
        """Test removing a tag from a document."""
        mock_result = MagicMock()
        mock_result.rowcount = 1
        mock_session.execute = AsyncMock(return_value=mock_result)

        result = await repository.remove_from_document("tag-id", "doc-id")

        assert result is True
