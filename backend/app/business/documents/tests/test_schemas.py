"""
Tests for document schemas.

Tests Pydantic schema validation and serialization.
"""

import pytest
from datetime import datetime
from pydantic import ValidationError

from app.business.documents.schemas import (
    DocumentUploadRequest,
    DocumentUpdateRequest,
    DocumentListRequest,
    ChunkingConfigRequest,
    ReprocessRequest,
    BulkDeleteRequest,
    CollectionCreateRequest,
    CollectionUpdateRequest,
    TagCreateRequest,
    DocumentResponse,
    DocumentChunkResponse,
    ProcessingStatusResponse,
    DocumentStatsResponse,
    DocumentStatusEnum,
    ChunkingStrategyEnum,
    SortByEnum,
    SortOrderEnum,
)


class TestDocumentUploadRequest:
    """Tests for DocumentUploadRequest schema."""

    def test_valid_request(self):
        """Test valid upload request."""
        request = DocumentUploadRequest(
            title="Test Document",
            collection_id="col-123",
            tags=["tag1", "tag2"],
            metadata={"key": "value"},
        )

        assert request.title == "Test Document"
        assert request.collection_id == "col-123"
        assert request.tags == ["tag1", "tag2"]
        assert request.metadata == {"key": "value"}

    def test_default_values(self):
        """Test default values."""
        request = DocumentUploadRequest()

        assert request.title is None
        assert request.collection_id is None
        assert request.tags == []
        assert request.metadata == {}

    def test_title_max_length(self):
        """Test title max length validation."""
        with pytest.raises(ValidationError):
            DocumentUploadRequest(title="x" * 501)

    def test_tag_validation(self):
        """Test tag name validation."""
        with pytest.raises(ValidationError):
            DocumentUploadRequest(tags=["", "valid"])  # Empty tag

        with pytest.raises(ValidationError):
            DocumentUploadRequest(tags=["x" * 101])  # Tag too long


class TestDocumentUpdateRequest:
    """Tests for DocumentUpdateRequest schema."""

    def test_valid_request(self):
        """Test valid update request."""
        request = DocumentUpdateRequest(
            title="New Title",
            tags=["new-tag"],
        )

        assert request.title == "New Title"
        assert request.tags == ["new-tag"]

    def test_partial_update(self):
        """Test partial update (only some fields)."""
        request = DocumentUpdateRequest(title="Only Title")

        assert request.title == "Only Title"
        assert request.collection_id is None
        assert request.tags is None
        assert request.metadata is None


class TestDocumentListRequest:
    """Tests for DocumentListRequest schema."""

    def test_default_values(self):
        """Test default pagination values."""
        request = DocumentListRequest()

        assert request.page == 1
        assert request.page_size == 20
        assert request.status is None
        assert request.file_type is None
        assert request.sort_by == SortByEnum.CREATED_AT
        assert request.sort_order == SortOrderEnum.DESC

    def test_page_validation(self):
        """Test page number validation."""
        with pytest.raises(ValidationError):
            DocumentListRequest(page=0)  # Must be >= 1

    def test_page_size_validation(self):
        """Test page size validation."""
        with pytest.raises(ValidationError):
            DocumentListRequest(page_size=0)  # Must be >= 1

        with pytest.raises(ValidationError):
            DocumentListRequest(page_size=101)  # Must be <= 100

    def test_status_filter(self):
        """Test status filter."""
        request = DocumentListRequest(status=DocumentStatusEnum.COMPLETED)
        assert request.status == DocumentStatusEnum.COMPLETED


class TestChunkingConfigRequest:
    """Tests for ChunkingConfigRequest schema."""

    def test_default_values(self):
        """Test default chunking values."""
        config = ChunkingConfigRequest()

        assert config.strategy == ChunkingStrategyEnum.RECURSIVE
        assert config.chunk_size == 1000
        assert config.chunk_overlap == 200

    def test_chunk_size_validation(self):
        """Test chunk size bounds."""
        with pytest.raises(ValidationError):
            ChunkingConfigRequest(chunk_size=50)  # Min is 100

        with pytest.raises(ValidationError):
            ChunkingConfigRequest(chunk_size=5000)  # Max is 4000

    def test_overlap_validation(self):
        """Test overlap cannot exceed chunk size."""
        with pytest.raises(ValidationError):
            ChunkingConfigRequest(chunk_size=500, chunk_overlap=600)

    def test_semantic_strategy(self):
        """Test semantic chunking strategy."""
        config = ChunkingConfigRequest(strategy=ChunkingStrategyEnum.SEMANTIC)
        assert config.strategy == ChunkingStrategyEnum.SEMANTIC


class TestReprocessRequest:
    """Tests for ReprocessRequest schema."""

    def test_default_values(self):
        """Test default reprocess values."""
        request = ReprocessRequest()

        assert request.chunking_config is None
        assert request.force is False

    def test_force_reprocess(self):
        """Test force reprocess flag."""
        request = ReprocessRequest(force=True)
        assert request.force is True


class TestBulkDeleteRequest:
    """Tests for BulkDeleteRequest schema."""

    def test_valid_request(self):
        """Test valid bulk delete request."""
        request = BulkDeleteRequest(
            document_ids=["doc-1", "doc-2", "doc-3"]
        )

        assert len(request.document_ids) == 3

    def test_empty_list(self):
        """Test empty document IDs list."""
        with pytest.raises(ValidationError):
            BulkDeleteRequest(document_ids=[])

    def test_too_many_documents(self):
        """Test exceeding max documents."""
        with pytest.raises(ValidationError):
            BulkDeleteRequest(document_ids=["doc"] * 101)  # Max is 100


class TestCollectionCreateRequest:
    """Tests for CollectionCreateRequest schema."""

    def test_valid_request(self):
        """Test valid collection creation."""
        request = CollectionCreateRequest(
            name="My Collection",
            description="A collection of documents",
            color="#FF5733",
            icon="folder",
        )

        assert request.name == "My Collection"
        assert request.description == "A collection of documents"
        assert request.color == "#FF5733"
        assert request.icon == "folder"

    def test_name_required(self):
        """Test name is required."""
        with pytest.raises(ValidationError):
            CollectionCreateRequest()

    def test_invalid_color(self):
        """Test invalid color format."""
        with pytest.raises(ValidationError):
            CollectionCreateRequest(name="Test", color="red")  # Must be hex


class TestTagCreateRequest:
    """Tests for TagCreateRequest schema."""

    def test_valid_request(self):
        """Test valid tag creation."""
        request = TagCreateRequest(
            name="important",
            color="#FF0000",
        )

        assert request.name == "important"
        assert request.color == "#FF0000"

    def test_name_required(self):
        """Test name is required."""
        with pytest.raises(ValidationError):
            TagCreateRequest()


class TestDocumentResponse:
    """Tests for DocumentResponse schema."""

    def test_from_attributes(self):
        """Test creating response from model attributes."""
        response = DocumentResponse(
            id="doc-123",
            title="Test Doc",
            filename="test.pdf",
            file_type="pdf",
            file_size=1024,
            mime_type="application/pdf",
            status=DocumentStatusEnum.COMPLETED,
            page_count=5,
            word_count=500,
            chunk_count=10,
            created_at=datetime.utcnow(),
        )

        assert response.id == "doc-123"
        assert response.status == DocumentStatusEnum.COMPLETED
        assert response.chunk_count == 10


class TestDocumentChunkResponse:
    """Tests for DocumentChunkResponse schema."""

    def test_chunk_response(self):
        """Test chunk response creation."""
        response = DocumentChunkResponse(
            id="chunk-1",
            document_id="doc-1",
            org_id="org-1",
            content="Chunk content",
            chunk_index=0,
            chunk_type="text",
            chunking_strategy="recursive",
            token_count=10,
        )

        assert response.content == "Chunk content"
        assert response.token_count == 10


class TestProcessingStatusResponse:
    """Tests for ProcessingStatusResponse schema."""

    def test_status_response(self):
        """Test processing status response."""
        response = ProcessingStatusResponse(
            document_id="doc-1",
            status=DocumentStatusEnum.PROCESSING,
            progress_percent=50,
            current_step="Extracting text",
        )

        assert response.progress_percent == 50
        assert response.current_step == "Extracting text"


class TestDocumentStatsResponse:
    """Tests for DocumentStatsResponse schema."""

    def test_stats_response(self):
        """Test stats response creation."""
        response = DocumentStatsResponse(
            total_documents=100,
            total_chunks=1000,
            total_size_bytes=1024 * 1024 * 100,
            by_status={"completed": 80, "pending": 20},
            by_file_type={"pdf": 50, "docx": 30, "txt": 20},
            processing_queue_size=5,
        )

        assert response.total_documents == 100
        assert response.total_chunks == 1000
        assert response.by_status["completed"] == 80


class TestEnums:
    """Tests for enum values."""

    def test_document_status_enum(self):
        """Test DocumentStatusEnum values."""
        assert DocumentStatusEnum.PENDING == "pending"
        assert DocumentStatusEnum.PROCESSING == "processing"
        assert DocumentStatusEnum.COMPLETED == "completed"
        assert DocumentStatusEnum.FAILED == "failed"

    def test_chunking_strategy_enum(self):
        """Test ChunkingStrategyEnum values."""
        assert ChunkingStrategyEnum.RECURSIVE == "recursive"
        assert ChunkingStrategyEnum.SEMANTIC == "semantic"

    def test_sort_by_enum(self):
        """Test SortByEnum values."""
        assert SortByEnum.CREATED_AT == "created_at"
        assert SortByEnum.UPDATED_AT == "updated_at"
        assert SortByEnum.TITLE == "title"
        assert SortByEnum.FILE_SIZE == "file_size"

    def test_sort_order_enum(self):
        """Test SortOrderEnum values."""
        assert SortOrderEnum.ASC == "asc"
        assert SortOrderEnum.DESC == "desc"
