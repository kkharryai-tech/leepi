"""
Tests for document models.

Tests model creation, relationships, and methods.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from app.business.documents.models import (
    Document,
    DocumentChunk,
    DocumentCollection,
    DocumentTag,
    DocumentStatus,
    ChunkType,
)


class TestDocument:
    """Tests for Document model."""

    def test_document_creation(self, org_id, user_id):
        """Test creating a document with required fields."""
        doc = Document(
            org_id=org_id,
            created_by_id=user_id,
            title="Test Document",
            filename="test.pdf",
            file_type="pdf",
            file_size=1024,
            mime_type="application/pdf",
            storage_path="documents/test.pdf",
            status=DocumentStatus.PENDING,  # Explicitly set since SQLAlchemy defaults apply at flush
        )

        assert doc.title == "Test Document"
        assert doc.filename == "test.pdf"
        assert doc.file_type == "pdf"
        assert doc.file_size == 1024
        assert doc.mime_type == "application/pdf"
        assert doc.status == DocumentStatus.PENDING
        assert doc.org_id == org_id
        assert doc.created_by_id == user_id

    def test_document_default_status(self, sample_document):
        """Test that default status is PENDING."""
        assert sample_document.status == DocumentStatus.PENDING

    def test_is_processed_property(self, sample_document):
        """Test is_processed property."""
        assert sample_document.is_processed is False

        sample_document.status = DocumentStatus.COMPLETED
        assert sample_document.is_processed is True

    def test_is_processing_property(self, sample_document):
        """Test is_processing property."""
        assert sample_document.is_processing is False

        sample_document.status = DocumentStatus.PROCESSING
        assert sample_document.is_processing is True

    def test_is_failed_property(self, sample_document):
        """Test is_failed property."""
        assert sample_document.is_failed is False

        sample_document.status = DocumentStatus.FAILED
        assert sample_document.is_failed is True

    def test_start_processing(self, sample_document):
        """Test start_processing method."""
        sample_document.start_processing()

        assert sample_document.status == DocumentStatus.PROCESSING
        assert sample_document.processing_started_at is not None
        assert sample_document.processing_error is None

    def test_complete_processing(self, sample_document):
        """Test complete_processing method."""
        sample_document.start_processing()
        sample_document.complete_processing(
            page_count=5,
            word_count=500,
            language="en",
        )

        assert sample_document.status == DocumentStatus.COMPLETED
        assert sample_document.processing_completed_at is not None
        assert sample_document.page_count == 5
        assert sample_document.word_count == 500
        assert sample_document.language == "en"

    def test_fail_processing(self, sample_document):
        """Test fail_processing method."""
        sample_document.start_processing()
        sample_document.fail_processing("Test error message")

        assert sample_document.status == DocumentStatus.FAILED
        assert sample_document.processing_error == "Test error message"
        assert sample_document.processing_completed_at is not None

    def test_reset_for_reprocessing(self, processed_document):
        """Test reset_for_reprocessing method."""
        processed_document.reset_for_reprocessing()

        assert processed_document.status == DocumentStatus.PENDING
        assert processed_document.processing_error is None
        assert processed_document.processing_started_at is None
        assert processed_document.processing_completed_at is None

    def test_processing_time_ms(self, sample_document):
        """Test processing_time_ms property."""
        # Not processed yet
        assert sample_document.processing_time_ms is None

        # Simulate processing
        sample_document.start_processing()
        sample_document.complete_processing()

        # Should have processing time
        assert sample_document.processing_time_ms is not None
        assert sample_document.processing_time_ms >= 0


class TestDocumentChunk:
    """Tests for DocumentChunk model."""

    def test_chunk_creation(self, org_id, document_id):
        """Test creating a chunk with required fields."""
        chunk = DocumentChunk(
            org_id=org_id,
            document_id=document_id,
            content="Test chunk content",
            content_hash="abc123",
            chunk_index=0,
            chunking_strategy="recursive",
            token_count=5,
            chunk_type=ChunkType.TEXT,  # Explicitly set since SQLAlchemy defaults apply at flush
        )

        assert chunk.content == "Test chunk content"
        assert chunk.content_hash == "abc123"
        assert chunk.chunk_index == 0
        assert chunk.chunking_strategy == "recursive"
        assert chunk.token_count == 5
        assert chunk.chunk_type == ChunkType.TEXT

    def test_has_embedding_property(self, sample_chunk):
        """Test has_embedding property."""
        assert sample_chunk.has_embedding is False

        sample_chunk.embedding_id = "emb-123"
        assert sample_chunk.has_embedding is True


class TestDocumentCollection:
    """Tests for DocumentCollection model."""

    def test_collection_creation(self, org_id, user_id):
        """Test creating a collection."""
        collection = DocumentCollection(
            org_id=org_id,
            created_by_id=user_id,
            name="Test Collection",
            description="A test collection",
            color="#FF5733",
            is_default=False,  # Explicitly set since SQLAlchemy defaults apply at flush
        )

        assert collection.name == "Test Collection"
        assert collection.description == "A test collection"
        assert collection.color == "#FF5733"
        assert collection.is_default is False

    def test_default_collection(self, org_id, user_id):
        """Test creating a default collection."""
        collection = DocumentCollection(
            org_id=org_id,
            created_by_id=user_id,
            name="Default",
            is_default=True,
        )

        assert collection.is_default is True


class TestDocumentTag:
    """Tests for DocumentTag model."""

    def test_tag_creation(self, org_id, user_id):
        """Test creating a tag."""
        tag = DocumentTag(
            org_id=org_id,
            created_by_id=user_id,
            name="important",
            color="#FF0000",
        )

        assert tag.name == "important"
        assert tag.color == "#FF0000"

    def test_tag_without_color(self, org_id, user_id):
        """Test creating a tag without color."""
        tag = DocumentTag(
            org_id=org_id,
            created_by_id=user_id,
            name="simple-tag",
        )

        assert tag.name == "simple-tag"
        assert tag.color is None


class TestDocumentStatus:
    """Tests for DocumentStatus constants."""

    def test_status_values(self):
        """Test status constant values."""
        assert DocumentStatus.PENDING == "pending"
        assert DocumentStatus.PROCESSING == "processing"
        assert DocumentStatus.COMPLETED == "completed"
        assert DocumentStatus.FAILED == "failed"


class TestChunkType:
    """Tests for ChunkType constants."""

    def test_chunk_type_values(self):
        """Test chunk type constant values."""
        assert ChunkType.TEXT == "text"
        assert ChunkType.TABLE == "table"
        assert ChunkType.IMAGE_CAPTION == "image_caption"
        assert ChunkType.HEADING == "heading"
        assert ChunkType.CODE == "code"
