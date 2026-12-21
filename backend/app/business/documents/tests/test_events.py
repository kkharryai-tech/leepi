"""
Tests for document domain events.

Tests event creation and properties.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from app.business.documents.events import (
    DocumentUploaded,
    DocumentProcessingStarted,
    DocumentProcessed,
    DocumentProcessingFailed,
    DocumentDeleted,
    DocumentReprocessed,
    ChunksGenerated,
    CollectionCreated,
    CollectionDeleted,
    DocumentAddedToCollection,
    DocumentRemovedFromCollection,
    TagCreated,
    TagDeleted,
    DocumentTagged,
    DocumentUntagged,
    BulkDocumentsDeleted,
)


class TestDocumentUploaded:
    """Tests for DocumentUploaded event."""

    def test_event_creation(self, org_id, user_id):
        """Test creating a DocumentUploaded event."""
        event = DocumentUploaded(
            org_id=org_id,
            user_id=user_id,
            document_id="doc-123",
            filename="test.pdf",
            file_type="pdf",
            file_size=1024,
            mime_type="application/pdf",
        )

        assert event.document_id == "doc-123"
        assert event.filename == "test.pdf"
        assert event.file_type == "pdf"
        assert event.file_size == 1024
        assert event.mime_type == "application/pdf"
        assert event.org_id == org_id
        assert event.user_id == user_id

    def test_event_type(self, org_id, user_id):
        """Test event type property."""
        event = DocumentUploaded(
            org_id=org_id,
            user_id=user_id,
            document_id="doc-123",
        )

        assert event.event_type == "document.uploaded"

    def test_default_values(self, org_id, user_id):
        """Test default values for optional fields."""
        event = DocumentUploaded(org_id=org_id, user_id=user_id)

        assert event.document_id == ""
        assert event.filename == ""
        assert event.file_type == ""
        assert event.file_size == 0
        assert event.mime_type == ""


class TestDocumentProcessingStarted:
    """Tests for DocumentProcessingStarted event."""

    def test_event_creation(self, org_id, user_id):
        """Test creating a DocumentProcessingStarted event."""
        event = DocumentProcessingStarted(
            org_id=org_id,
            user_id=user_id,
            document_id="doc-123",
            processor_type="pdf",
        )

        assert event.document_id == "doc-123"
        assert event.processor_type == "pdf"

    def test_event_type(self, org_id, user_id):
        """Test event type property."""
        event = DocumentProcessingStarted(org_id=org_id, user_id=user_id)

        assert event.event_type == "document.processing_started"


class TestDocumentProcessed:
    """Tests for DocumentProcessed event."""

    def test_event_creation(self, org_id, user_id):
        """Test creating a DocumentProcessed event."""
        event = DocumentProcessed(
            org_id=org_id,
            user_id=user_id,
            document_id="doc-123",
            chunk_count=10,
            processing_time_ms=1500,
            page_count=5,
            word_count=500,
        )

        assert event.document_id == "doc-123"
        assert event.chunk_count == 10
        assert event.processing_time_ms == 1500
        assert event.page_count == 5
        assert event.word_count == 500

    def test_event_type(self, org_id, user_id):
        """Test event type property."""
        event = DocumentProcessed(org_id=org_id, user_id=user_id)

        assert event.event_type == "document.processed"

    def test_optional_fields(self, org_id, user_id):
        """Test optional page_count and word_count."""
        event = DocumentProcessed(
            org_id=org_id,
            user_id=user_id,
            document_id="doc-123",
        )

        assert event.page_count is None
        assert event.word_count is None


class TestDocumentProcessingFailed:
    """Tests for DocumentProcessingFailed event."""

    def test_event_creation(self, org_id, user_id):
        """Test creating a DocumentProcessingFailed event."""
        event = DocumentProcessingFailed(
            org_id=org_id,
            user_id=user_id,
            document_id="doc-123",
            error="Failed to parse PDF",
            error_type="ParseError",
            retry_count=1,
        )

        assert event.document_id == "doc-123"
        assert event.error == "Failed to parse PDF"
        assert event.error_type == "ParseError"
        assert event.retry_count == 1

    def test_event_type(self, org_id, user_id):
        """Test event type property."""
        event = DocumentProcessingFailed(org_id=org_id, user_id=user_id)

        assert event.event_type == "document.processing_failed"


class TestDocumentDeleted:
    """Tests for DocumentDeleted event."""

    def test_event_creation(self, org_id, user_id):
        """Test creating a DocumentDeleted event."""
        event = DocumentDeleted(
            org_id=org_id,
            user_id=user_id,
            document_id="doc-123",
            filename="test.pdf",
            was_processed=True,
        )

        assert event.document_id == "doc-123"
        assert event.filename == "test.pdf"
        assert event.was_processed is True

    def test_event_type(self, org_id, user_id):
        """Test event type property."""
        event = DocumentDeleted(org_id=org_id, user_id=user_id)

        assert event.event_type == "document.deleted"


class TestDocumentReprocessed:
    """Tests for DocumentReprocessed event."""

    def test_event_creation(self, org_id, user_id):
        """Test creating a DocumentReprocessed event."""
        event = DocumentReprocessed(
            org_id=org_id,
            user_id=user_id,
            document_id="doc-123",
            previous_chunk_count=5,
            new_chunk_count=8,
            reason="config_change",
        )

        assert event.document_id == "doc-123"
        assert event.previous_chunk_count == 5
        assert event.new_chunk_count == 8
        assert event.reason == "config_change"

    def test_event_type(self, org_id, user_id):
        """Test event type property."""
        event = DocumentReprocessed(org_id=org_id, user_id=user_id)

        assert event.event_type == "document.reprocessed"


class TestChunksGenerated:
    """Tests for ChunksGenerated event."""

    def test_event_creation(self, org_id, user_id):
        """Test creating a ChunksGenerated event."""
        event = ChunksGenerated(
            org_id=org_id,
            user_id=user_id,
            document_id="doc-123",
            chunk_count=10,
            strategy="recursive",
            avg_tokens_per_chunk=256.5,
            total_tokens=2565,
        )

        assert event.document_id == "doc-123"
        assert event.chunk_count == 10
        assert event.strategy == "recursive"
        assert event.avg_tokens_per_chunk == 256.5
        assert event.total_tokens == 2565

    def test_event_type(self, org_id, user_id):
        """Test event type property."""
        event = ChunksGenerated(org_id=org_id, user_id=user_id)

        assert event.event_type == "chunks.generated"


class TestCollectionCreated:
    """Tests for CollectionCreated event."""

    def test_event_creation(self, org_id, user_id):
        """Test creating a CollectionCreated event."""
        event = CollectionCreated(
            org_id=org_id,
            user_id=user_id,
            collection_id="col-123",
            name="Research Papers",
        )

        assert event.collection_id == "col-123"
        assert event.name == "Research Papers"

    def test_event_type(self, org_id, user_id):
        """Test event type property."""
        event = CollectionCreated(org_id=org_id, user_id=user_id)

        assert event.event_type == "collection.created"


class TestCollectionDeleted:
    """Tests for CollectionDeleted event."""

    def test_event_creation(self, org_id, user_id):
        """Test creating a CollectionDeleted event."""
        event = CollectionDeleted(
            org_id=org_id,
            user_id=user_id,
            collection_id="col-123",
            name="Research Papers",
            document_count=15,
        )

        assert event.collection_id == "col-123"
        assert event.name == "Research Papers"
        assert event.document_count == 15

    def test_event_type(self, org_id, user_id):
        """Test event type property."""
        event = CollectionDeleted(org_id=org_id, user_id=user_id)

        assert event.event_type == "collection.deleted"


class TestDocumentAddedToCollection:
    """Tests for DocumentAddedToCollection event."""

    def test_event_creation(self, org_id, user_id):
        """Test creating a DocumentAddedToCollection event."""
        event = DocumentAddedToCollection(
            org_id=org_id,
            user_id=user_id,
            document_id="doc-123",
            collection_id="col-123",
            collection_name="Research Papers",
        )

        assert event.document_id == "doc-123"
        assert event.collection_id == "col-123"
        assert event.collection_name == "Research Papers"

    def test_event_type(self, org_id, user_id):
        """Test event type property."""
        event = DocumentAddedToCollection(org_id=org_id, user_id=user_id)

        assert event.event_type == "document.added_to_collection"


class TestDocumentRemovedFromCollection:
    """Tests for DocumentRemovedFromCollection event."""

    def test_event_creation(self, org_id, user_id):
        """Test creating a DocumentRemovedFromCollection event."""
        event = DocumentRemovedFromCollection(
            org_id=org_id,
            user_id=user_id,
            document_id="doc-123",
            collection_id="col-123",
            collection_name="Research Papers",
        )

        assert event.document_id == "doc-123"
        assert event.collection_id == "col-123"
        assert event.collection_name == "Research Papers"

    def test_event_type(self, org_id, user_id):
        """Test event type property."""
        event = DocumentRemovedFromCollection(org_id=org_id, user_id=user_id)

        assert event.event_type == "document.removed_from_collection"


class TestTagCreated:
    """Tests for TagCreated event."""

    def test_event_creation(self, org_id, user_id):
        """Test creating a TagCreated event."""
        event = TagCreated(
            org_id=org_id,
            user_id=user_id,
            tag_id="tag-123",
            name="important",
        )

        assert event.tag_id == "tag-123"
        assert event.name == "important"

    def test_event_type(self, org_id, user_id):
        """Test event type property."""
        event = TagCreated(org_id=org_id, user_id=user_id)

        assert event.event_type == "tag.created"


class TestTagDeleted:
    """Tests for TagDeleted event."""

    def test_event_creation(self, org_id, user_id):
        """Test creating a TagDeleted event."""
        event = TagDeleted(
            org_id=org_id,
            user_id=user_id,
            tag_id="tag-123",
            name="important",
        )

        assert event.tag_id == "tag-123"
        assert event.name == "important"

    def test_event_type(self, org_id, user_id):
        """Test event type property."""
        event = TagDeleted(org_id=org_id, user_id=user_id)

        assert event.event_type == "tag.deleted"


class TestDocumentTagged:
    """Tests for DocumentTagged event."""

    def test_event_creation(self, org_id, user_id):
        """Test creating a DocumentTagged event."""
        event = DocumentTagged(
            org_id=org_id,
            user_id=user_id,
            document_id="doc-123",
            tag_id="tag-123",
            tag_name="important",
        )

        assert event.document_id == "doc-123"
        assert event.tag_id == "tag-123"
        assert event.tag_name == "important"

    def test_event_type(self, org_id, user_id):
        """Test event type property."""
        event = DocumentTagged(org_id=org_id, user_id=user_id)

        assert event.event_type == "document.tagged"


class TestDocumentUntagged:
    """Tests for DocumentUntagged event."""

    def test_event_creation(self, org_id, user_id):
        """Test creating a DocumentUntagged event."""
        event = DocumentUntagged(
            org_id=org_id,
            user_id=user_id,
            document_id="doc-123",
            tag_id="tag-123",
            tag_name="important",
        )

        assert event.document_id == "doc-123"
        assert event.tag_id == "tag-123"
        assert event.tag_name == "important"

    def test_event_type(self, org_id, user_id):
        """Test event type property."""
        event = DocumentUntagged(org_id=org_id, user_id=user_id)

        assert event.event_type == "document.untagged"


class TestBulkDocumentsDeleted:
    """Tests for BulkDocumentsDeleted event."""

    def test_event_creation(self, org_id, user_id):
        """Test creating a BulkDocumentsDeleted event."""
        document_ids = ["doc-1", "doc-2", "doc-3"]
        event = BulkDocumentsDeleted(
            org_id=org_id,
            user_id=user_id,
            document_ids=document_ids,
            count=3,
        )

        assert event.document_ids == document_ids
        assert event.count == 3

    def test_event_type(self, org_id, user_id):
        """Test event type property."""
        event = BulkDocumentsDeleted(org_id=org_id, user_id=user_id)

        assert event.event_type == "documents.bulk_deleted"

    def test_default_empty_list(self, org_id, user_id):
        """Test default empty list for document_ids."""
        event = BulkDocumentsDeleted(org_id=org_id, user_id=user_id)

        assert event.document_ids == []
        assert event.count == 0
