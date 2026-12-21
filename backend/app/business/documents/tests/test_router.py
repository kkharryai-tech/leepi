"""
Tests for document API router.

Tests FastAPI endpoints with mocked service layer.
"""

import pytest
from unittest.mock import AsyncMock
from uuid import uuid4
from io import BytesIO

from fastapi.testclient import TestClient
from fastapi import FastAPI

from app.business.documents.router import router
from app.business.documents.models import (
    Document,
    DocumentChunk,
    DocumentCollection,
    DocumentTag,
    DocumentStatus,
)
from app.business.documents.schemas import (
    DocumentStatsResponse,
    ProcessingStatusResponse,
    DocumentStatusEnum,
)
from app.business.documents.dependencies import (
    CurrentUser,
    get_document_service,
    get_current_user,
)
from app.platform.exceptions import NotFoundError, ValidationError, ConflictError


# Mock user and service for all tests
_mock_user = CurrentUser(user_id=str(uuid4()), org_id=str(uuid4()))
_mock_service = AsyncMock()


def get_mock_service():
    """Return mock service."""
    return _mock_service


def get_mock_user():
    """Return mock user."""
    return _mock_user


# Create test app with dependency overrides
app = FastAPI()
app.include_router(router, prefix="/api/v1/documents")
app.dependency_overrides[get_document_service] = get_mock_service
app.dependency_overrides[get_current_user] = get_mock_user


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


@pytest.fixture(autouse=True)
def reset_mock():
    """Reset mock before each test."""
    _mock_service.reset_mock()


class TestUploadDocument:
    """Tests for document upload endpoint."""

    def test_upload_success(self, client, sample_document):
        """Test successful document upload."""
        _mock_service.upload = AsyncMock(return_value=sample_document)

        files = {"file": ("test.txt", BytesIO(b"test content"), "text/plain")}
        response = client.post("/api/v1/documents/", files=files)

        assert response.status_code == 201
        data = response.json()
        assert "id" in data
        assert data["filename"] == sample_document.filename

    def test_upload_with_title(self, client, sample_document):
        """Test upload with custom title."""
        _mock_service.upload = AsyncMock(return_value=sample_document)

        files = {"file": ("test.txt", BytesIO(b"test content"), "text/plain")}
        response = client.post(
            "/api/v1/documents/",
            files=files,
            params={"title": "Custom Title"},
        )

        assert response.status_code == 201

    def test_upload_validation_error(self, client):
        """Test upload with unsupported file type."""
        _mock_service.upload = AsyncMock(
            side_effect=ValidationError("Unsupported file type")
        )

        files = {"file": ("test.exe", BytesIO(b"test"), "application/octet-stream")}
        response = client.post("/api/v1/documents/", files=files)

        assert response.status_code == 422


class TestListDocuments:
    """Tests for document list endpoint."""

    def test_list_empty(self, client):
        """Test listing when no documents exist."""
        _mock_service.list = AsyncMock(return_value=([], 0))

        response = client.get("/api/v1/documents/")

        assert response.status_code == 200
        data = response.json()
        assert data["items"] == []
        assert data["total"] == 0

    def test_list_with_documents(self, client, sample_document):
        """Test listing documents."""
        sample_document.collections = []
        sample_document.tags = []
        _mock_service.list = AsyncMock(return_value=([sample_document], 1))

        response = client.get("/api/v1/documents/")

        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 1
        assert data["total"] == 1

    def test_list_with_pagination(self, client, sample_document):
        """Test listing with pagination parameters."""
        sample_document.collections = []
        sample_document.tags = []
        _mock_service.list = AsyncMock(return_value=([sample_document], 50))

        response = client.get("/api/v1/documents/?page=2&page_size=10")

        assert response.status_code == 200
        data = response.json()
        assert data["page"] == 2
        assert data["page_size"] == 10
        assert data["has_prev"] is True

    def test_list_with_status_filter(self, client, sample_document):
        """Test listing with status filter."""
        sample_document.collections = []
        sample_document.tags = []
        _mock_service.list = AsyncMock(return_value=([sample_document], 1))

        response = client.get("/api/v1/documents/?status=completed")

        assert response.status_code == 200


class TestGetDocument:
    """Tests for get document endpoint."""

    def test_get_existing_document(self, client, sample_document):
        """Test getting an existing document."""
        sample_document.collections = []
        sample_document.tags = []
        _mock_service.get = AsyncMock(return_value=sample_document)

        response = client.get(f"/api/v1/documents/{sample_document.id}")

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == sample_document.id

    def test_get_nonexistent_document(self, client):
        """Test getting a document that doesn't exist."""
        _mock_service.get = AsyncMock(
            side_effect=NotFoundError("Document", "nonexistent-id")
        )

        response = client.get("/api/v1/documents/nonexistent-id")

        assert response.status_code == 404


class TestUpdateDocument:
    """Tests for update document endpoint."""

    def test_update_title(self, client, sample_document):
        """Test updating document title."""
        updated_doc = sample_document
        updated_doc.title = "New Title"
        updated_doc.collections = []
        updated_doc.tags = []
        _mock_service.update = AsyncMock(return_value=updated_doc)
        _mock_service.get = AsyncMock(return_value=updated_doc)

        response = client.patch(
            f"/api/v1/documents/{sample_document.id}",
            json={"title": "New Title"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["title"] == "New Title"

    def test_update_nonexistent_document(self, client):
        """Test updating a document that doesn't exist."""
        _mock_service.update = AsyncMock(
            side_effect=NotFoundError("Document", "nonexistent-id")
        )

        response = client.patch(
            "/api/v1/documents/nonexistent-id",
            json={"title": "New Title"},
        )

        assert response.status_code == 404


class TestDeleteDocument:
    """Tests for delete document endpoint."""

    def test_delete_document(self, client, sample_document):
        """Test deleting a document."""
        _mock_service.delete = AsyncMock(return_value=None)

        response = client.delete(f"/api/v1/documents/{sample_document.id}")

        assert response.status_code == 204

    def test_delete_nonexistent_document(self, client):
        """Test deleting a document that doesn't exist."""
        _mock_service.delete = AsyncMock(
            side_effect=NotFoundError("Document", "nonexistent-id")
        )

        response = client.delete("/api/v1/documents/nonexistent-id")

        assert response.status_code == 404


class TestBulkDeleteDocuments:
    """Tests for bulk delete endpoint."""

    def test_bulk_delete(self, client):
        """Test bulk deleting documents."""
        _mock_service.bulk_delete = AsyncMock(return_value=3)

        response = client.post(
            "/api/v1/documents/bulk/delete",
            json={"document_ids": ["doc-1", "doc-2", "doc-3"]},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["deleted_count"] == 3


class TestProcessDocument:
    """Tests for document processing endpoint."""

    def test_process_document(self, client, sample_document):
        """Test triggering document processing."""
        _mock_service.process = AsyncMock(return_value=None)

        response = client.post(f"/api/v1/documents/{sample_document.id}/process")

        assert response.status_code == 200
        data = response.json()
        assert "processing" in data["message"].lower()

    def test_process_nonexistent_document(self, client):
        """Test processing a document that doesn't exist."""
        _mock_service.process = AsyncMock(
            side_effect=NotFoundError("Document", "nonexistent-id")
        )

        response = client.post("/api/v1/documents/nonexistent-id/process")

        assert response.status_code == 404


class TestReprocessDocument:
    """Tests for document reprocessing endpoint."""

    def test_reprocess_document(self, client, sample_document):
        """Test reprocessing a document."""
        _mock_service.reprocess = AsyncMock(return_value=None)

        response = client.post(
            f"/api/v1/documents/{sample_document.id}/reprocess",
            json={"reason": "config_change"},
        )

        assert response.status_code == 200


class TestGetProcessingStatus:
    """Tests for processing status endpoint."""

    def test_get_status(self, client, sample_document):
        """Test getting processing status."""
        status_response = ProcessingStatusResponse(
            document_id=sample_document.id,
            status=DocumentStatusEnum.PROCESSING,
            progress=50,
            current_step="extracting",
        )
        _mock_service.get_processing_status = AsyncMock(return_value=status_response)

        response = client.get(f"/api/v1/documents/{sample_document.id}/status")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "processing"


class TestGetDocumentChunks:
    """Tests for document chunks endpoint."""

    def test_get_chunks(self, client, sample_document, sample_chunk):
        """Test getting document chunks."""
        _mock_service.get_chunks = AsyncMock(return_value=([sample_chunk], 1))

        response = client.get(f"/api/v1/documents/{sample_document.id}/chunks")

        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 1

    def test_get_chunks_nonexistent_document(self, client):
        """Test getting chunks for nonexistent document."""
        _mock_service.get_chunks = AsyncMock(
            side_effect=NotFoundError("Document", "nonexistent-id")
        )

        response = client.get("/api/v1/documents/nonexistent-id/chunks")

        assert response.status_code == 404


class TestDownloadDocument:
    """Tests for document download endpoint."""

    def test_download_document(self, client, sample_document):
        """Test downloading a document."""
        _mock_service.read_file = AsyncMock(
            return_value=(b"file content", "test.pdf", "application/pdf")
        )

        response = client.get(f"/api/v1/documents/{sample_document.id}/download")

        assert response.status_code == 200
        assert response.headers["content-type"] == "application/pdf"


class TestGetStats:
    """Tests for statistics endpoint."""

    def test_get_stats(self, client):
        """Test getting document statistics."""
        stats = DocumentStatsResponse(
            total_documents=100,
            total_chunks=1000,
            total_size_bytes=1024 * 1024,
            by_status={"completed": 80, "pending": 20},
            by_file_type={"pdf": 50, "txt": 50},
            processing_queue_size=5,
            avg_chunks_per_document=10.0,
        )
        _mock_service.get_stats = AsyncMock(return_value=stats)

        response = client.get("/api/v1/documents/stats")

        assert response.status_code == 200
        data = response.json()
        assert data["total_documents"] == 100


class TestCollectionEndpoints:
    """Tests for collection endpoints."""

    def test_create_collection(self, client, sample_collection):
        """Test creating a collection returns hierarchy fields."""
        sample_collection.documents = []
        _mock_service.create_collection = AsyncMock(return_value=sample_collection)

        response = client.post(
            "/api/v1/documents/collections",
            json={"name": "Test Collection"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["name"] == sample_collection.name
        assert data["parent_id"] is None
        assert data["path"] == ""
        assert data["depth"] == 0

    def test_create_collection_with_parent_id(self, client, sample_collection):
        """Test creating a collection with parent_id."""
        sample_collection.parent_id = "parent-123"
        sample_collection.path = "parent-123"
        sample_collection.depth = 1
        sample_collection.documents = []
        _mock_service.create_collection = AsyncMock(return_value=sample_collection)

        response = client.post(
            "/api/v1/documents/collections",
            json={"name": "Child Folder", "parent_id": "parent-123"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["parent_id"] == "parent-123"
        assert data["path"] == "parent-123"
        assert data["depth"] == 1

    def test_create_collection_with_invalid_parent(self, client):
        """Test creating a collection with non-existent parent returns 404."""
        _mock_service.create_collection = AsyncMock(
            side_effect=NotFoundError(resource="Folder", id="bad-id")
        )

        response = client.post(
            "/api/v1/documents/collections",
            json={"name": "Orphan", "parent_id": "bad-id"},
        )

        assert response.status_code == 404

    def test_create_collection_duplicate(self, client):
        """Test creating a duplicate collection."""
        _mock_service.create_collection = AsyncMock(
            side_effect=ConflictError("Collection already exists")
        )

        response = client.post(
            "/api/v1/documents/collections",
            json={"name": "Existing Collection"},
        )

        assert response.status_code == 409

    def test_list_collections(self, client, sample_collection):
        """Test listing collections."""
        # Mock the document_count property to avoid DB access
        sample_collection.documents = []  # Set empty list so property returns 0
        _mock_service.list_collections = AsyncMock(
            return_value=([sample_collection], 1)
        )

        response = client.get("/api/v1/documents/collections")

        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 1

    def test_update_collection(self, client, sample_collection):
        """Test updating a collection."""
        updated = sample_collection
        updated.name = "Updated Name"
        _mock_service.update_collection = AsyncMock(return_value=updated)

        response = client.patch(
            f"/api/v1/documents/collections/{sample_collection.id}",
            json={"name": "Updated Name"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Updated Name"

    def test_delete_collection(self, client, sample_collection):
        """Test deleting a collection."""
        _mock_service.delete_collection = AsyncMock(return_value=None)

        response = client.delete(
            f"/api/v1/documents/collections/{sample_collection.id}"
        )

        assert response.status_code == 204

    def test_add_documents_to_collection(self, client, sample_collection):
        """Test adding documents to a collection."""
        _mock_service.add_documents_to_collection = AsyncMock(return_value=2)

        response = client.post(
            f"/api/v1/documents/collections/{sample_collection.id}/documents",
            json={"document_ids": ["doc-1", "doc-2"]},
        )

        assert response.status_code == 200
        data = response.json()
        assert "2" in data["message"]

    def test_remove_documents_from_collection(self, client, sample_collection):
        """Test removing documents from a collection."""
        _mock_service.remove_documents_from_collection = AsyncMock(return_value=2)

        response = client.request(
            "DELETE",
            f"/api/v1/documents/collections/{sample_collection.id}/documents",
            json={"document_ids": ["doc-1", "doc-2"]},
        )

        assert response.status_code == 200


class TestTagEndpoints:
    """Tests for tag endpoints."""

    def test_list_tags(self, client, sample_tag):
        """Test listing tags."""
        # Mock the document_count property to avoid DB access
        sample_tag.documents = []  # Set empty list so property returns 0
        _mock_service.list_tags = AsyncMock(return_value=[sample_tag])

        response = client.get("/api/v1/documents/tags")

        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 1

    def test_create_tag(self, client, sample_tag):
        """Test creating a tag."""
        _mock_service.create_tag = AsyncMock(return_value=sample_tag)

        response = client.post(
            "/api/v1/documents/tags",
            json={"name": "test-tag"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["name"] == sample_tag.name

    def test_create_tag_duplicate(self, client):
        """Test creating a duplicate tag."""
        _mock_service.create_tag = AsyncMock(
            side_effect=ConflictError("Tag already exists")
        )

        response = client.post(
            "/api/v1/documents/tags",
            json={"name": "existing-tag"},
        )

        assert response.status_code == 409

    def test_delete_tag(self, client, sample_tag):
        """Test deleting a tag."""
        _mock_service.delete_tag = AsyncMock(return_value=None)

        response = client.delete(f"/api/v1/documents/tags/{sample_tag.id}")

        assert response.status_code == 204

    def test_delete_nonexistent_tag(self, client):
        """Test deleting a tag that doesn't exist."""
        _mock_service.delete_tag = AsyncMock(
            side_effect=NotFoundError("Tag", "nonexistent-id")
        )

        response = client.delete("/api/v1/documents/tags/nonexistent-id")

        assert response.status_code == 404
