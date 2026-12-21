"""
Test fixtures for the documents module.

Provides common fixtures for testing document functionality.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from datetime import datetime
from uuid import uuid4

from app.business.documents.models import (
    Document,
    DocumentChunk,
    DocumentCollection,
    DocumentTag,
    DocumentStatus,
)
from app.business.documents.schemas import (
    DocumentUploadRequest,
    DocumentListRequest,
    ChunkingConfigRequest,
)
from app.business.documents.repository import (
    DocumentRepository,
    DocumentChunkRepository,
    DocumentCollectionRepository,
    DocumentTagRepository,
)
from app.business.documents.service import DocumentService
from app.business.documents.storage import DocumentStorageManager
from app.business.documents.processors import ProcessorFactory, ExtractedContent
from app.business.documents.chunking import ChunkerFactory
from app.platform.events import EventBus


@pytest.fixture
def org_id():
    """Test organization ID."""
    return str(uuid4())


@pytest.fixture
def user_id():
    """Test user ID."""
    return str(uuid4())


@pytest.fixture
def document_id():
    """Test document ID."""
    return str(uuid4())


@pytest.fixture
def sample_document(org_id, user_id):
    """Create a sample document for testing."""
    return Document(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        title="Test Document",
        filename="test.pdf",
        file_type="pdf",
        file_size=1024,
        mime_type="application/pdf",
        storage_path=f"documents/{org_id}/2024/01/test.pdf",
        storage_provider="local",
        status=DocumentStatus.PENDING,
        metadata_json={},  # Explicitly set since SQLAlchemy defaults apply at flush
        version=1,  # Explicitly set since SQLAlchemy defaults apply at flush
        created_at=datetime.utcnow(),  # Explicitly set for tests
        updated_at=datetime.utcnow(),  # Explicitly set for tests
    )


@pytest.fixture
def processed_document(org_id, user_id):
    """Create a processed document for testing."""
    doc = Document(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        title="Processed Document",
        filename="processed.pdf",
        file_type="pdf",
        file_size=2048,
        mime_type="application/pdf",
        storage_path=f"documents/{org_id}/2024/01/processed.pdf",
        storage_provider="local",
        status=DocumentStatus.COMPLETED,
        page_count=5,
        word_count=500,
        processing_started_at=datetime.utcnow(),
        processing_completed_at=datetime.utcnow(),
        metadata_json={},  # Explicitly set since SQLAlchemy defaults apply at flush
        version=1,  # Explicitly set since SQLAlchemy defaults apply at flush
        created_at=datetime.utcnow(),  # Explicitly set for tests
        updated_at=datetime.utcnow(),  # Explicitly set for tests
    )
    return doc


@pytest.fixture
def sample_chunk(org_id, sample_document):
    """Create a sample chunk for testing."""
    return DocumentChunk(
        id=str(uuid4()),
        org_id=org_id,
        document_id=sample_document.id,
        content="This is test chunk content.",
        content_hash="abc123",
        chunk_index=0,
        chunk_type="text",
        chunking_strategy="recursive",
        token_count=10,
        metadata_json={},  # Explicitly set since SQLAlchemy defaults apply at flush
    )


@pytest.fixture
def sample_collection(org_id, user_id):
    """Create a sample collection for testing."""
    return DocumentCollection(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        owner_id=user_id,
        name="Test Collection",
        description="A test collection",
        color="#FF5733",
        is_default=False,  # Explicitly set for tests
        parent_id=None,
        path="",
        depth=0,
        folder_type="custom",
        created_at=datetime.utcnow(),  # Explicitly set for tests
        updated_at=datetime.utcnow(),  # Explicitly set for tests
    )


@pytest.fixture
def sample_tag(org_id, user_id):
    """Create a sample tag for testing."""
    return DocumentTag(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        name="test-tag",
        color="#00FF00",
        created_at=datetime.utcnow(),  # Explicitly set for tests
        updated_at=datetime.utcnow(),  # Explicitly set for tests
    )


@pytest.fixture
def mock_document_repo():
    """Create a mock document repository."""
    repo = AsyncMock(spec=DocumentRepository)
    # Service accesses repo.session for tier context lookups
    repo.session = AsyncMock()
    return repo


@pytest.fixture
def mock_chunk_repo():
    """Create a mock chunk repository."""
    repo = AsyncMock(spec=DocumentChunkRepository)
    return repo


@pytest.fixture
def mock_collection_repo():
    """Create a mock collection repository."""
    repo = AsyncMock(spec=DocumentCollectionRepository)
    return repo


@pytest.fixture
def mock_tag_repo():
    """Create a mock tag repository."""
    repo = AsyncMock(spec=DocumentTagRepository)
    return repo


@pytest.fixture
def mock_storage_manager():
    """Create a mock storage manager."""
    manager = AsyncMock(spec=DocumentStorageManager)
    return manager


@pytest.fixture
def mock_processor_factory():
    """Create a mock processor factory."""
    factory = MagicMock(spec=ProcessorFactory)
    return factory


@pytest.fixture
def mock_chunker_factory():
    """Create a mock chunker factory."""
    factory = MagicMock(spec=ChunkerFactory)
    return factory


@pytest.fixture
def mock_event_bus():
    """Create a mock event bus."""
    bus = MagicMock(spec=EventBus)
    return bus


@pytest.fixture
def document_service(
    mock_document_repo,
    mock_chunk_repo,
    mock_collection_repo,
    mock_tag_repo,
    mock_storage_manager,
    mock_processor_factory,
    mock_chunker_factory,
    mock_event_bus,
):
    """Create a document service with mocked dependencies."""
    return DocumentService(
        document_repo=mock_document_repo,
        chunk_repo=mock_chunk_repo,
        collection_repo=mock_collection_repo,
        tag_repo=mock_tag_repo,
        storage_manager=mock_storage_manager,
        processor_factory=mock_processor_factory,
        chunker_factory=mock_chunker_factory,
        event_bus=mock_event_bus,
    )


@pytest.fixture
def sample_extracted_content():
    """Create sample extracted content."""
    return ExtractedContent(
        text="This is the extracted text content from the document. It has multiple sentences and paragraphs.",
        pages=[],
        tables=[],
        images=[],
        metadata={"page_count": 1, "word_count": 15},
    )


@pytest.fixture
def upload_request():
    """Create a sample upload request."""
    return DocumentUploadRequest(
        title="Test Upload",
        tags=["tag1", "tag2"],
    )


@pytest.fixture
def list_request():
    """Create a sample list request."""
    return DocumentListRequest(
        page=1,
        page_size=20,
    )


@pytest.fixture
def chunking_config():
    """Create a sample chunking config."""
    return ChunkingConfigRequest(
        strategy="recursive",
        chunk_size=1000,
        chunk_overlap=200,
    )


@pytest.fixture
def temp_text_file(tmp_path):
    """Create a temporary text file for testing."""
    file_path = tmp_path / "test.txt"
    file_path.write_text("This is test content for the text processor.")
    return file_path


@pytest.fixture
def temp_pdf_file(tmp_path):
    """Create a temporary PDF file path (placeholder)."""
    file_path = tmp_path / "test.pdf"
    # Would need actual PDF content for real tests
    return file_path
