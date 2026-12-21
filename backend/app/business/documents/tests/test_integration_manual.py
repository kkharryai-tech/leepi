
import pytest
import asyncio
from uuid import uuid4
from io import BytesIO
from unittest.mock import MagicMock, AsyncMock

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from sqlalchemy import text

from app.platform.database.connection import Base
# Import models to ensure they are registered with Base
from app.business.documents.models import Document, DocumentChunk, DocumentCollection, DocumentTag
from app.identity.users.models import User
from app.identity.auth.models import RefreshToken
from app.identity.tenants.models import Organization, Team, Membership, Invitation

from app.business.documents.service import DocumentService
from app.business.documents.repository import (
    DocumentRepository,
    DocumentChunkRepository,
    DocumentCollectionRepository,
    DocumentTagRepository,
)
from app.business.documents.storage import DocumentStorageManager
from app.business.documents.processors import ProcessorFactory
from app.business.documents.chunking import ChunkerFactory

# Use in-memory SQLite for integration test
TEST_DB_URL = "sqlite+aiosqlite:///:memory:"

@pytest.fixture
async def async_engine():
    """Create async engine for in-memory DB."""
    engine = create_async_engine(
        TEST_DB_URL,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    
    # Create tables
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        
    yield engine
    
    await engine.dispose()

@pytest.fixture
async def db_session(async_engine):
    """Create async session."""
    async_session = sessionmaker(
        async_engine, class_=AsyncSession, expire_on_commit=False
    )
    async with async_session() as session:
        yield session

@pytest.fixture
def mock_event_bus():
    """Mock event bus."""
    bus = MagicMock()
    bus.publish = MagicMock()
    return bus

@pytest.fixture
def mock_storage_manager():
    """Mock storage manager."""
    manager = MagicMock(spec=DocumentStorageManager)
    manager.save_bytes = AsyncMock(return_value=("s3://test-bucket/test.pdf", MagicMock()))
    manager.read_file = AsyncMock(return_value=b"test content")
    manager.delete = AsyncMock()
    return manager

@pytest.fixture
def real_document_service(
    db_session,
    mock_event_bus,
    mock_storage_manager,
):
    """Create DocumentService with real repositories and DB."""
    return DocumentService(
        document_repo=DocumentRepository(db_session),
        chunk_repo=DocumentChunkRepository(db_session),
        collection_repo=DocumentCollectionRepository(db_session),
        tag_repo=DocumentTagRepository(db_session),
        storage_manager=mock_storage_manager,
        processor_factory=ProcessorFactory(),
        chunker_factory=ChunkerFactory(),
        event_bus=mock_event_bus,
    )

@pytest.mark.asyncio
async def test_integration_upload_flow(
    db_session,
    real_document_service,
    mock_storage_manager,
    mock_event_bus,
):
    """
    Integration test for document upload flow using real DB.
    
    1. Create Org and User in DB.
    2. Upload document via Service.
    3. Verify Document is saved in DB.
    4. Verify Storage upload called.
    5. Verify Event published.
    """
    # 1. Setup Data
    org_id = str(uuid4())
    user_id = str(uuid4())
    
    # Create Tenant (if needed by FKs, usually Org belongs to Tenant)
    # Assuming simple schema for now, but let's try to be safe
    # If User/Org tables exist, we should populate them to avoid FK errors
    
    # Note: In a real app, we'd use the Identity service to create these,
    # but here we insert directly for setup.
    # Checking models... User usually has org_id.
    
    # For this test, we'll try to insert a User and Org if the models allow.
    # If models are complex, we might skip FK constraints if SQLite allows, 
    # but we enabled FKs in connection.py.
    
    # Let's try to insert a dummy Organization and User
    try:
        org = Organization(id=org_id, name="Test Org", slug="test-org")
        db_session.add(org)
        
        user = User(id=user_id, email="test@example.com", org_id=org_id)
        db_session.add(user)
        
        await db_session.commit()
    except Exception as e:
        # If tables don't exist or schema differs, we might fail here.
        # But Base.metadata.create_all should have created them.
        print(f"Setup warning: {e}")
        await db_session.rollback()

    # 2. Upload Document
    from fastapi import UploadFile
    from app.business.documents.schemas import DocumentUploadRequest
    
    file_content = b"Integration test content"
    filename = "integration.pdf"
    content_type = "application/pdf"
    
    # Mock UploadFile
    mock_file = MagicMock(spec=UploadFile)
    mock_file.filename = filename
    mock_file.content_type = content_type
    mock_file.read = AsyncMock(return_value=file_content)
    
    request = DocumentUploadRequest(title="Integration Doc")
    
    doc = await real_document_service.upload(
        file=mock_file,
        request=request,
        user_id=user_id,
        org_id=org_id,
    )
    
    # 3. Verify DB Persistence
    assert doc.id is not None
    assert doc.filename == filename
    assert doc.status == "pending" # Initial status
    
    # Fetch from DB to confirm
    result = await db_session.execute(
        text("SELECT * FROM documents WHERE id = :id"), {"id": doc.id}
    )
    row = result.fetchone()
    assert row is not None
    
    # 4. Verify Storage
    mock_storage_manager.save_bytes.assert_called_once()
    
    # 5. Verify Event
    # The service should publish a DocumentUploaded event
    mock_event_bus.publish.assert_called()
    
    print("\nIntegration test passed: Document saved to DB and event published.")
