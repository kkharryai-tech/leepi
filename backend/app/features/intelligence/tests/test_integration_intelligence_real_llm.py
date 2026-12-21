
import pytest
import asyncio
from uuid import uuid4
from unittest.mock import MagicMock, AsyncMock, patch

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.platform.database.connection import Base
from app.identity.users.models import User
from app.identity.tenants.models import Organization, Membership
from app.identity.auth.models import RefreshToken
from app.business.documents.models import Document
from app.features.intelligence.models import EntityType, DocumentCategory

from app.features.intelligence.service import IntelligenceService
from app.features.intelligence.repository import (
    EntityRepository,
    ClassificationRepository,
    FormFieldRepository,
    FormTemplateRepository,
)
from app.features.intelligence.extractors.factory import ExtractorFactory
from app.features.intelligence.schemas import (
    EntityExtractionRequest,
    ClassificationRequest,
)
from app.platform.llm.factory import get_llm_provider

# Use in-memory SQLite
TEST_DB_URL = "sqlite+aiosqlite:///:memory:"

@pytest.fixture
async def async_engine():
    """Create async engine for in-memory DB."""
    engine = create_async_engine(
        TEST_DB_URL,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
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
    bus = MagicMock()
    bus.publish = MagicMock()
    bus.publish_async = AsyncMock()
    return bus

@pytest.fixture
def real_llm_provider():
    # Use the configured LLM provider (Groq by default)
    try:
        provider = get_llm_provider(provider="groq")
        if provider is None:
            pytest.skip("LLM provider not available (returned None)")
        return provider
    except Exception as e:
        pytest.skip(f"LLM provider not available: {e}")

@pytest.fixture
def mock_document_service():
    service = MagicMock()
    return service

@pytest.fixture
def intelligence_service(
    db_session,
    mock_event_bus,
    real_llm_provider,
    mock_document_service,
):
    # Create factory with real LLM — enable_llm=True to register LLM extractor
    extractor_factory = ExtractorFactory(real_llm_provider, enable_llm=True)
    
    # Mock _get_document_content to return text directly
    service = IntelligenceService(
        entity_repo=EntityRepository(db_session),
        classification_repo=ClassificationRepository(db_session),
        form_field_repo=FormFieldRepository(db_session),
        form_template_repo=FormTemplateRepository(db_session),
        document_service=mock_document_service,
        event_bus=mock_event_bus,
        extractor_factory=extractor_factory,
        llm_provider=real_llm_provider,
    )
    
    # Patch _get_document_content
    async def mock_get_content(*args, **kwargs):
        return (
            "The Project Apollo was a series of human spaceflight missions undertaken by NASA. "
            "The goal was to land the first humans on the Moon. "
            "Neil Armstrong and Buzz Aldrin walked on the lunar surface in July 1969. "
            "The total cost was approximately $25 billion."
        )
    service._get_document_content = AsyncMock(side_effect=mock_get_content)
    
    # Patch get_db_context to avoid session issues, and mock EntityRepository inside it
    from unittest.mock import patch
    
    # We need to patch where it's imported in the service module
    # But extract_entities does a local import: from app.features.intelligence.repository import EntityRepository
    # So we patch 'app.features.intelligence.service.EntityRepository' if it was global, but it's local.
    # Actually, we can patch get_db_context to return a mock, and then mock the repo creation.
    
    return service

@pytest.mark.asyncio
async def test_intelligence_with_real_llm(
    db_session,
    intelligence_service,
    real_llm_provider,
):
    """
    Integration test using Real LLM (Groq) for Intelligence.
    """
    # Check if LLM provider is available
    if not await real_llm_provider.health_check():
        pytest.skip("LLM provider is not available")

    # Patch EntityRepository inside the service method context
    with patch("app.features.intelligence.service.get_async_db_context") as mock_db_ctx:
        # Setup mock async db context
        mock_db = AsyncMock()
        mock_db_ctx.return_value.__aenter__.return_value = mock_db
        
        # Mock EntityRepository class that is imported inside the method
        with patch("app.features.intelligence.repository.EntityRepository") as MockRepoClass:
            mock_repo = MockRepoClass.return_value
            # Ensure no cached entities are found (async method)
            mock_repo.get_by_document = AsyncMock(return_value=[])
            mock_repo.delete_by_document = AsyncMock(return_value=None)

            # Mock create_batch to return the entities passed to it (as objects)
            async def side_effect_create_batch(entities_data, **kwargs):
                # Convert dicts back to objects for response
                from app.features.intelligence.models import ExtractedEntity
                saved = []
                for e in entities_data:
                    entity_id = str(uuid4())
                    print(f"[DEBUG] Creating entity with ID: {entity_id}")
                    obj = ExtractedEntity(
                        id=entity_id,
                        entity_type=e["entity_type"],
                        value=e["value"],
                        normalized_value=e.get("normalized_value"),
                        confidence=e["confidence"],
                        start_position=e.get("start_position"),
                        end_position=e.get("end_position"),
                        context=e.get("context"),
                        extra_data=e.get("extra_data") # Note: model field is extra_data, not metadata
                    )
                    # Manually set id if __init__ doesn't (though it should)
                    obj.id = entity_id
                    print(f"[DEBUG] Entity object ID: {obj.id}")
                    saved.append(obj)
                return saved
            mock_repo.create_batch = AsyncMock(side_effect=side_effect_create_batch)
            
            # Mock get_by_document for classification check if needed
            # But classification uses self._classification_repo which is passed in init.
            # Wait, classify_document ALSO uses local import and get_db_context.
            # So we need to patch ClassificationRepository too if we test classification.
            
            with patch("app.features.intelligence.repository.ClassificationRepository") as MockClassRepo:
                 # Setup Classification Repo Mock
                 mock_class_repo = MockClassRepo.return_value
                 # Ensure no cached classification is found (async method)
                 mock_class_repo.get_by_document = AsyncMock(return_value=None)

                 # Mock create as async (repo.create is now async def)
                 mock_class_repo.create = AsyncMock(return_value=MagicMock(
                     id=str(uuid4()),
                     category=DocumentCategory.REPORT,
                     primary_category=DocumentCategory.REPORT,
                     confidence=0.9,
                     classifier_type="llm",
                     reasoning="It describes a project."
                 ))

                 # 1. Setup Data
                 org_id = str(uuid4())
                 user_id = str(uuid4())
                 doc_id = "doc-123"
                 
                 # We don't strictly need DB records if we mock the repos, 
                 # but keeping them doesn't hurt (except for the Document which caused the error).
                 # Since we are mocking the repo that checks/saves, we can skip the Document DB creation
                 # or keep it if other parts need it.
                 # But the error was in the REAL repo. Now we use MOCK repo.
                 
                 # 2. Test Entity Extraction
                 print(f"[Step 1] Extracting Entities (using {real_llm_provider.model_name})...")
                 extract_req = EntityExtractionRequest(
                     document_id=doc_id,
                     extractor="llm",
                     entity_types=[EntityType.PERSON, EntityType.ORGANIZATION, EntityType.LOCATION, EntityType.DATE],
                     confidence_threshold=0.5
                 )
                 
                 extract_res = await intelligence_service.extract_entities(extract_req, org_id, user_id)
                 
                 print(f"[Step 1 Result] Found {extract_res.total_count} entities:")
                 for entity in extract_res.entities:
                     print(f"  - {entity.entity_type}: {entity.value} ({entity.confidence:.2f})")
                 
                 # Verify expected entities
                 values = [e.value.lower() for e in extract_res.entities]
                 assert any("nasa" in v for v in values), "Should extract NASA"
                 assert any("armstrong" in v for v in values), "Should extract Armstrong"
                 assert any("moon" in v for v in values), "Should extract Moon"
                 
                 # 3. Test Classification
                 print(f"\n[Step 2] Classifying Document...")
                 classify_req = ClassificationRequest(
                     document_id=doc_id,
                     classifier="llm"
                 )
                 
                 classify_res = await intelligence_service.classify_document(classify_req, org_id, user_id)
                 
                 print(f"[Step 2 Result] Classification: {classify_res.primary_category} ({classify_res.confidence:.2f})")
                 print(f"  Reasoning: {classify_res.reasoning}")
                 
                 assert classify_res.primary_category is not None
                 assert classify_res.confidence > 0.0
                 
                 print("\nIntegration test passed: Real LLM successfully extracted entities and classified document.")
