
import pytest
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4
from httpx import AsyncClient, ASGITransport
from fastapi import FastAPI

from app.features.intelligence.dependencies import (
    get_intelligence_service,
)
from app.identity.auth.dependencies import get_current_user

@pytest.fixture
def mock_intelligence_service():
    """Mock intelligence service."""
    service = MagicMock()
    service.extract_entities = AsyncMock()
    service.get_entities = AsyncMock()
    service.get_entity = AsyncMock()
    service.update_entity = AsyncMock()
    service.delete_entity = AsyncMock()
    service.get_entity_statistics = AsyncMock()
    service.search_entities = AsyncMock()
    service.export_entities = AsyncMock()
    service.classify_document = AsyncMock()
    service.get_classification = AsyncMock()
    service.extract_form_fields = AsyncMock()
    service.get_form_fields = AsyncMock()
    return service

@pytest.fixture
def mock_current_user():
    """Mock current user."""
    user = MagicMock()
    user.id = str(uuid4())
    user.org_id = str(uuid4())
    user.email = "test@example.com"
    return user

@pytest.fixture
def auth_headers():
    """Auth headers for requests."""
    return {"Authorization": "Bearer test-token"}

@pytest.fixture
def app(mock_intelligence_service, mock_current_user):
    """Create test FastAPI app with mocked dependencies."""
    from app.features.intelligence.router import router
    
    app = FastAPI()
    
    # Override dependencies
    app.dependency_overrides[get_intelligence_service] = lambda: mock_intelligence_service
    app.dependency_overrides[get_current_user] = lambda: mock_current_user
    
    app.include_router(router, prefix="/api/v1/intelligence")
    
    return app

@pytest.fixture
async def test_client(app):
    """Create async test client."""
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        yield client
