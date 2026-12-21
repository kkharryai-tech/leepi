"""
Tests for Entity Extraction Endpoints.
"""

import pytest
from uuid import uuid4
from httpx import AsyncClient

from app.features.intelligence.models import EntityType
from app.features.intelligence.schemas import (
    EntityExtractionResponse,
    EntityResponse,
    PaginatedEntityResponse,
    EntityStatistics,
)

class TestExtractEntitiesEndpoint:
    """Tests for POST /intelligence/entities/extract endpoint."""

    @pytest.mark.asyncio
    async def test_extract_entities_success(
        self,
        test_client: AsyncClient,
        mock_intelligence_service,
        auth_headers: dict,
    ):
        """Test successful entity extraction."""
        document_id = str(uuid4())

        mock_intelligence_service.extract_entities.return_value = EntityExtractionResponse(
            document_id=document_id,
            entities=[
                EntityResponse(
                    id=str(uuid4()),
                    entity_type=EntityType.EMAIL,
                    value="test@example.com",
                    confidence=0.99,
                ),
            ],
            total_count=1,
            extraction_time_ms=150,
            extractor_used="regex",
        )

        response = await test_client.post(
            "/api/v1/intelligence/entities/extract",
            json={
                "document_id": document_id,
                "entity_types": ["email", "phone"],
                "confidence_threshold": 0.5,
            },
            headers=auth_headers,
        )

        assert response.status_code == 200
        data = response.json()
        assert data["document_id"] == document_id
        assert data["total_count"] == 1
        assert len(data["entities"]) == 1
        assert data["entities"][0]["entity_type"] == "email"

    @pytest.mark.asyncio
    async def test_extract_entities_validation_error(
        self,
        test_client: AsyncClient,
        auth_headers: dict,
    ):
        """Test entity extraction with invalid request."""
        response = await test_client.post(
            "/api/v1/intelligence/entities/extract",
            json={
                "document_id": str(uuid4()),
                "confidence_threshold": 2.0,  # Invalid: must be <= 1.0
            },
            headers=auth_headers,
        )

        assert response.status_code == 422


class TestGetEntitiesEndpoint:
    """Tests for GET /intelligence/documents/{id}/entities endpoint."""

    @pytest.mark.asyncio
    async def test_get_entities_success(
        self,
        test_client: AsyncClient,
        mock_intelligence_service,
        auth_headers: dict,
    ):
        """Test getting entities for a document."""
        document_id = str(uuid4())

        mock_intelligence_service.get_entities.return_value = PaginatedEntityResponse(
            items=[
                EntityResponse(
                    id=str(uuid4()),
                    entity_type=EntityType.PERSON,
                    value="John Smith",
                    confidence=0.95,
                ),
            ],
            total=1,
            page=1,
            page_size=20,
        )

        response = await test_client.get(
            f"/api/v1/intelligence/documents/{document_id}/entities",
            headers=auth_headers,
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 1
        assert data["total"] == 1

    @pytest.mark.asyncio
    async def test_get_entities_with_filters(
        self,
        test_client: AsyncClient,
        mock_intelligence_service,
        auth_headers: dict,
    ):
        """Test getting entities with filters."""
        document_id = str(uuid4())

        mock_intelligence_service.get_entities.return_value = PaginatedEntityResponse(
            items=[],
            total=0,
            page=1,
            page_size=10,
        )

        response = await test_client.get(
            f"/api/v1/intelligence/documents/{document_id}/entities",
            params={
                "entity_types": ["email"],
                "min_confidence": 0.8,
                "page": 1,
                "page_size": 10,
            },
            headers=auth_headers,
        )

        assert response.status_code == 200


class TestGetEntityEndpoint:
    """Tests for GET /intelligence/entities/{id} endpoint."""

    @pytest.mark.asyncio
    async def test_get_entity_success(
        self,
        test_client: AsyncClient,
        mock_intelligence_service,
        auth_headers: dict,
    ):
        """Test getting a single entity."""
        entity_id = str(uuid4())

        mock_intelligence_service.get_entity.return_value = EntityResponse(
            id=entity_id,
            entity_type=EntityType.EMAIL,
            value="test@example.com",
            confidence=0.99,
        )

        response = await test_client.get(
            f"/api/v1/intelligence/entities/{entity_id}",
            headers=auth_headers,
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == entity_id
        assert data["value"] == "test@example.com"

    @pytest.mark.asyncio
    async def test_get_entity_not_found(
        self,
        test_client: AsyncClient,
        mock_intelligence_service,
        auth_headers: dict,
    ):
        """Test getting a non-existent entity."""
        from app.features.intelligence.exceptions import EntityNotFoundError

        entity_id = str(uuid4())
        mock_intelligence_service.get_entity.side_effect = EntityNotFoundError(entity_id)

        response = await test_client.get(
            f"/api/v1/intelligence/entities/{entity_id}",
            headers=auth_headers,
        )

        assert response.status_code == 404


class TestUpdateEntityEndpoint:
    """Tests for PATCH /intelligence/entities/{id} endpoint."""

    @pytest.mark.asyncio
    async def test_update_entity_success(
        self,
        test_client: AsyncClient,
        mock_intelligence_service,
        auth_headers: dict,
    ):
        """Test updating an entity."""
        entity_id = str(uuid4())

        mock_intelligence_service.update_entity.return_value = EntityResponse(
            id=entity_id,
            entity_type=EntityType.PERSON,
            value="John A. Smith",
            confidence=0.95,
        )

        response = await test_client.patch(
            f"/api/v1/intelligence/entities/{entity_id}",
            json={"value": "John A. Smith"},
            headers=auth_headers,
        )

        assert response.status_code == 200
        data = response.json()
        assert data["value"] == "John A. Smith"

    @pytest.mark.asyncio
    async def test_update_entity_not_found(
        self,
        test_client: AsyncClient,
        mock_intelligence_service,
        auth_headers: dict,
    ):
        """Test updating a non-existent entity."""
        from app.features.intelligence.exceptions import EntityNotFoundError

        entity_id = str(uuid4())
        mock_intelligence_service.update_entity.side_effect = EntityNotFoundError(entity_id)

        response = await test_client.patch(
            f"/api/v1/intelligence/entities/{entity_id}",
            json={"value": "New Value"},
            headers=auth_headers,
        )

        assert response.status_code == 404


class TestDeleteEntityEndpoint:
    """Tests for DELETE /intelligence/entities/{id} endpoint."""

    @pytest.mark.asyncio
    async def test_delete_entity_success(
        self,
        test_client: AsyncClient,
        mock_intelligence_service,
        auth_headers: dict,
    ):
        """Test deleting an entity."""
        entity_id = str(uuid4())

        mock_intelligence_service.delete_entity.return_value = True

        response = await test_client.delete(
            f"/api/v1/intelligence/entities/{entity_id}",
            headers=auth_headers,
        )

        assert response.status_code == 204

    @pytest.mark.asyncio
    async def test_delete_entity_not_found(
        self,
        test_client: AsyncClient,
        mock_intelligence_service,
        auth_headers: dict,
    ):
        """Test deleting a non-existent entity."""
        from app.features.intelligence.exceptions import EntityNotFoundError

        entity_id = str(uuid4())
        mock_intelligence_service.delete_entity.side_effect = EntityNotFoundError(entity_id)

        response = await test_client.delete(
            f"/api/v1/intelligence/entities/{entity_id}",
            headers=auth_headers,
        )

        assert response.status_code == 404


class TestEntityStatisticsEndpoint:
    """Tests for GET /intelligence/entities/statistics endpoint."""

    @pytest.mark.asyncio
    async def test_get_statistics_success(
        self,
        test_client: AsyncClient,
        mock_intelligence_service,
        auth_headers: dict,
    ):
        """Test getting entity statistics."""
        mock_intelligence_service.get_entity_statistics.return_value = EntityStatistics(
            total_entities=100,
            by_type={"email": 30, "phone": 20, "person": 25},
            documents_with_entities=15,
        )

        response = await test_client.get(
            "/api/v1/intelligence/entities/statistics",
            headers=auth_headers,
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total_entities"] == 100
        assert data["by_type"]["email"] == 30


class TestSearchEntitiesEndpoint:
    """Tests for GET /intelligence/entities/search endpoint."""

    @pytest.mark.asyncio
    async def test_search_entities_success(
        self,
        test_client: AsyncClient,
        mock_intelligence_service,
        auth_headers: dict,
    ):
        """Test searching entities."""
        mock_intelligence_service.search_entities.return_value = [
            EntityResponse(
                id=str(uuid4()),
                entity_type=EntityType.EMAIL,
                value="john@example.com",
                confidence=0.99,
            ),
        ]

        response = await test_client.get(
            "/api/v1/intelligence/entities/search",
            params={"query": "john"},
            headers=auth_headers,
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1


class TestExportEntitiesEndpoint:
    """Tests for POST /intelligence/documents/{id}/entities/export endpoint."""

    @pytest.mark.asyncio
    async def test_export_entities_json(
        self,
        test_client: AsyncClient,
        mock_intelligence_service,
        auth_headers: dict,
    ):
        """Test exporting entities as JSON."""
        document_id = str(uuid4())

        mock_intelligence_service.export_entities.return_value = b'[{"id": "123"}]'

        response = await test_client.post(
            f"/api/v1/intelligence/documents/{document_id}/entities/export",
            json={"format": "json"},
            headers=auth_headers,
        )

        assert response.status_code == 200
        assert response.headers["content-type"] == "application/json"
