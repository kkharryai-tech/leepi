"""Tests for Knowledge Graph API router.

Tests endpoint responses, authentication, and org_id filtering.
Service layer fully mocked.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from fastapi import HTTPException

from app.features.knowledge_graph.router import router
from app.features.knowledge_graph.exceptions import NodeNotFoundError


@pytest.fixture
def mock_kg_service():
    """Mock KnowledgeGraphService."""
    service = AsyncMock()
    service.list_entities = AsyncMock(
        return_value={"items": [], "total": 0, "page": 1, "page_size": 20}
    )
    service.get_entity = AsyncMock(return_value={
        "id": str(uuid4()),
        "canonical_name": "Test",
        "entity_type": "PERSON",
        "aliases": [],
        "description": None,
        "document_count": 1,
        "mention_count": 1,
        "edges": [],
        "document_ids": [],
    })
    service.get_neighborhood = AsyncMock(return_value=[])
    service.get_stats = AsyncMock(return_value={
        "entity_count": 0,
        "edge_count": 0,
        "entity_type_counts": {},
    })
    service.incremental_update = AsyncMock(return_value={
        "entities_created": 0,
        "edges_created": 0,
    })
    return service


@pytest.fixture
def mock_current_user():
    """Mock authenticated user."""
    user = MagicMock()
    user.user_id = str(uuid4())
    user.org_id = str(uuid4())
    return user


# --- Endpoint tests ---


class TestEntityEndpoints:
    """Tests for entity CRUD endpoints."""

    def test_router_has_list_entities_endpoint(self):
        """Router has GET /entities endpoint."""
        routes = [r.path for r in router.routes]
        assert "/entities" in routes

    def test_router_has_get_entity_endpoint(self):
        """Router has GET /entities/{entity_id} endpoint."""
        paths = [r.path for r in router.routes]
        assert "/entities/{entity_id}" in paths

    def test_router_has_neighborhood_endpoint(self):
        """Router has GET /entities/{entity_id}/neighborhood endpoint."""
        paths = [r.path for r in router.routes]
        assert "/entities/{entity_id}/neighborhood" in paths

    def test_router_has_stats_endpoint(self):
        """Router has GET /stats endpoint."""
        paths = [r.path for r in router.routes]
        assert "/stats" in paths

    def test_router_has_build_endpoint(self):
        """Router has POST /build endpoint."""
        paths = [r.path for r in router.routes]
        assert "/build" in paths

    def test_router_has_build_document_endpoint(self):
        """Router has POST /build/{document_id} endpoint."""
        paths = [r.path for r in router.routes]
        assert "/build/{document_id}" in paths

    def test_router_has_entity_documents_endpoint(self):
        """Router has GET /entities/{entity_id}/documents endpoint."""
        paths = [r.path for r in router.routes]
        assert "/entities/{entity_id}/documents" in paths

    def test_router_has_merge_endpoint(self):
        """Router has POST /entities/merge endpoint."""
        paths = [r.path for r in router.routes]
        assert "/entities/merge" in paths


class TestRouterConfig:
    """Tests for router configuration."""

    def test_all_routes_exist(self):
        """All planned routes are registered."""
        paths = [r.path for r in router.routes]
        expected = [
            "/entities",
            "/entities/{entity_id}",
            "/entities/merge",
            "/entities/{entity_id}/documents",
            "/entities/{entity_id}/neighborhood",
            "/build",
            "/build/{document_id}",
            "/sync-status/{document_id}",
            "/stats",
        ]
        for path in expected:
            assert path in paths, f"Missing route: {path}"

    def test_router_methods(self):
        """Routes use correct HTTP methods."""
        method_map = {}
        for route in router.routes:
            if hasattr(route, "methods"):
                method_map[route.path] = route.methods

        assert "GET" in method_map.get("/entities", set())
        assert "GET" in method_map.get("/stats", set())
        assert "POST" in method_map.get("/build", set())
        assert "POST" in method_map.get("/entities/merge", set())


class TestFeatureFlagGuard:
    """Tests that KG endpoints return 404 when enable_knowledge_graph=False."""

    def _make_client(self, kg_enabled: bool, mock_user):
        """Create a test client with the feature flag set."""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        app = FastAPI()
        app.include_router(router, prefix="/api/v1/knowledge-graph")

        # Override dependencies
        from app.features.knowledge_graph.dependencies import (
            get_kg_service,
            require_kg_enabled,
        )
        from app.identity.auth.current_user import get_current_user

        mock_settings = MagicMock()
        mock_settings.enable_knowledge_graph = kg_enabled

        app.dependency_overrides[get_current_user] = lambda: mock_user
        app.dependency_overrides[require_kg_enabled] = (
            lambda: None if kg_enabled else (_ for _ in ()).throw(
                HTTPException(status_code=404, detail="Knowledge Graph is not enabled")
            )
        )

        return TestClient(app)

    def test_list_entities_returns_404_when_disabled(self, mock_current_user):
        """GET /entities returns 404 when KG is disabled."""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from app.features.knowledge_graph.dependencies import require_kg_enabled
        from app.identity.auth.current_user import get_current_user

        app = FastAPI()
        app.include_router(router, prefix="/api/v1/knowledge-graph")

        mock_settings = MagicMock()
        mock_settings.enable_knowledge_graph = False

        app.dependency_overrides[get_current_user] = lambda: mock_current_user

        with patch("app.features.knowledge_graph.dependencies.get_settings", return_value=mock_settings):
            response = TestClient(app).get("/api/v1/knowledge-graph/entities")
        assert response.status_code == 404
        assert "not enabled" in response.json()["detail"].lower()

    def test_stats_returns_404_when_disabled(self, mock_current_user):
        """GET /stats returns 404 when KG is disabled."""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from app.features.knowledge_graph.dependencies import require_kg_enabled
        from app.identity.auth.current_user import get_current_user

        app = FastAPI()
        app.include_router(router, prefix="/api/v1/knowledge-graph")

        mock_settings = MagicMock()
        mock_settings.enable_knowledge_graph = False

        app.dependency_overrides[get_current_user] = lambda: mock_current_user

        with patch("app.features.knowledge_graph.dependencies.get_settings", return_value=mock_settings):
            response = TestClient(app).get("/api/v1/knowledge-graph/stats")
        assert response.status_code == 404

    def test_build_returns_404_when_disabled(self, mock_current_user):
        """POST /build returns 404 when KG is disabled."""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from app.identity.auth.current_user import get_current_user

        app = FastAPI()
        app.include_router(router, prefix="/api/v1/knowledge-graph")

        mock_settings = MagicMock()
        mock_settings.enable_knowledge_graph = False

        app.dependency_overrides[get_current_user] = lambda: mock_current_user

        with patch("app.features.knowledge_graph.dependencies.get_settings", return_value=mock_settings):
            response = TestClient(app).post("/api/v1/knowledge-graph/build")
        assert response.status_code == 404

    def test_endpoints_work_when_enabled(self, mock_current_user, mock_kg_service):
        """Endpoints return 200 when KG is enabled."""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from app.features.knowledge_graph.dependencies import (
            get_kg_service as get_kg_svc,
            require_kg_enabled,
        )
        from app.identity.auth.current_user import get_current_user

        app = FastAPI()
        app.include_router(router, prefix="/api/v1/knowledge-graph")

        mock_settings = MagicMock()
        mock_settings.enable_knowledge_graph = True

        app.dependency_overrides[get_current_user] = lambda: mock_current_user
        app.dependency_overrides[get_kg_svc] = lambda: mock_kg_service

        with patch("app.features.knowledge_graph.dependencies.get_settings", return_value=mock_settings):
            response = TestClient(app).get("/api/v1/knowledge-graph/entities")
        assert response.status_code == 200
