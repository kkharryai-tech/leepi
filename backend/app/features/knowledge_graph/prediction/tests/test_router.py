"""Tests for prediction router endpoints."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.features.knowledge_graph.prediction.router import prediction_router


# ── Test app setup ───────────────────────────────────────────────────

def _build_test_app(mock_service, mock_user):
    """Build FastAPI app with mocked dependencies."""
    app = FastAPI()
    app.include_router(prediction_router, prefix="/api/v1/knowledge-graph/predictions")

    from app.features.knowledge_graph.prediction.router import (
        get_prediction_service,
    )
    from app.identity.auth.current_user import get_current_user
    from app.features.knowledge_graph.dependencies import require_kg_enabled

    app.dependency_overrides[get_prediction_service] = lambda: mock_service
    app.dependency_overrides[get_current_user] = lambda: mock_user
    app.dependency_overrides[require_kg_enabled] = lambda: None

    return TestClient(app)


@pytest.fixture
def mock_user():
    user = MagicMock()
    user.org_id = "org1"
    user.id = "user1"
    return user


@pytest.fixture
def mock_service():
    return AsyncMock()


class TestPredictLinksEndpoint:
    """Test GET /entities/{entity_id}/predicted-links."""

    def test_predict_links_success(self, mock_service, mock_user):
        mock_service.predict_links = AsyncMock(return_value={
            "entity_id": "e1",
            "entity_name": "Alice",
            "direction": "tail",
            "predictions": [
                {
                    "entity_id": "e2",
                    "entity_name": "Acme",
                    "entity_type": "ORGANIZATION",
                    "score": -0.5,
                    "relationship_type": "WORKS_FOR",
                }
            ],
            "model_trained": True,
            "training_stats": {"epochs": 100, "n_entities": 10, "n_triples": 20},
        })

        client = _build_test_app(mock_service, mock_user)
        resp = client.get(
            "/api/v1/knowledge-graph/predictions/entities/e1/predicted-links",
            params={"relationship_type": "WORKS_FOR"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["entity_id"] == "e1"
        assert len(data["predictions"]) == 1
        assert data["predictions"][0]["entity_name"] == "Acme"

    def test_predict_links_with_document_scope(self, mock_service, mock_user):
        mock_service.predict_links = AsyncMock(return_value={
            "entity_id": "e1",
            "entity_name": "Alice",
            "direction": "tail",
            "predictions": [],
            "model_trained": True,
            "training_stats": None,
        })

        client = _build_test_app(mock_service, mock_user)
        resp = client.get(
            "/api/v1/knowledge-graph/predictions/entities/e1/predicted-links",
            params={
                "relationship_type": "WORKS_FOR",
                "document_id": "doc1",
            },
        )

        assert resp.status_code == 200
        mock_service.predict_links.assert_awaited_once()
        call_kwargs = mock_service.predict_links.call_args.kwargs
        assert call_kwargs["document_id"] == "doc1"

    def test_predict_links_requires_relationship_type(self, mock_service, mock_user):
        client = _build_test_app(mock_service, mock_user)
        resp = client.get(
            "/api/v1/knowledge-graph/predictions/entities/e1/predicted-links",
        )
        assert resp.status_code == 422  # Missing required param

    def test_predict_links_head_direction(self, mock_service, mock_user):
        mock_service.predict_links = AsyncMock(return_value={
            "entity_id": "e1",
            "entity_name": "Alice",
            "direction": "head",
            "predictions": [],
            "model_trained": False,
            "training_stats": None,
        })

        client = _build_test_app(mock_service, mock_user)
        resp = client.get(
            "/api/v1/knowledge-graph/predictions/entities/e1/predicted-links",
            params={"relationship_type": "WORKS_FOR", "direction": "head"},
        )

        assert resp.status_code == 200
        call_kwargs = mock_service.predict_links.call_args.kwargs
        assert call_kwargs["direction"] == "head"

    def test_predict_links_top_k_param(self, mock_service, mock_user):
        mock_service.predict_links = AsyncMock(return_value={
            "entity_id": "e1",
            "entity_name": "Alice",
            "direction": "tail",
            "predictions": [],
            "model_trained": False,
            "training_stats": None,
        })

        client = _build_test_app(mock_service, mock_user)
        resp = client.get(
            "/api/v1/knowledge-graph/predictions/entities/e1/predicted-links",
            params={"relationship_type": "WORKS_FOR", "top_k": 5},
        )

        assert resp.status_code == 200
        call_kwargs = mock_service.predict_links.call_args.kwargs
        assert call_kwargs["top_k"] == 5
