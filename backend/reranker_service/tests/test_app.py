"""Tests for the reranker microservice app."""

import math
from unittest.mock import patch, MagicMock

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def mock_model():
    """Mock CrossEncoder model."""
    model = MagicMock()
    # Simulate raw logit scores (before sigmoid)
    model.predict.return_value = [2.5, -1.0, 0.5]
    return model


@pytest.fixture
def client(mock_model):
    """Create test client with mocked model."""
    import reranker_service.app as app_module

    app_module._model = mock_model
    from reranker_service.app import app

    return TestClient(app)


class TestHealthEndpoint:
    """Test GET /health."""

    def test_health_model_loaded(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True
        assert "model_name" in data

    def test_health_model_not_loaded(self):
        import reranker_service.app as app_module

        original = app_module._model
        app_module._model = None
        try:
            from reranker_service.app import app

            test_client = TestClient(app)
            response = test_client.get("/health")
            data = response.json()
            assert data["status"] == "loading"
            assert data["model_loaded"] is False
        finally:
            app_module._model = original


class TestRerankEndpoint:
    """Test POST /rerank."""

    def test_rerank_empty_chunks(self, client):
        response = client.post(
            "/rerank",
            json={"query": "test", "chunks": [], "top_n": 10},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["results"] == []
        assert data["input_count"] == 0
        assert data["output_count"] == 0

    def test_rerank_success(self, client, mock_model):
        chunks = [
            {"chunk_id": "c1", "document_id": "d1", "content": "Machine learning basics", "score": 0.8},
            {"chunk_id": "c2", "document_id": "d1", "content": "Deep learning intro", "score": 0.7},
            {"chunk_id": "c3", "document_id": "d2", "content": "Python programming", "score": 0.5},
        ]
        response = client.post(
            "/rerank",
            json={"query": "machine learning", "chunks": chunks, "top_n": 2},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data["results"]) == 2
        assert data["input_count"] == 3
        assert data["output_count"] == 2
        assert data["latency_ms"] >= 0

        # First result should be highest score (logit 2.5 → sigmoid ~0.924)
        top_result = data["results"][0]
        assert top_result["chunk_id"] == "c1"
        expected_score = 1.0 / (1.0 + math.exp(-2.5))
        assert abs(top_result["rerank_score"] - expected_score) < 0.01

    def test_rerank_preserves_metadata(self, client, mock_model):
        chunks = [
            {
                "chunk_id": "c1",
                "document_id": "d1",
                "content": "test",
                "score": 0.5,
                "metadata": {"page": 3, "section": "intro"},
            },
        ]
        mock_model.predict.return_value = [1.0]

        response = client.post(
            "/rerank",
            json={"query": "test", "chunks": chunks, "top_n": 10},
        )

        data = response.json()
        assert data["results"][0]["metadata"] == {"page": 3, "section": "intro"}

    def test_rerank_applies_sigmoid(self, client, mock_model):
        """Verify negative logits get proper sigmoid normalization."""
        mock_model.predict.return_value = [-5.0]
        chunks = [{"chunk_id": "c1", "document_id": "d1", "content": "test", "score": 0.5}]

        response = client.post(
            "/rerank",
            json={"query": "test", "chunks": chunks, "top_n": 1},
        )

        data = response.json()
        score = data["results"][0]["rerank_score"]
        expected = 1.0 / (1.0 + math.exp(5.0))  # sigmoid(-5) ≈ 0.0067
        assert abs(score - expected) < 0.001

    def test_rerank_sorts_by_score_descending(self, client, mock_model):
        mock_model.predict.return_value = [0.1, 3.0, 1.5]
        chunks = [
            {"chunk_id": "c1", "content": "low", "score": 0.8},
            {"chunk_id": "c2", "content": "high", "score": 0.3},
            {"chunk_id": "c3", "content": "mid", "score": 0.5},
        ]

        response = client.post(
            "/rerank",
            json={"query": "test", "chunks": chunks, "top_n": 3},
        )

        data = response.json()
        scores = [r["rerank_score"] for r in data["results"]]
        assert scores == sorted(scores, reverse=True)
        assert data["results"][0]["chunk_id"] == "c2"  # highest logit = 3.0

    def test_rerank_top_n_limits_output(self, client, mock_model):
        mock_model.predict.return_value = [1.0, 2.0, 3.0, 4.0, 5.0]
        chunks = [
            {"chunk_id": f"c{i}", "content": f"chunk {i}", "score": 0.5}
            for i in range(5)
        ]

        response = client.post(
            "/rerank",
            json={"query": "test", "chunks": chunks, "top_n": 2},
        )

        data = response.json()
        assert len(data["results"]) == 2

    def test_rerank_model_not_loaded_returns_503(self):
        import reranker_service.app as app_module

        original = app_module._model
        app_module._model = None
        try:
            from reranker_service.app import app

            test_client = TestClient(app)
            response = test_client.post(
                "/rerank",
                json={"query": "test", "chunks": [{"content": "x"}], "top_n": 1},
            )
            assert response.status_code == 503
        finally:
            app_module._model = original

    def test_rerank_tracks_original_rank(self, client, mock_model):
        mock_model.predict.return_value = [0.1, 3.0]
        chunks = [
            {"chunk_id": "first", "content": "a", "score": 0.9},
            {"chunk_id": "second", "content": "b", "score": 0.1},
        ]

        response = client.post(
            "/rerank",
            json={"query": "test", "chunks": chunks, "top_n": 2},
        )

        data = response.json()
        # "second" had higher rerank score, should be new_rank=0
        assert data["results"][0]["chunk_id"] == "second"
        assert data["results"][0]["original_rank"] == 1
        assert data["results"][0]["new_rank"] == 0
        # "first" drops to new_rank=1
        assert data["results"][1]["chunk_id"] == "first"
        assert data["results"][1]["original_rank"] == 0
        assert data["results"][1]["new_rank"] == 1
