"""
Shared pytest fixtures for all tests.

Provides test clients, temporary databases, and sample data.
"""

import os
import sys
import tempfile
import pytest

# Add the app directory to the path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi.testclient import TestClient


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test databases."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def analytics_db_path(temp_dir):
    """Path for temporary analytics database."""
    return os.path.join(temp_dir, "analytics.db")


@pytest.fixture
def analytics_service(analytics_db_path):
    """Analytics service with temporary database."""
    from app.services.analytics import AnalyticsService
    service = AnalyticsService(db_path=analytics_db_path)
    yield service


@pytest.fixture
def sample_query_data():
    """Sample query data for testing."""
    return {
        "session_id": "test-session-123",
        "message_id": "msg-456",
        "query": "What is machine learning?",
        "input_tokens": 50,
        "output_tokens": 150,
        "latency_ms": 1200,
        "model_name": "llama3:8b"
    }


@pytest.fixture
def sample_retrieval_data():
    """Sample document retrieval data for testing."""
    return {
        "document_source": "test_document.pdf",
        "chunk_id": "chunk-001",
        "relevance_score": 0.85,
        "was_used": True
    }


@pytest.fixture
def multiple_queries_data():
    """Multiple query records for aggregation testing."""
    return [
        {
            "session_id": "session-1",
            "message_id": f"msg-{i}",
            "query": f"Query number {i}",
            "input_tokens": 40 + i * 10,
            "output_tokens": 100 + i * 20,
            "latency_ms": 800 + i * 100,
            "model_name": "llama3:8b"
        }
        for i in range(10)
    ]


@pytest.fixture
def test_client():
    """FastAPI test client."""
    from app.main import app
    return TestClient(app)


@pytest.fixture
def mock_analytics_service(temp_dir, monkeypatch):
    """
    Mock analytics service that replaces the global singleton.

    Uses a temporary database for isolation.
    """
    from app.services import analytics
    from app.services.analytics import AnalyticsService

    db_path = os.path.join(temp_dir, "test_analytics.db")
    test_service = AnalyticsService(db_path=db_path)

    # Replace the singleton
    monkeypatch.setattr(analytics, "_analytics_service", test_service)

    def get_test_service():
        return test_service

    monkeypatch.setattr(analytics, "get_analytics_service", get_test_service)

    yield test_service
