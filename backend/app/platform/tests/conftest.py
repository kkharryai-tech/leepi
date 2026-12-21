"""
Test fixtures for platform module tests.
"""

import os
import pytest
from unittest.mock import MagicMock, AsyncMock
from typing import Generator

# Set test environment
os.environ["ENVIRONMENT"] = "development"
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["CACHE_ENABLED"] = "false"
os.environ["QUEUE_ENABLED"] = "false"


@pytest.fixture
def mock_settings():
    """Create mock settings for testing."""
    from app.platform.config import Settings

    return Settings(
        environment="development",
        database_url="sqlite:///:memory:",
        cache_enabled=False,
        queue_enabled=False,
        llm_provider="groq",
        vector_provider="qdrant",
        storage_backend="local",
    )


@pytest.fixture
def mock_db_session():
    """Create a mock database session."""
    session = MagicMock()
    session.execute = MagicMock(return_value=MagicMock())
    session.commit = MagicMock()
    session.rollback = MagicMock()
    session.close = MagicMock()
    return session


@pytest.fixture
def mock_cache():
    """Create a mock cache instance."""
    cache = AsyncMock()
    cache.get = AsyncMock(return_value=None)
    cache.set = AsyncMock(return_value=True)
    cache.delete = AsyncMock(return_value=True)
    cache.exists = AsyncMock(return_value=False)
    return cache


@pytest.fixture
def mock_llm_provider():
    """Create a mock LLM provider."""
    from app.platform.llm import LLMResponse

    provider = AsyncMock()
    provider.model_name = "test-model"
    provider.generate = AsyncMock(
        return_value=LLMResponse(
            content="Test response",
            model="test-model",
            input_tokens=10,
            output_tokens=20,
            total_tokens=30,
        )
    )
    provider.health_check = AsyncMock(return_value=True)
    return provider


@pytest.fixture
def mock_vector_store():
    """Create a mock vector store."""
    from app.platform.vector import SearchResult

    store = AsyncMock()
    store.upsert = AsyncMock()
    store.search = AsyncMock(
        return_value=[
            SearchResult(
                id="1",
                score=0.95,
                content="Test content",
                metadata={"source": "test"},
            )
        ]
    )
    store.delete = AsyncMock(return_value=1)
    store.health_check = AsyncMock(return_value=True)
    return store


@pytest.fixture
def test_db():
    """Create a test database."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.platform.database import Base

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)

    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()

    yield session

    session.close()
    Base.metadata.drop_all(bind=engine)
