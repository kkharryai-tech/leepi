"""Shared fixtures for connector module tests."""

import pytest
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4


@pytest.fixture
def mock_session():
    """Mock AsyncSession for repository tests."""
    session = AsyncMock()
    session.execute = AsyncMock()
    session.commit = AsyncMock()
    session.flush = AsyncMock()
    session.refresh = AsyncMock()
    session.add = MagicMock()  # add() is sync in SQLAlchemy
    return session


@pytest.fixture
def org_id():
    """Random org ID for test isolation."""
    return str(uuid4())


@pytest.fixture
def user_id():
    """Random user ID for test isolation."""
    return str(uuid4())


@pytest.fixture
def mock_cache():
    """Mock ICache for quota manager tests."""
    cache = AsyncMock()
    cache.get = AsyncMock(return_value=None)
    cache.set = AsyncMock()
    cache.increment = AsyncMock(return_value=1)
    return cache
