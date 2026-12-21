"""Shared fixtures for Knowledge Graph tests."""

import pytest
from uuid import uuid4


@pytest.fixture
def org_id():
    """Sample organization ID for test isolation."""
    return str(uuid4())


@pytest.fixture
def user_id():
    """Sample user ID for audit fields."""
    return str(uuid4())
