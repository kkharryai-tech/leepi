"""Shared fixtures for agent-service tests."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_service.db.models import AgentRun, UserSource
from agent_service.schemas import Source, SourceType


# ─── Identity fixtures ───


@pytest.fixture
def user_id() -> str:
    return "user-test-123"


@pytest.fixture
def org_id() -> str:
    return "org-test-456"


@pytest.fixture
def run_id() -> uuid.UUID:
    return uuid.UUID("12345678-1234-5678-1234-567812345678")


# ─── DB fixtures ───


@pytest.fixture
def mock_session() -> AsyncMock:
    session = AsyncMock()
    session.execute = AsyncMock()
    session.flush = AsyncMock()
    session.commit = AsyncMock()
    session.add = MagicMock()
    session.refresh = AsyncMock()
    return session


@pytest.fixture
def mock_get_session(mock_session):
    """Async context manager that yields mock_session."""

    @asynccontextmanager
    async def _get_session():
        yield mock_session

    return _get_session


# ─── Model fixtures ───


@pytest.fixture
def mock_agent_run(run_id: uuid.UUID, user_id: str, org_id: str) -> AgentRun:
    run = AgentRun()
    run.id = run_id
    run.user_id = user_id
    run.org_id = org_id
    run.agent_slug = "presentation"
    run.prompt = "Create slides about AI"
    run.options = {"audience": "General", "slide_count": 5}
    run.status = "completed"
    run.sections = [{"type": "header", "title": "AI Overview", "data": {"content": "AI"}}]
    run.run_metadata = {"slide_count": 1}
    run.created_at = datetime(2024, 1, 1, tzinfo=timezone.utc)
    run.completed_at = datetime(2024, 1, 1, 1, tzinfo=timezone.utc)
    return run


@pytest.fixture
def mock_user_source(user_id: str, org_id: str) -> UserSource:
    source = UserSource()
    source.id = uuid.uuid4()
    source.user_id = user_id
    source.org_id = org_id
    source.type = "youtube_url"
    source.value = "https://youtube.com/watch?v=dQw4w9WgXcQ"
    source.label = "Test Video"
    source.last_used_at = datetime(2024, 1, 1, tzinfo=timezone.utc)
    source.use_count = 3
    source.created_at = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return source


# ─── Source fixtures ───


@pytest.fixture
def youtube_source() -> Source:
    return Source(
        type=SourceType.YOUTUBE_URL,
        value="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        label="Test Video",
    )


@pytest.fixture
def text_source() -> Source:
    return Source(
        type=SourceType.TEXT,
        value="This is test content for the presentation.",
        label="Pasted notes",
    )


@pytest.fixture
def web_source() -> Source:
    return Source(
        type=SourceType.WEB_URL,
        value="https://example.com/article",
        label="Example Article",
    )


@pytest.fixture
def file_source() -> Source:
    return Source(
        type=SourceType.FILE,
        value="Extracted text content from a PDF document about AI agents.",
        label="report.pdf",
    )
