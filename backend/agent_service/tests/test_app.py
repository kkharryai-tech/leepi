"""Integration tests for the FastAPI app endpoints — mocked DB + registry."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from agent_service.base import BaseAgent
from agent_service.schemas import (
    AgentInfo,
    AgentRunRequest,
    AgentRunResponse,
    InputField,
    Source,
    SourceType,
)


# ─── Fixtures ───


class StubAgent(BaseAgent):
    """Minimal in-memory agent for testing the app layer."""

    @property
    def slug(self) -> str:
        return "stub"

    @property
    def display_name(self) -> str:
        return "Stub Agent"

    @property
    def description(self) -> str:
        return "Test agent"

    @property
    def icon(self) -> str:
        return "test"

    @property
    def category(self) -> str:
        return "test"

    @property
    def accepted_sources(self) -> list[SourceType]:
        return [SourceType.TEXT]

    @property
    def input_fields(self) -> list[InputField]:
        return []

    async def run(
        self, sources: list[Source], prompt: str, options: dict
    ) -> AgentRunResponse:
        return AgentRunResponse(
            run_id=uuid.uuid4(),
            sections=[{"type": "text", "title": "Result", "data": {"content": "done"}}],
            metadata={"slide_count": 1},
        )


def _make_mock_session():
    """Return a mock AsyncSession that behaves as an async context manager."""
    session = AsyncMock()
    session.execute = AsyncMock()
    session.flush = AsyncMock()
    session.commit = AsyncMock()
    session.add = MagicMock()
    return session


@pytest.fixture
async def client():
    """Test client with mocked DB, embedding preload, and stub agent registered."""
    mock_session = _make_mock_session()

    @asynccontextmanager
    async def mock_get_session():
        yield mock_session

    # Patch all external I/O before importing the app
    patches = [
        patch("agent_service.db.engine.init_db", new_callable=AsyncMock),
        patch("agent_service.db.engine.dispose_engine", new_callable=AsyncMock),
        patch("agent_service.history._get_embedder", return_value=MagicMock()),
        patch("agent_service.db.engine.get_session", mock_get_session),
    ]

    with patches[0], patches[1], patches[2], patches[3]:
        from agent_service.app import app
        from agent_service.registry import registry

        # Register stub agent (idempotent — same slug won't cause duplicate issues)
        registry.register(StubAgent())

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            yield ac, mock_session


# ─── /health ───


class TestHealth:
    @pytest.mark.asyncio
    async def test_health_returns_ok(self, client):
        ac, mock_session = client

        mock_engine = MagicMock()
        mock_conn = AsyncMock()
        mock_conn.execute = AsyncMock()
        mock_engine.connect.return_value.__aenter__ = AsyncMock(return_value=mock_conn)
        mock_engine.connect.return_value.__aexit__ = AsyncMock(return_value=False)

        with patch("agent_service.db.engine.get_engine", return_value=mock_engine):
            resp = await ac.get("/health")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert "stub" in body["agents"]

    @pytest.mark.asyncio
    async def test_health_db_disconnected_on_error(self, client):
        ac, _ = client

        mock_engine = MagicMock()
        mock_engine.connect.side_effect = Exception("DB down")

        with patch("agent_service.db.engine.get_engine", return_value=mock_engine):
            resp = await ac.get("/health")

        assert resp.status_code == 200
        assert resp.json()["db"] == "disconnected"


# ─── /agents/ ───


class TestListAgents:
    @pytest.mark.asyncio
    async def test_lists_registered_agents(self, client):
        ac, _ = client
        resp = await ac.get("/agents/")
        assert resp.status_code == 200
        slugs = [a["slug"] for a in resp.json()]
        assert "stub" in slugs

    @pytest.mark.asyncio
    async def test_agent_info_has_required_fields(self, client):
        ac, _ = client
        resp = await ac.get("/agents/")
        assert resp.status_code == 200
        agent = next(a for a in resp.json() if a["slug"] == "stub")
        assert "display_name" in agent
        assert "accepted_sources" in agent
        assert "input_fields" in agent


# ─── /agents/{slug} ───


class TestGetAgent:
    @pytest.mark.asyncio
    async def test_returns_agent_info(self, client):
        ac, _ = client
        resp = await ac.get("/agents/stub")
        assert resp.status_code == 200
        assert resp.json()["slug"] == "stub"

    @pytest.mark.asyncio
    async def test_unknown_slug_returns_404(self, client):
        ac, _ = client
        resp = await ac.get("/agents/does-not-exist")
        assert resp.status_code == 404


# ─── POST /agents/{slug}/run ───


class TestRunAgent:
    @pytest.mark.asyncio
    async def test_successful_run_returns_sections(self, client):
        ac, mock_session = client

        run_id = uuid.uuid4()
        mock_run = MagicMock()
        mock_run.id = run_id

        # Mock the entire AgentRepository so create_run returns a run with a real UUID.
        # (mock_session.flush() can't trigger SQLAlchemy's column default for the PK.)
        mock_repo = AsyncMock()
        mock_repo.create_run = AsyncMock(return_value=mock_run)
        mock_repo.complete_run = AsyncMock()
        mock_repo.fail_run = AsyncMock()
        mock_repo.update_embedding = AsyncMock()

        with patch("agent_service.repository.AgentRepository", return_value=mock_repo), \
             patch("agent_service.history.embed_text", return_value=[0.1] * 384):
            resp = await ac.post(
                "/agents/stub/run",
                json={
                    "user_id": "user-1",
                    "org_id": "org-1",
                    "sources": [{"type": "text", "value": "Hello", "label": ""}],
                    "prompt": "Make slides",
                    "options": {},
                },
            )

        assert resp.status_code == 200
        body = resp.json()
        assert "sections" in body
        assert len(body["sections"]) == 1

    @pytest.mark.asyncio
    async def test_unknown_agent_returns_404(self, client):
        ac, _ = client
        resp = await ac.post(
            "/agents/unknown-agent/run",
            json={
                "user_id": "u",
                "org_id": "o",
                "sources": [{"type": "text", "value": "hi", "label": ""}],
            },
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_too_many_sources_returns_400(self, client):
        ac, _ = client
        # StubAgent.max_sources = 10; send 11
        sources = [{"type": "text", "value": f"Source {i}", "label": ""} for i in range(11)]
        resp = await ac.post(
            "/agents/stub/run",
            json={"user_id": "u", "org_id": "o", "sources": sources},
        )
        assert resp.status_code == 400
        assert "Too many sources" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_empty_sources_returns_422(self, client):
        ac, _ = client
        resp = await ac.post(
            "/agents/stub/run",
            json={"user_id": "u", "org_id": "o", "sources": []},
        )
        assert resp.status_code == 422


# ─── GET /agents/runs/{run_id} ───


class TestGetRun:
    @pytest.mark.asyncio
    async def test_returns_run_details(self, client):
        ac, mock_session = client
        run_id = uuid.UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")

        mock_run = MagicMock()
        mock_run.id = run_id
        mock_run.agent_slug = "stub"
        mock_run.prompt = "Make slides"
        mock_run.options = {}
        mock_run.status = "completed"
        mock_run.sections = [{"type": "header"}]
        mock_run.run_metadata = {}
        mock_run.error = None
        mock_run.created_at.isoformat.return_value = "2024-01-01T00:00:00+00:00"
        mock_run.completed_at.isoformat.return_value = "2024-01-01T01:00:00+00:00"

        run_result = MagicMock()
        run_result.scalar_one_or_none.return_value = mock_run

        sources_result = MagicMock()
        sources_result.scalars.return_value.all.return_value = []

        mock_session.execute = AsyncMock(side_effect=[run_result, sources_result])

        resp = await ac.get(f"/agents/runs/{run_id}")

        assert resp.status_code == 200
        body = resp.json()
        assert body["agent_slug"] == "stub"
        assert body["status"] == "completed"

    @pytest.mark.asyncio
    async def test_returns_404_when_run_not_found(self, client):
        ac, mock_session = client
        missing_id = uuid.uuid4()

        result = MagicMock()
        result.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=result)

        resp = await ac.get(f"/agents/runs/{missing_id}")

        assert resp.status_code == 404


# ─── GET /agents/history ───


class TestGetHistory:
    @pytest.mark.asyncio
    async def test_returns_paginated_history(self, client):
        ac, mock_session = client
        run_id = uuid.uuid4()

        mock_run = MagicMock()
        mock_run.id = run_id
        mock_run.agent_slug = "stub"
        mock_run.prompt = "Make a deck"
        mock_run.options = {}
        mock_run.sections = [1, 2, 3]
        mock_run.created_at = datetime(2024, 1, 1, tzinfo=timezone.utc)

        count_result = MagicMock()
        count_result.scalar_one.return_value = 1

        rows_result = MagicMock()
        rows_result.scalars.return_value.all.return_value = [mock_run]

        mock_session.execute = AsyncMock(side_effect=[count_result, rows_result])

        resp = await ac.get("/agents/history", params={"user_id": "user-1"})

        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] == 1
        assert len(body["runs"]) == 1
        assert body["runs"][0]["agent_slug"] == "stub"

    @pytest.mark.asyncio
    async def test_history_requires_user_id(self, client):
        ac, _ = client
        resp = await ac.get("/agents/history")
        assert resp.status_code == 422


# ─── GET /agents/history/similar ───


class TestGetSimilarRuns:
    @pytest.mark.asyncio
    async def test_returns_similar_runs(self, client):
        ac, mock_session = client

        row = {
            "id": uuid.uuid4(),
            "agent_slug": "stub",
            "prompt": "Previous similar prompt",
            "options": {},
            "run_metadata": {},
            "sections": [1],
            "created_at": datetime(2024, 1, 1, tzinfo=timezone.utc),
            "similarity_score": 0.75,
        }
        rows_result = MagicMock()
        rows_result.mappings.return_value.all.return_value = [row]
        mock_session.execute = AsyncMock(return_value=rows_result)

        mock_model = MagicMock()
        mock_model.encode.return_value = MagicMock(tolist=MagicMock(return_value=[0.1] * 384))

        with patch("agent_service.history._get_embedder", return_value=mock_model):
            resp = await ac.get(
                "/agents/history/similar",
                params={"user_id": "user-1", "prompt": "Make slides about AI"},
            )

        assert resp.status_code == 200
        body = resp.json()
        assert len(body["runs"]) == 1
        assert body["runs"][0]["similarity_score"] == 0.75


# ─── GET /agents/sources/recent ───


class TestGetRecentSources:
    @pytest.mark.asyncio
    async def test_returns_recent_sources(self, client):
        ac, mock_session = client

        mock_source = MagicMock()
        mock_source.type = "youtube_url"
        mock_source.value = "https://youtube.com/watch?v=abc12345678"
        mock_source.label = "My Video"
        mock_source.last_used_at = datetime(2024, 1, 1, tzinfo=timezone.utc)
        mock_source.use_count = 5

        result = MagicMock()
        result.scalars.return_value.all.return_value = [mock_source]
        mock_session.execute = AsyncMock(return_value=result)

        resp = await ac.get("/agents/sources/recent", params={"user_id": "user-1"})

        assert resp.status_code == 200
        sources = resp.json()["sources"]
        assert len(sources) == 1
        assert sources[0]["type"] == "youtube_url"
        assert sources[0]["use_count"] == 5
