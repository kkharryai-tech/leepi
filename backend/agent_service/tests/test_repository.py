"""Tests for AgentRepository — CRUD operations with mocked AsyncSession."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from agent_service.db.models import AgentRun, RunSource, UserSource
from agent_service.repository import AgentRepository
from agent_service.schemas import Source, SourceType


class TestCreateRun:
    @pytest.mark.asyncio
    async def test_creates_run_and_sources(self, mock_session, user_id, org_id, mock_user_source):
        repo = AgentRepository(mock_session)
        sources = [
            Source(type=SourceType.YOUTUBE_URL, value="https://youtu.be/abc12345678", label="Vid"),
        ]

        # _upsert_source returns mock_user_source
        upsert_result = MagicMock()
        upsert_result.scalar_one.return_value = mock_user_source
        mock_session.execute = AsyncMock(return_value=upsert_result)

        run = await repo.create_run(
            user_id=user_id,
            org_id=org_id,
            agent_slug="presentation",
            prompt="Make slides",
            options={"audience": "General"},
            sources=sources,
        )

        # session.add called twice: once for AgentRun, once for RunSource
        assert mock_session.add.call_count == 2
        assert mock_session.flush.await_count == 2
        assert run.agent_slug == "presentation"
        assert run.prompt == "Make slides"
        assert run.status == "running"

    @pytest.mark.asyncio
    async def test_creates_run_without_sources(self, mock_session, user_id, org_id):
        repo = AgentRepository(mock_session)

        run = await repo.create_run(
            user_id=user_id,
            org_id=org_id,
            agent_slug="presentation",
            prompt="",
            options={},
            sources=[],
        )

        # Only AgentRun added (no sources)
        assert mock_session.add.call_count == 1
        assert run.status == "running"


class TestCompleteRun:
    @pytest.mark.asyncio
    async def test_marks_run_completed(self, mock_session, run_id):
        repo = AgentRepository(mock_session)
        sections = [{"type": "header", "title": "Slide 1", "data": {}}]
        metadata = {"slide_count": 1}

        await repo.complete_run(run_id=run_id, sections=sections, metadata=metadata)

        mock_session.execute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_fail_run_sets_error(self, mock_session, run_id):
        repo = AgentRepository(mock_session)

        await repo.fail_run(run_id=run_id, error="Something went wrong")

        mock_session.execute.assert_awaited_once()


class TestGetRun:
    @pytest.mark.asyncio
    async def test_returns_run_when_found(self, mock_session, mock_agent_run, run_id):
        repo = AgentRepository(mock_session)

        scalar_result = MagicMock()
        scalar_result.scalar_one_or_none.return_value = mock_agent_run
        mock_session.execute = AsyncMock(return_value=scalar_result)

        result = await repo.get_run(run_id)

        assert result is mock_agent_run
        mock_session.execute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_returns_none_when_not_found(self, mock_session, run_id):
        repo = AgentRepository(mock_session)

        scalar_result = MagicMock()
        scalar_result.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=scalar_result)

        result = await repo.get_run(run_id)

        assert result is None


class TestGetUserRuns:
    @pytest.mark.asyncio
    async def test_returns_paginated_runs(self, mock_session, mock_agent_run, user_id):
        repo = AgentRepository(mock_session)

        # First call → count query, second call → paginated rows
        count_result = MagicMock()
        count_result.scalar_one.return_value = 1

        rows_result = MagicMock()
        rows_result.scalars.return_value.all.return_value = [mock_agent_run]

        mock_session.execute = AsyncMock(side_effect=[count_result, rows_result])

        runs, total = await repo.get_user_runs(user_id=user_id)

        assert total == 1
        assert len(runs) == 1
        assert runs[0] is mock_agent_run

    @pytest.mark.asyncio
    async def test_filters_by_agent_slug(self, mock_session, user_id):
        repo = AgentRepository(mock_session)

        count_result = MagicMock()
        count_result.scalar_one.return_value = 0
        rows_result = MagicMock()
        rows_result.scalars.return_value.all.return_value = []
        mock_session.execute = AsyncMock(side_effect=[count_result, rows_result])

        runs, total = await repo.get_user_runs(user_id=user_id, agent_slug="presentation")

        assert total == 0
        assert runs == []


class TestUpdateEmbedding:
    @pytest.mark.asyncio
    async def test_stores_embedding(self, mock_session, run_id):
        repo = AgentRepository(mock_session)
        embedding = [0.1] * 384

        await repo.update_embedding(run_id, embedding)

        mock_session.execute.assert_awaited_once()


class TestGetSourcesForRun:
    @pytest.mark.asyncio
    async def test_returns_sources_in_order(self, mock_session, mock_user_source, run_id):
        repo = AgentRepository(mock_session)

        result = MagicMock()
        result.scalars.return_value.all.return_value = [mock_user_source]
        mock_session.execute = AsyncMock(return_value=result)

        sources = await repo.get_sources_for_run(run_id)

        assert len(sources) == 1
        assert sources[0] is mock_user_source


class TestUpsertSource:
    @pytest.mark.asyncio
    async def test_upserts_and_returns_user_source(self, mock_session, user_id, org_id, mock_user_source):
        repo = AgentRepository(mock_session)

        upsert_result = MagicMock()
        upsert_result.scalar_one.return_value = mock_user_source
        mock_session.execute = AsyncMock(return_value=upsert_result)

        source = Source(
            type=SourceType.YOUTUBE_URL,
            value="https://youtube.com/watch?v=dQw4w9WgXcQ",
            label="Test Video",
        )
        result = await repo._upsert_source(user_id=user_id, org_id=org_id, source=source)

        assert result is mock_user_source
        mock_session.execute.assert_awaited_once()


class TestGetRecentSources:
    @pytest.mark.asyncio
    async def test_returns_sources_ordered_by_last_used(self, mock_session, mock_user_source, user_id):
        repo = AgentRepository(mock_session)

        result = MagicMock()
        result.scalars.return_value.all.return_value = [mock_user_source]
        mock_session.execute = AsyncMock(return_value=result)

        sources = await repo.get_recent_sources(user_id=user_id)

        assert len(sources) == 1
        assert sources[0] is mock_user_source
