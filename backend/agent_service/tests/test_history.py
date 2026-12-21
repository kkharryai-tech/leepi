"""Tests for HistoryService — similarity search and recent sources."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_service.history import HistoryService, embed_text


# ─── embed_text ───


class TestEmbedText:
    def test_embed_text_returns_list_of_floats(self):
        mock_embedding = MagicMock()
        mock_embedding.tolist.return_value = [0.1] * 384

        mock_model = MagicMock()
        mock_model.encode.return_value = mock_embedding

        with patch("agent_service.history._get_embedder", return_value=mock_model):
            result = embed_text("Hello world")

        assert isinstance(result, list)
        assert len(result) == 384
        assert all(isinstance(v, float) for v in result)
        mock_model.encode.assert_called_once_with("Hello world", normalize_embeddings=True)

    def test_embed_text_calls_with_normalization(self):
        mock_model = MagicMock()
        mock_model.encode.return_value = MagicMock(tolist=MagicMock(return_value=[0.0] * 384))

        with patch("agent_service.history._get_embedder", return_value=mock_model):
            embed_text("test input")

        _, kwargs = mock_model.encode.call_args
        assert kwargs.get("normalize_embeddings") is True


# ─── HistoryService.get_similar_runs ───


class TestGetSimilarRuns:
    @pytest.mark.asyncio
    async def test_empty_prompt_returns_empty_list(self, mock_session):
        service = HistoryService(mock_session)
        result = await service.get_similar_runs(user_id="u1", prompt="  ")
        assert result == []
        mock_session.execute.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_whitespace_only_prompt_returns_empty_list(self, mock_session):
        service = HistoryService(mock_session)
        result = await service.get_similar_runs(user_id="u1", prompt="\n\t ")
        assert result == []

    @pytest.mark.asyncio
    async def test_returns_runs_above_similarity_threshold(self, mock_session):
        run_id = uuid.uuid4()
        created_at = datetime.now(timezone.utc)

        row = {
            "id": run_id,
            "agent_slug": "presentation",
            "prompt": "AI agents overview",
            "options": {"audience": "General"},
            "run_metadata": {"slide_count": 10},
            "sections": [1, 2, 3],
            "created_at": created_at,
            "similarity_score": 0.82,
        }

        rows_result = MagicMock()
        rows_result.mappings.return_value.all.return_value = [row]
        mock_session.execute = AsyncMock(return_value=rows_result)

        mock_embedding = MagicMock()
        mock_embedding.tolist.return_value = [0.1] * 384

        mock_model = MagicMock()
        mock_model.encode.return_value = mock_embedding

        with patch("agent_service.history._get_embedder", return_value=mock_model):
            results = await service_instance(mock_session).get_similar_runs(
                user_id="u1", prompt="AI agents talk"
            )

        assert len(results) == 1
        assert results[0]["similarity_score"] == 0.82
        assert results[0]["sections_count"] == 3

    @pytest.mark.asyncio
    async def test_filters_out_low_similarity_runs(self, mock_session):
        row = {
            "id": uuid.uuid4(),
            "agent_slug": "presentation",
            "prompt": "something unrelated",
            "options": {},
            "run_metadata": {},
            "sections": [],
            "created_at": datetime.now(timezone.utc),
            "similarity_score": 0.15,  # below 0.3 threshold
        }

        rows_result = MagicMock()
        rows_result.mappings.return_value.all.return_value = [row]
        mock_session.execute = AsyncMock(return_value=rows_result)

        mock_model = MagicMock()
        mock_model.encode.return_value = MagicMock(tolist=MagicMock(return_value=[0.1] * 384))

        with patch("agent_service.history._get_embedder", return_value=mock_model):
            results = await HistoryService(mock_session).get_similar_runs(
                user_id="u1", prompt="AI agents"
            )

        # Low similarity filtered out
        assert results == []

    @pytest.mark.asyncio
    async def test_filters_by_agent_slug_when_provided(self, mock_session):
        rows_result = MagicMock()
        rows_result.mappings.return_value.all.return_value = []
        mock_session.execute = AsyncMock(return_value=rows_result)

        mock_model = MagicMock()
        mock_model.encode.return_value = MagicMock(tolist=MagicMock(return_value=[0.1] * 384))

        with patch("agent_service.history._get_embedder", return_value=mock_model):
            results = await HistoryService(mock_session).get_similar_runs(
                user_id="u1",
                prompt="make slides",
                agent_slug="presentation",
            )

        # Different SQL branch for agent_slug — still executes without error
        mock_session.execute.assert_awaited_once()
        assert results == []


# ─── HistoryService.get_recent_sources ───


class TestGetRecentSources:
    @pytest.mark.asyncio
    async def test_returns_user_sources(self, mock_session, mock_user_source):
        result = MagicMock()
        result.scalars.return_value.all.return_value = [mock_user_source]
        mock_session.execute = AsyncMock(return_value=result)

        service = HistoryService(mock_session)
        sources = await service.get_recent_sources(user_id="u1")

        assert len(sources) == 1
        assert sources[0] is mock_user_source
        mock_session.execute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_returns_empty_when_no_sources(self, mock_session):
        result = MagicMock()
        result.scalars.return_value.all.return_value = []
        mock_session.execute = AsyncMock(return_value=result)

        service = HistoryService(mock_session)
        sources = await service.get_recent_sources(user_id="u1")

        assert sources == []


# ─── Helper ───

def service_instance(session):
    return HistoryService(session)
