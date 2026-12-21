"""Tests for /api/v1/agents/ router — auth, file resolution, proxy logic."""

import os
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://x:x@localhost/x")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379")
os.environ.setdefault("QDRANT_URL", "http://localhost:6333")

# Pre-load identity models for SQLAlchemy mapper resolution
from app.identity.tenants.models import Organization, Membership  # noqa: F401
from app.identity.users.models import User  # noqa: F401

from app.features.agents.user_agents.remote_client import AgentServiceError
from app.features.agents.user_agents.router import _resolve_file_sources
from app.features.agents.user_agents.schemas import AgentSource, AgentSourceType


# ─── Fixtures ───


@pytest.fixture
def org_id() -> str:
    return str(uuid4())


@pytest.fixture
def user_id() -> str:
    return str(uuid4())


@pytest.fixture
def mock_session():
    session = AsyncMock()
    session.execute = AsyncMock()
    session.commit = AsyncMock()
    session.flush = AsyncMock()
    session.refresh = AsyncMock()
    return session


# ─── _resolve_file_sources unit tests ───


class TestResolveFileSources:
    """Unit tests for the FILE source resolution helper."""

    @pytest.mark.asyncio
    async def test_non_file_sources_pass_through(self, mock_session, org_id):
        sources = [
            AgentSource(type="web_url", value="https://example.com", label="Example"),
            AgentSource(type="youtube_url", value="https://youtu.be/abc", label="Video"),
            AgentSource(type="text", value="some text", label="Notes"),
        ]

        result = await _resolve_file_sources(sources, org_id, mock_session)

        assert len(result) == 3
        assert result[0] == {"type": "web_url", "value": "https://example.com", "label": "Example"}
        assert result[1] == {"type": "youtube_url", "value": "https://youtu.be/abc", "label": "Video"}
        assert result[2] == {"type": "text", "value": "some text", "label": "Notes"}

    @pytest.mark.asyncio
    async def test_file_source_resolved_to_text(self, mock_session, org_id):
        doc_id = str(uuid4())
        sources = [AgentSource(type="file", value=doc_id, label="report.pdf")]

        # Mock document lookup
        mock_doc = MagicMock()
        mock_doc.title = "Q4 Report"
        mock_doc_result = MagicMock()
        mock_doc_result.scalar_one_or_none.return_value = mock_doc

        # Mock chunk lookup
        chunk1 = MagicMock()
        chunk1.content = "Introduction text"
        chunk2 = MagicMock()
        chunk2.content = "Financial data"
        mock_chunks_result = MagicMock()
        mock_chunks_result.scalars.return_value.all.return_value = [chunk1, chunk2]

        mock_session.execute.side_effect = [mock_doc_result, mock_chunks_result]

        result = await _resolve_file_sources(sources, org_id, mock_session)

        assert len(result) == 1
        assert result[0]["type"] == "file"
        assert "Introduction text" in result[0]["value"]
        assert "Financial data" in result[0]["value"]
        assert result[0]["label"] == "report.pdf"  # User-provided label takes priority

    @pytest.mark.asyncio
    async def test_file_source_uses_doc_title_when_no_label(self, mock_session, org_id):
        doc_id = str(uuid4())
        sources = [AgentSource(type="file", value=doc_id, label="")]

        mock_doc = MagicMock()
        mock_doc.title = "Annual Report"
        mock_doc_result = MagicMock()
        mock_doc_result.scalar_one_or_none.return_value = mock_doc

        chunk = MagicMock()
        chunk.content = "Content here"
        mock_chunks_result = MagicMock()
        mock_chunks_result.scalars.return_value.all.return_value = [chunk]

        mock_session.execute.side_effect = [mock_doc_result, mock_chunks_result]

        result = await _resolve_file_sources(sources, org_id, mock_session)

        assert result[0]["label"] == "Annual Report"

    @pytest.mark.asyncio
    async def test_inaccessible_document_skipped(self, mock_session, org_id):
        doc_id = str(uuid4())
        sources = [AgentSource(type="file", value=doc_id)]

        mock_doc_result = MagicMock()
        mock_doc_result.scalar_one_or_none.return_value = None  # Document not found

        mock_session.execute.return_value = mock_doc_result

        result = await _resolve_file_sources(sources, org_id, mock_session)

        assert result == []  # Skipped silently

    @pytest.mark.asyncio
    async def test_document_with_no_chunks_skipped(self, mock_session, org_id):
        doc_id = str(uuid4())
        sources = [AgentSource(type="file", value=doc_id)]

        mock_doc = MagicMock()
        mock_doc.title = "Empty Doc"
        mock_doc_result = MagicMock()
        mock_doc_result.scalar_one_or_none.return_value = mock_doc

        mock_chunks_result = MagicMock()
        mock_chunks_result.scalars.return_value.all.return_value = []  # No chunks

        mock_session.execute.side_effect = [mock_doc_result, mock_chunks_result]

        result = await _resolve_file_sources(sources, org_id, mock_session)

        assert result == []  # Skipped when no chunks

    @pytest.mark.asyncio
    async def test_db_error_on_file_source_skips_gracefully(self, mock_session, org_id):
        doc_id = str(uuid4())
        sources = [AgentSource(type="file", value=doc_id)]

        mock_session.execute.side_effect = Exception("DB connection lost")

        result = await _resolve_file_sources(sources, org_id, mock_session)

        assert result == []  # Error handled gracefully, source skipped

    @pytest.mark.asyncio
    async def test_file_text_capped_at_100k_chars(self, mock_session, org_id):
        doc_id = str(uuid4())
        sources = [AgentSource(type="file", value=doc_id)]

        mock_doc = MagicMock()
        mock_doc.title = "Huge Doc"
        mock_doc_result = MagicMock()
        mock_doc_result.scalar_one_or_none.return_value = mock_doc

        # Single chunk with 150K chars
        chunk = MagicMock()
        chunk.content = "x" * 150_000
        mock_chunks_result = MagicMock()
        mock_chunks_result.scalars.return_value.all.return_value = [chunk]

        mock_session.execute.side_effect = [mock_doc_result, mock_chunks_result]

        result = await _resolve_file_sources(sources, org_id, mock_session)

        assert len(result[0]["value"]) == 100_000  # Capped at safety limit

    @pytest.mark.asyncio
    async def test_mixed_sources_resolved_correctly(self, mock_session, org_id):
        doc_id = str(uuid4())
        sources = [
            AgentSource(type="web_url", value="https://example.com"),
            AgentSource(type="file", value=doc_id, label="doc.pdf"),
        ]

        mock_doc = MagicMock()
        mock_doc.title = "Doc"
        mock_doc_result = MagicMock()
        mock_doc_result.scalar_one_or_none.return_value = mock_doc

        chunk = MagicMock()
        chunk.content = "Doc content"
        mock_chunks_result = MagicMock()
        mock_chunks_result.scalars.return_value.all.return_value = [chunk]

        mock_session.execute.side_effect = [mock_doc_result, mock_chunks_result]

        result = await _resolve_file_sources(sources, org_id, mock_session)

        assert len(result) == 2
        assert result[0]["type"] == "web_url"
        assert result[1]["type"] == "file"
        assert result[1]["value"] == "Doc content"

    @pytest.mark.asyncio
    async def test_chunks_with_none_content_filtered_out(self, mock_session, org_id):
        doc_id = str(uuid4())
        sources = [AgentSource(type="file", value=doc_id)]

        mock_doc = MagicMock()
        mock_doc.title = "Doc with nulls"
        mock_doc_result = MagicMock()
        mock_doc_result.scalar_one_or_none.return_value = mock_doc

        chunk1 = MagicMock()
        chunk1.content = "Real content"
        chunk2 = MagicMock()
        chunk2.content = None  # Null content chunk
        mock_chunks_result = MagicMock()
        mock_chunks_result.scalars.return_value.all.return_value = [chunk1, chunk2]

        mock_session.execute.side_effect = [mock_doc_result, mock_chunks_result]

        result = await _resolve_file_sources(sources, org_id, mock_session)

        assert result[0]["value"] == "Real content"  # Only non-null chunks included


# ─── AgentServiceError passthrough tests ───


class TestAgentClientDependency:
    """Test that _get_agent_client raises 503 when AGENT_SERVICE_URL is not set."""

    def test_raises_503_when_url_not_configured(self):
        from app.features.agents.user_agents.router import _get_agent_client
        from fastapi import HTTPException
        import app.features.agents.user_agents.router as router_module

        # get_settings is a local import inside _get_agent_client — patch at source
        with patch("app.platform.config.settings.get_settings") as mock_settings_fn:
            mock_settings = MagicMock()
            mock_settings.agent_service_url = ""
            mock_settings_fn.return_value = mock_settings

            router_module._agent_client = None  # Reset cached singleton

            with pytest.raises(HTTPException) as exc_info:
                _get_agent_client()
            assert exc_info.value.status_code == 503

    def test_returns_client_when_url_is_set(self):
        from app.features.agents.user_agents.router import _get_agent_client
        from app.features.agents.user_agents.remote_client import RemoteAgentClient
        import app.features.agents.user_agents.router as router_module

        with patch("app.platform.config.settings.get_settings") as mock_settings_fn:
            mock_settings = MagicMock()
            mock_settings.agent_service_url = "http://agent-service:8000"
            mock_settings.agent_service_timeout = 300.0
            mock_settings_fn.return_value = mock_settings

            router_module._agent_client = None  # Reset

            result = _get_agent_client()
            assert isinstance(result, RemoteAgentClient)

            # Cleanup
            router_module._agent_client = None
