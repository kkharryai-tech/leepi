"""TDD tests for _run_kg_sync — task-local SQLAlchemy engine fix.

RED phase: these tests define the expected behavior of the fixed _run_kg_sync().
The function must create a task-local async engine with NullPool (not use the
module-level engine) to avoid the Celery event loop binding issue.
"""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4


@pytest.fixture
def doc_id():
    return str(uuid4())


@pytest.fixture
def org_id():
    return str(uuid4())


@pytest.fixture
def enrichment_metadata():
    return [
        {"chunk_id": "c1", "entities_person": ["Alice"], "entities_org": ["Acme"]},
        {"chunk_id": "c2", "entities_person": ["Bob"]},
    ]


@pytest.fixture
def mock_kg_service():
    service = AsyncMock()
    service.incremental_update = AsyncMock(
        return_value={"entities_created": 3, "edges_created": 2}
    )
    return service


@pytest.fixture
def mock_build_kg_service(mock_kg_service):
    """Mock the build_kg_service function loaded via _load_module_direct."""
    build_fn = AsyncMock(return_value=mock_kg_service)
    return build_fn


@pytest.fixture
def mock_engine():
    """Mock async engine with dispose."""
    engine = AsyncMock()
    engine.dispose = AsyncMock()
    return engine


@pytest.fixture
def mock_session_ctx():
    """Mock async session context manager."""
    session = AsyncMock()
    ctx = AsyncMock()
    ctx.__aenter__ = AsyncMock(return_value=session)
    ctx.__aexit__ = AsyncMock(return_value=False)
    return ctx, session


@pytest.fixture
def kg_sync_patches(mock_engine, mock_session_ctx, mock_build_kg_service):
    """Common patches for _run_kg_sync tests."""
    ctx, session = mock_session_ctx
    factory = MagicMock(return_value=ctx)

    kg_mod = MagicMock()
    kg_mod.build_kg_service = mock_build_kg_service

    return {
        "engine": mock_engine,
        "factory": factory,
        "session": session,
        "kg_mod": kg_mod,
        "patches": {
            "app.platform.queue.enrichment_tasks.create_async_engine": mock_engine,
            "app.platform.queue.enrichment_tasks.async_sessionmaker": factory,
            "app.platform.queue.enrichment_tasks._load_module_direct": kg_mod,
            "app.platform.queue.enrichment_tasks._get_db_url": "postgres://user:pass@host/db",
        },
    }


class TestRunKgSync:
    """Tests for _run_kg_sync() with task-local SQLAlchemy engine."""

    @pytest.mark.asyncio
    async def test_happy_path_calls_incremental_update(
        self, enrichment_metadata, org_id, doc_id, mock_kg_service,
        mock_engine, mock_session_ctx, mock_build_kg_service,
    ):
        """incremental_update() called with correct args, session committed."""
        ctx, session = mock_session_ctx
        factory = MagicMock(return_value=ctx)
        kg_mod = MagicMock()
        kg_mod.build_kg_service = mock_build_kg_service

        with (
            patch("app.platform.queue.enrichment_tasks.create_async_engine", return_value=mock_engine),
            patch("app.platform.queue.enrichment_tasks.async_sessionmaker", return_value=factory),
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=kg_mod),
            patch("app.platform.queue.enrichment_tasks._get_db_url", return_value="postgres://user:pass@host/db"),
        ):
            from app.platform.queue.enrichment_tasks import _run_kg_sync

            await _run_kg_sync(enrichment_metadata, org_id, doc_id)

        mock_kg_service.incremental_update.assert_awaited_once_with(
            enrichment_metadata=enrichment_metadata,
            document_id=doc_id,
            org_id=org_id,
        )
        session.commit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_creates_engine_with_nullpool(
        self, enrichment_metadata, org_id, doc_id,
        mock_engine, mock_session_ctx, mock_build_kg_service,
    ):
        """Engine created with NullPool to avoid event loop binding."""
        ctx, _ = mock_session_ctx
        factory = MagicMock(return_value=ctx)
        kg_mod = MagicMock()
        kg_mod.build_kg_service = mock_build_kg_service

        with (
            patch("app.platform.queue.enrichment_tasks.create_async_engine", return_value=mock_engine) as mock_create,
            patch("app.platform.queue.enrichment_tasks.async_sessionmaker", return_value=factory),
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=kg_mod),
            patch("app.platform.queue.enrichment_tasks._get_db_url", return_value="postgres://user:pass@host/db"),
        ):
            from app.platform.queue.enrichment_tasks import _run_kg_sync

            await _run_kg_sync(enrichment_metadata, org_id, doc_id)

        from sqlalchemy.pool import NullPool

        mock_create.assert_called_once()
        _, kwargs = mock_create.call_args
        assert kwargs["poolclass"] is NullPool

    @pytest.mark.asyncio
    async def test_converts_db_url_to_asyncpg_scheme(
        self, enrichment_metadata, org_id, doc_id,
        mock_engine, mock_session_ctx, mock_build_kg_service,
    ):
        """postgres:// URL is converted to postgresql+asyncpg:// for SQLAlchemy."""
        ctx, _ = mock_session_ctx
        factory = MagicMock(return_value=ctx)
        kg_mod = MagicMock()
        kg_mod.build_kg_service = mock_build_kg_service

        with (
            patch("app.platform.queue.enrichment_tasks.create_async_engine", return_value=mock_engine) as mock_create,
            patch("app.platform.queue.enrichment_tasks.async_sessionmaker", return_value=factory),
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=kg_mod),
            patch("app.platform.queue.enrichment_tasks._get_db_url", return_value="postgres://user:pass@host/db"),
        ):
            from app.platform.queue.enrichment_tasks import _run_kg_sync

            await _run_kg_sync(enrichment_metadata, org_id, doc_id)

        args, _ = mock_create.call_args
        assert args[0] == "postgresql+asyncpg://user:pass@host/db"

    @pytest.mark.asyncio
    async def test_engine_disposed_in_finally(
        self, enrichment_metadata, org_id, doc_id, mock_engine, mock_session_ctx,
    ):
        """engine.dispose() called even when incremental_update raises."""
        ctx, _ = mock_session_ctx
        factory = MagicMock(return_value=ctx)

        failing_service = AsyncMock()
        failing_service.incremental_update = AsyncMock(
            side_effect=RuntimeError("DB error")
        )
        mock_build = AsyncMock(return_value=failing_service)
        kg_mod = MagicMock()
        kg_mod.build_kg_service = mock_build

        with (
            patch("app.platform.queue.enrichment_tasks.create_async_engine", return_value=mock_engine),
            patch("app.platform.queue.enrichment_tasks.async_sessionmaker", return_value=factory),
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=kg_mod),
            patch("app.platform.queue.enrichment_tasks._get_db_url", return_value="postgres://user:pass@host/db"),
        ):
            from app.platform.queue.enrichment_tasks import _run_kg_sync

            await _run_kg_sync(enrichment_metadata, org_id, doc_id)
            # Should NOT raise — _run_kg_sync catches exceptions

        mock_engine.dispose.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_timeout_logs_error_does_not_raise(
        self, enrichment_metadata, org_id, doc_id, mock_engine, mock_session_ctx,
    ):
        """asyncio.TimeoutError is caught, logged, and does not propagate."""
        ctx, _ = mock_session_ctx
        factory = MagicMock(return_value=ctx)

        slow_service = AsyncMock()
        slow_service.incremental_update = AsyncMock(
            side_effect=asyncio.TimeoutError()
        )
        mock_build = AsyncMock(return_value=slow_service)
        kg_mod = MagicMock()
        kg_mod.build_kg_service = mock_build

        with (
            patch("app.platform.queue.enrichment_tasks.create_async_engine", return_value=mock_engine),
            patch("app.platform.queue.enrichment_tasks.async_sessionmaker", return_value=factory),
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=kg_mod),
            patch("app.platform.queue.enrichment_tasks._get_db_url", return_value="postgres://user:pass@host/db"),
            patch("app.platform.queue.enrichment_tasks.logger") as mock_logger,
        ):
            from app.platform.queue.enrichment_tasks import _run_kg_sync

            await _run_kg_sync(enrichment_metadata, org_id, doc_id, timeout=0.001)
            # Must not raise

        mock_logger.error.assert_called_once()
        assert "kg_sync_timeout" in mock_logger.error.call_args[0][0]

    @pytest.mark.asyncio
    async def test_exception_logs_error_does_not_raise(
        self, enrichment_metadata, org_id, doc_id, mock_engine, mock_session_ctx,
    ):
        """Generic exceptions are caught, logged, and do not propagate."""
        ctx, _ = mock_session_ctx
        factory = MagicMock(return_value=ctx)

        failing_service = AsyncMock()
        failing_service.incremental_update = AsyncMock(
            side_effect=ConnectionError("lost connection")
        )
        mock_build = AsyncMock(return_value=failing_service)
        kg_mod = MagicMock()
        kg_mod.build_kg_service = mock_build

        with (
            patch("app.platform.queue.enrichment_tasks.create_async_engine", return_value=mock_engine),
            patch("app.platform.queue.enrichment_tasks.async_sessionmaker", return_value=factory),
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=kg_mod),
            patch("app.platform.queue.enrichment_tasks._get_db_url", return_value="postgres://user:pass@host/db"),
            patch("app.platform.queue.enrichment_tasks.logger") as mock_logger,
        ):
            from app.platform.queue.enrichment_tasks import _run_kg_sync

            await _run_kg_sync(enrichment_metadata, org_id, doc_id)
            # Must not raise

        mock_logger.error.assert_called_once()
        assert "kg_sync_failed" in mock_logger.error.call_args[0][0]

    @pytest.mark.asyncio
    async def test_does_not_use_get_async_db_context(
        self, enrichment_metadata, org_id, doc_id,
        mock_engine, mock_session_ctx, mock_build_kg_service,
    ):
        """Must NOT use get_async_db_context (module-level engine = wrong loop)."""
        ctx, _ = mock_session_ctx
        factory = MagicMock(return_value=ctx)
        kg_mod = MagicMock()
        kg_mod.build_kg_service = mock_build_kg_service

        with (
            patch("app.platform.queue.enrichment_tasks.create_async_engine", return_value=mock_engine),
            patch("app.platform.queue.enrichment_tasks.async_sessionmaker", return_value=factory),
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=kg_mod),
            patch("app.platform.queue.enrichment_tasks._get_db_url", return_value="postgres://user:pass@host/db"),
        ):
            from app.platform.queue.enrichment_tasks import _run_kg_sync

            await _run_kg_sync(enrichment_metadata, org_id, doc_id)

        # Verify source code does NOT contain get_async_db_context
        import inspect
        from app.platform.queue.enrichment_tasks import _run_kg_sync as fn

        source = inspect.getsource(fn)
        assert "get_async_db_context" not in source, (
            "_run_kg_sync must NOT use get_async_db_context "
            "(module-level engine bound to wrong event loop)"
        )


class TestKGTimeoutSettings:
    """Verify KG timeout uses Pydantic settings, not getattr fallback."""

    def test_kg_inline_timeout_default_is_120(self):
        """KG_INLINE_TIMEOUT_SECONDS should default to 120, not 30."""
        from app.platform.config.settings import Settings

        s = Settings()
        assert s.KG_INLINE_TIMEOUT_SECONDS == 120

    def test_enrichment_task_uses_settings_field_not_getattr(self):
        """enrichment code must use settings.KG_INLINE_TIMEOUT_SECONDS directly."""
        import inspect
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        source = inspect.getsource(_enrich_document_async)
        assert 'getattr(settings, "KG_INLINE_TIMEOUT_SECONDS"' not in source, (
            "Must use settings.KG_INLINE_TIMEOUT_SECONDS directly, "
            "not getattr with 30s fallback"
        )
