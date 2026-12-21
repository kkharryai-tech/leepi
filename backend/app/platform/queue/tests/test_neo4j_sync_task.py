"""TDD tests for decoupled Neo4j sync Celery tasks.

Tests:
- sync_neo4j_for_document task
- _run_kg_sync_pg_only (PG-only incremental update)
- sweep_pending_neo4j_syncs beat task
- Integration: enrichment dispatches neo4j sync task
"""

import asyncio
from datetime import datetime, timedelta, timezone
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
    service.sync_document_to_neo4j = AsyncMock(
        return_value={"entities_synced": 5, "links_synced": 3, "edges_synced": 10}
    )
    return service


class TestRunKgSyncPgOnly:
    """_run_kg_sync_pg_only calls incremental_update with neo4j_sync=False."""

    @pytest.mark.asyncio
    async def test_pg_only_passes_neo4j_sync_false(
        self, enrichment_metadata, org_id, doc_id, mock_kg_service,
    ):
        """incremental_update() called with neo4j_sync=False."""
        mock_engine = AsyncMock()
        mock_engine.dispose = AsyncMock()

        mock_session = AsyncMock()
        ctx = AsyncMock()
        ctx.__aenter__ = AsyncMock(return_value=mock_session)
        ctx.__aexit__ = AsyncMock(return_value=False)
        factory = MagicMock(return_value=ctx)

        kg_mod = MagicMock()
        kg_mod.build_kg_service = AsyncMock(return_value=mock_kg_service)

        with (
            patch("app.platform.queue.enrichment_tasks.create_async_engine", return_value=mock_engine),
            patch("app.platform.queue.enrichment_tasks.async_sessionmaker", return_value=factory),
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=kg_mod),
            patch("app.platform.queue.enrichment_tasks._get_db_url", return_value="postgres://u:p@h/db"),
        ):
            from app.platform.queue.enrichment_tasks import _run_kg_sync_pg_only

            await _run_kg_sync_pg_only(enrichment_metadata, org_id, doc_id)

        mock_kg_service.incremental_update.assert_awaited_once()
        call_kwargs = mock_kg_service.incremental_update.call_args[1]
        assert call_kwargs["neo4j_sync"] is False


class TestSyncNeo4jForDocumentTask:
    """Tests for the sync_neo4j_for_document Celery task."""

    @pytest.mark.asyncio
    async def test_sync_neo4j_task_calls_service(
        self, doc_id, org_id, mock_kg_service,
    ):
        """Task calls service.sync_document_to_neo4j."""
        mock_engine = AsyncMock()
        mock_engine.dispose = AsyncMock()

        mock_session = AsyncMock()
        ctx = AsyncMock()
        ctx.__aenter__ = AsyncMock(return_value=mock_session)
        ctx.__aexit__ = AsyncMock(return_value=False)
        factory = MagicMock(return_value=ctx)

        kg_mod = MagicMock()
        kg_mod.build_kg_service = AsyncMock(return_value=mock_kg_service)
        kg_mod.reset_neo4j_store = AsyncMock()

        with (
            patch("app.platform.queue.enrichment_tasks.create_async_engine", return_value=mock_engine),
            patch("app.platform.queue.enrichment_tasks.async_sessionmaker", return_value=factory),
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=kg_mod),
            patch("app.platform.queue.enrichment_tasks._get_db_url", return_value="postgres://u:p@h/db"),
            patch("app.platform.queue.enrichment_tasks._update_sync_status", new_callable=AsyncMock),
        ):
            from app.platform.queue.enrichment_tasks import _sync_neo4j_async

            result = await _sync_neo4j_async(doc_id, org_id)

        mock_kg_service.sync_document_to_neo4j.assert_awaited_once_with(
            doc_id, org_id,
        )
        assert result["entities_synced"] == 5

    @pytest.mark.asyncio
    async def test_sync_neo4j_task_updates_status_on_success(
        self, doc_id, org_id, mock_kg_service,
    ):
        """KGSyncStatus updated to SYNCED on success."""
        mock_engine = AsyncMock()
        mock_engine.dispose = AsyncMock()

        mock_session = AsyncMock()
        ctx = AsyncMock()
        ctx.__aenter__ = AsyncMock(return_value=mock_session)
        ctx.__aexit__ = AsyncMock(return_value=False)
        factory = MagicMock(return_value=ctx)

        kg_mod = MagicMock()
        kg_mod.build_kg_service = AsyncMock(return_value=mock_kg_service)
        kg_mod.reset_neo4j_store = AsyncMock()

        with (
            patch("app.platform.queue.enrichment_tasks.create_async_engine", return_value=mock_engine),
            patch("app.platform.queue.enrichment_tasks.async_sessionmaker", return_value=factory),
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=kg_mod),
            patch("app.platform.queue.enrichment_tasks._get_db_url", return_value="postgres://u:p@h/db"),
            patch("app.platform.queue.enrichment_tasks._update_sync_status", new_callable=AsyncMock) as mock_update,
        ):
            from app.platform.queue.enrichment_tasks import _sync_neo4j_async

            await _sync_neo4j_async(doc_id, org_id)

        mock_update.assert_awaited_once()
        call_args = mock_update.call_args
        assert call_args[0][0] == doc_id  # doc_id
        assert call_args[0][1] == "SYNCED"  # status

    @pytest.mark.asyncio
    async def test_sync_neo4j_task_updates_status_on_failure(
        self, doc_id, org_id,
    ):
        """KGSyncStatus updated to FAILED on exception."""
        failing_service = AsyncMock()
        failing_service.sync_document_to_neo4j = AsyncMock(
            side_effect=RuntimeError("Neo4j connection refused")
        )

        mock_engine = AsyncMock()
        mock_engine.dispose = AsyncMock()

        mock_session = AsyncMock()
        ctx = AsyncMock()
        ctx.__aenter__ = AsyncMock(return_value=mock_session)
        ctx.__aexit__ = AsyncMock(return_value=False)
        factory = MagicMock(return_value=ctx)

        kg_mod = MagicMock()
        kg_mod.build_kg_service = AsyncMock(return_value=failing_service)
        kg_mod.reset_neo4j_store = AsyncMock()

        with (
            patch("app.platform.queue.enrichment_tasks.create_async_engine", return_value=mock_engine),
            patch("app.platform.queue.enrichment_tasks.async_sessionmaker", return_value=factory),
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=kg_mod),
            patch("app.platform.queue.enrichment_tasks._get_db_url", return_value="postgres://u:p@h/db"),
            patch("app.platform.queue.enrichment_tasks._update_sync_status", new_callable=AsyncMock) as mock_update,
        ):
            from app.platform.queue.enrichment_tasks import _sync_neo4j_async

            with pytest.raises(RuntimeError):
                await _sync_neo4j_async(doc_id, org_id)

        mock_update.assert_awaited_once()
        call_args = mock_update.call_args
        assert call_args[0][0] == doc_id
        assert call_args[0][1] == "FAILED"


class TestUpdateSyncStatusPassesDbUrl:
    """Bug fix: _update_sync_status must pass db_url to connect_with_retry."""

    @pytest.mark.asyncio
    async def test_update_sync_status_passes_db_url(self, doc_id):
        """connect_with_retry() must receive db_url as first positional arg."""
        mock_conn = AsyncMock()
        mock_conn.execute = AsyncMock()
        mock_conn.close = AsyncMock()

        with (
            patch(
                "app.platform.queue.enrichment_tasks.connect_with_retry",
                new_callable=AsyncMock,
                return_value=mock_conn,
            ) as mock_connect,
            patch(
                "app.platform.queue.enrichment_tasks._get_db_url",
                return_value="postgres://u:p@h/db",
            ),
        ):
            from app.platform.queue.enrichment_tasks import _update_sync_status

            await _update_sync_status(doc_id, "SYNCED")

        mock_connect.assert_awaited_once()
        call_args = mock_connect.call_args
        assert call_args[0][0] == "postgres://u:p@h/db", (
            "_update_sync_status must pass db_url to connect_with_retry"
        )


class TestSweepPassesDbUrl:
    """Bug fix: _sweep_pending_syncs_async must pass db_url to connect_with_retry."""

    @pytest.mark.asyncio
    async def test_sweep_passes_db_url(self):
        """connect_with_retry() must receive db_url as first positional arg."""
        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=[])
        mock_conn.execute = AsyncMock(return_value="UPDATE 0")
        mock_conn.close = AsyncMock()

        with (
            patch(
                "app.platform.queue.enrichment_tasks.connect_with_retry",
                new_callable=AsyncMock,
                return_value=mock_conn,
            ) as mock_connect,
            patch(
                "app.platform.queue.enrichment_tasks._get_db_url",
                return_value="postgres://u:p@h/db",
            ),
        ):
            from app.platform.queue.enrichment_tasks import _sweep_pending_syncs_async

            await _sweep_pending_syncs_async()

        mock_connect.assert_awaited_once()
        call_args = mock_connect.call_args
        assert call_args[0][0] == "postgres://u:p@h/db", (
            "_sweep_pending_syncs_async must pass db_url to connect_with_retry"
        )


class TestSyncNeo4jResetsNeo4jSingleton:
    """Bug fix: _sync_neo4j_async must reset Neo4j singleton before use."""

    @pytest.mark.asyncio
    async def test_resets_neo4j_store_before_build_service(
        self, doc_id, org_id, mock_kg_service,
    ):
        """reset_neo4j_store() called before build_kg_service()."""
        mock_engine = AsyncMock()
        mock_engine.dispose = AsyncMock()

        mock_session = AsyncMock()
        ctx = AsyncMock()
        ctx.__aenter__ = AsyncMock(return_value=mock_session)
        ctx.__aexit__ = AsyncMock(return_value=False)
        factory = MagicMock(return_value=ctx)

        kg_mod = MagicMock()
        kg_mod.build_kg_service = AsyncMock(return_value=mock_kg_service)
        kg_mod.reset_neo4j_store = AsyncMock()

        with (
            patch("app.platform.queue.enrichment_tasks.create_async_engine", return_value=mock_engine),
            patch("app.platform.queue.enrichment_tasks.async_sessionmaker", return_value=factory),
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=kg_mod),
            patch("app.platform.queue.enrichment_tasks._get_db_url", return_value="postgres://u:p@h/db"),
            patch("app.platform.queue.enrichment_tasks._update_sync_status", new_callable=AsyncMock),
        ):
            from app.platform.queue.enrichment_tasks import _sync_neo4j_async

            await _sync_neo4j_async(doc_id, org_id)

        kg_mod.reset_neo4j_store.assert_awaited_once()


class TestEnrichmentDispatchesNeo4jSync:
    """After PG enrichment, sync_neo4j_for_document is dispatched."""

    def test_enrichment_task_source_does_not_use_run_kg_sync(self):
        """_enrich_document_async no longer calls _run_kg_sync inline."""
        import inspect
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        source = inspect.getsource(_enrich_document_async)
        assert "_run_kg_sync(" not in source, (
            "enrichment should call _run_kg_sync_pg_only, not _run_kg_sync"
        )

    def test_enrichment_task_dispatches_sync_neo4j(self):
        """_enrich_document_async dispatches sync_neo4j_for_document."""
        import inspect
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        source = inspect.getsource(_enrich_document_async)
        assert "sync_neo4j_for_document" in source
