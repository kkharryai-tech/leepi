"""Tests for Celery maintenance tasks.

TDD: These tests are written FIRST, before the implementation.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


class TestTaskRegistration:
    """Verify tasks are registered with correct names in Celery app."""

    def test_enforce_retention_task_registered(self):
        """enforce_retention task should be discoverable by name."""
        from app.platform.maintenance.tasks import enforce_retention_task

        assert enforce_retention_task.name == "maintenance.enforce_retention"

    def test_purge_and_vacuum_task_registered(self):
        """purge_and_vacuum task should be discoverable by name."""
        from app.platform.maintenance.tasks import purge_and_vacuum_task

        assert purge_and_vacuum_task.name == "maintenance.purge_and_vacuum"


class TestEnforceRetentionTask:
    """Tests for enforce_retention_task Celery task."""

    @patch("app.platform.maintenance.tasks.asyncio")
    def test_calls_async_logic(self, mock_asyncio):
        """Task should call asyncio.run with the async bridge."""
        from app.platform.maintenance.tasks import enforce_retention_task

        mock_asyncio.run.return_value = {"total_soft_deleted": 0, "orgs_processed": 0, "orgs_skipped": 0}

        result = enforce_retention_task()

        mock_asyncio.run.assert_called_once()
        assert result["total_soft_deleted"] == 0

    @pytest.mark.asyncio
    @patch("app.platform.maintenance.tasks.asyncpg")
    @patch("app.platform.maintenance.tasks.get_settings")
    async def test_connects_and_closes(self, mock_settings, mock_asyncpg):
        """Async bridge should connect to DB and close on completion."""
        from app.platform.maintenance.tasks import _enforce_retention_async

        mock_settings.return_value.database_url = "postgresql://test:test@localhost/test"
        mock_conn = AsyncMock()
        mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

        with patch(
            "app.platform.maintenance.retention.enforce_retention",
            new_callable=AsyncMock,
            return_value={"total_soft_deleted": 0, "orgs_processed": 0, "orgs_skipped": 0},
        ) as mock_enforce:
            await _enforce_retention_async()

        mock_asyncpg.connect.assert_awaited_once()
        mock_conn.close.assert_awaited_once()

    @pytest.mark.asyncio
    @patch("app.platform.maintenance.tasks.asyncpg")
    @patch("app.platform.maintenance.tasks.get_settings")
    async def test_closes_conn_on_error(self, mock_settings, mock_asyncpg):
        """Connection should be closed even if retention logic fails."""
        from app.platform.maintenance.tasks import _enforce_retention_async

        mock_settings.return_value.database_url = "postgresql://test:test@localhost/test"
        mock_conn = AsyncMock()
        mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

        with patch(
            "app.platform.maintenance.retention.enforce_retention",
            new_callable=AsyncMock,
            side_effect=RuntimeError("DB error"),
        ):
            with pytest.raises(RuntimeError, match="DB error"):
                await _enforce_retention_async()

        mock_conn.close.assert_awaited_once()

    @pytest.mark.asyncio
    @patch("app.platform.maintenance.tasks.logger")
    @patch("app.platform.maintenance.tasks.asyncpg")
    @patch("app.platform.maintenance.tasks.get_settings")
    async def test_logs_error_on_failure(self, mock_settings, mock_asyncpg, mock_logger):
        """Async bridge should log at ERROR level when retention fails."""
        from app.platform.maintenance.tasks import _enforce_retention_async

        mock_settings.return_value.database_url = "postgresql://test:test@localhost/test"
        mock_conn = AsyncMock()
        mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

        with patch(
            "app.platform.maintenance.retention.enforce_retention",
            new_callable=AsyncMock,
            side_effect=RuntimeError("Connection refused"),
        ):
            with pytest.raises(RuntimeError):
                await _enforce_retention_async()

        mock_logger.error.assert_called_once()
        error_msg = mock_logger.error.call_args[0][0]
        assert "maintenance_retention_failed" in error_msg
        assert "Connection refused" in error_msg


class TestPurgeAndVacuumTask:
    """Tests for purge_and_vacuum_task Celery task."""

    @patch("app.platform.maintenance.tasks.asyncio")
    def test_calls_async_logic(self, mock_asyncio):
        """Task should call asyncio.run with the async bridge."""
        from app.platform.maintenance.tasks import purge_and_vacuum_task

        mock_asyncio.run.return_value = {"docs_purged": 0, "chunks_deleted": 0}

        result = purge_and_vacuum_task()

        mock_asyncio.run.assert_called_once()
        assert result["docs_purged"] == 0

    @pytest.mark.asyncio
    @patch("app.platform.maintenance.tasks.asyncpg")
    @patch("app.platform.maintenance.tasks.get_settings")
    async def test_connects_and_closes(self, mock_settings, mock_asyncpg):
        """Async bridge should connect to DB and close on completion."""
        from app.platform.maintenance.tasks import _purge_and_vacuum_async

        mock_settings.return_value.database_url = "postgresql://test:test@localhost/test"
        mock_conn = AsyncMock()
        mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

        with patch(
            "app.platform.maintenance.purge.purge_deleted_documents",
            new_callable=AsyncMock,
            return_value={"docs_purged": 0, "chunks_deleted": 0},
        ) as mock_purge:
            await _purge_and_vacuum_async()

        mock_asyncpg.connect.assert_awaited_once()
        mock_conn.close.assert_awaited_once()

    @pytest.mark.asyncio
    @patch("app.platform.maintenance.tasks.asyncpg")
    @patch("app.platform.maintenance.tasks.get_settings")
    async def test_passes_vacuum_full(self, mock_settings, mock_asyncpg):
        """Async bridge should pass vacuum_full=True to purge function."""
        from app.platform.maintenance.tasks import _purge_and_vacuum_async

        mock_settings.return_value.database_url = "postgresql://test:test@localhost/test"
        mock_conn = AsyncMock()
        mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

        with patch(
            "app.platform.maintenance.purge.purge_deleted_documents",
            new_callable=AsyncMock,
            return_value={"docs_purged": 0, "chunks_deleted": 0},
        ) as mock_purge:
            await _purge_and_vacuum_async()

        mock_purge.assert_awaited_once_with(
            mock_conn, dry_run=False, vacuum_full=True
        )

    @pytest.mark.asyncio
    @patch("app.platform.maintenance.tasks.logger")
    @patch("app.platform.maintenance.tasks.asyncpg")
    @patch("app.platform.maintenance.tasks.get_settings")
    async def test_logs_error_on_failure(self, mock_settings, mock_asyncpg, mock_logger):
        """Async bridge should log at ERROR level when purge fails."""
        from app.platform.maintenance.tasks import _purge_and_vacuum_async

        mock_settings.return_value.database_url = "postgresql://test:test@localhost/test"
        mock_conn = AsyncMock()
        mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

        with patch(
            "app.platform.maintenance.purge.purge_deleted_documents",
            new_callable=AsyncMock,
            side_effect=ConnectionError("Qdrant unreachable"),
        ):
            with pytest.raises(ConnectionError):
                await _purge_and_vacuum_async()

        mock_logger.error.assert_called_once()
        error_msg = mock_logger.error.call_args[0][0]
        assert "maintenance_purge_failed" in error_msg
        assert "Qdrant unreachable" in error_msg

    @pytest.mark.asyncio
    @patch("app.platform.maintenance.tasks.logger")
    @patch("app.platform.maintenance.tasks.asyncpg")
    @patch("app.platform.maintenance.tasks.get_settings")
    async def test_logs_error_on_db_connect_failure(self, mock_settings, mock_asyncpg, mock_logger):
        """Should log ERROR when DB connection itself fails."""
        from app.platform.maintenance.tasks import _purge_and_vacuum_async

        mock_settings.return_value.database_url = "postgresql://test:test@localhost/test"
        mock_asyncpg.connect = AsyncMock(side_effect=OSError("Connection refused"))

        with pytest.raises(OSError):
            await _purge_and_vacuum_async()

        mock_logger.error.assert_called_once()
        error_msg = mock_logger.error.call_args[0][0]
        assert "maintenance_purge_failed" in error_msg
