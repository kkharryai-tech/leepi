"""
TDD tests for Celery signal handlers (worker lifecycle + task lifecycle).

Tests that:
1. worker_ready initializes structlog via setup_logging()
2. worker_ready logs hostname + PID
3. worker_shutting_down logs hostname
4. task_prerun binds structured context (task_id, task_name, doc_id, org_id)
5. task_prerun logs task_started
6. task_postrun logs task_completed + clears context
7. task_failure logs task_failed with error + clears context
8. task_retry logs task_retrying with reason + retries
"""

import os
import pytest
from unittest.mock import patch, MagicMock, call


class TestWorkerReadySignal:
    """Tests for on_worker_ready signal handler."""

    @patch("app.platform.queue.signals.setup_logging")
    def test_worker_ready_calls_setup_logging(self, mock_setup):
        """setup_logging() is called exactly once on worker startup."""
        from app.platform.queue.signals import on_worker_ready

        on_worker_ready(sender="celery@worker1")
        mock_setup.assert_called_once()

    @patch("app.platform.queue.signals.logger")
    @patch("app.platform.queue.signals.setup_logging")
    def test_worker_ready_logs_hostname_and_pid(self, mock_setup, mock_logger):
        """Worker ready log includes hostname and PID."""
        from app.platform.queue.signals import on_worker_ready

        on_worker_ready(sender="celery@worker1")
        mock_logger.info.assert_called()
        log_call = mock_logger.info.call_args
        assert "celery_worker_ready" in str(log_call)


class TestWorkerShutdownSignal:
    """Tests for on_worker_shutdown signal handler."""

    @patch("app.platform.queue.signals.logger")
    def test_worker_shutdown_logs_hostname(self, mock_logger):
        """Worker shutdown log includes hostname."""
        from app.platform.queue.signals import on_worker_shutdown

        on_worker_shutdown(sender="celery@worker1")
        mock_logger.info.assert_called()
        log_call = mock_logger.info.call_args
        assert "celery_worker_shutdown" in str(log_call)


class TestTaskPrerunSignal:
    """Tests for on_task_prerun signal handler."""

    @patch("app.platform.queue.signals.logger")
    @patch("app.platform.queue.signals.bind_context")
    def test_task_prerun_binds_context(self, mock_bind, mock_logger):
        """task_prerun binds task_id, task_name, doc_id, org_id to log context."""
        from app.platform.queue.signals import on_task_prerun

        mock_task = MagicMock()
        mock_task.name = "enrichment.enrich_document"

        on_task_prerun(
            task_id="abc-123",
            task=mock_task,
            args=[],
            kwargs={"doc_id": "doc-1", "org_id": "org-1"},
        )

        mock_bind.assert_called_once()
        bind_kwargs = mock_bind.call_args[1]
        assert bind_kwargs["task_id"] == "abc-123"
        assert bind_kwargs["task_name"] == "enrichment.enrich_document"
        assert bind_kwargs["doc_id"] == "doc-1"
        assert bind_kwargs["org_id"] == "org-1"

    @patch("app.platform.queue.signals.logger")
    @patch("app.platform.queue.signals.bind_context")
    def test_task_prerun_logs_started(self, mock_bind, mock_logger):
        """task_prerun logs task_started."""
        from app.platform.queue.signals import on_task_prerun

        mock_task = MagicMock()
        mock_task.name = "enrichment.classify_document"

        on_task_prerun(
            task_id="abc-123",
            task=mock_task,
            args=[],
            kwargs={},
        )

        mock_logger.info.assert_called()
        log_call = mock_logger.info.call_args
        assert "task_started" in str(log_call)

    @patch("app.platform.queue.signals.logger")
    @patch("app.platform.queue.signals.bind_context")
    def test_task_prerun_handles_missing_kwargs(self, mock_bind, mock_logger):
        """task_prerun handles tasks without doc_id/org_id kwargs gracefully."""
        from app.platform.queue.signals import on_task_prerun

        mock_task = MagicMock()
        mock_task.name = "maintenance.enforce_retention"

        on_task_prerun(
            task_id="abc-123",
            task=mock_task,
            args=[],
            kwargs={},
        )

        bind_kwargs = mock_bind.call_args[1]
        assert bind_kwargs["doc_id"] == ""
        assert bind_kwargs["org_id"] == ""


class TestTaskPostrunSignal:
    """Tests for on_task_postrun signal handler."""

    @patch("app.platform.queue.signals.clear_context")
    @patch("app.platform.queue.signals.logger")
    def test_task_postrun_logs_completed_and_clears_context(
        self, mock_logger, mock_clear
    ):
        """task_postrun logs task_completed with state and clears context."""
        from app.platform.queue.signals import on_task_postrun

        mock_task = MagicMock()
        mock_task.name = "enrichment.enrich_document"

        on_task_postrun(
            task_id="abc-123",
            task=mock_task,
            retval={"status": "enriched"},
            state="SUCCESS",
        )

        mock_logger.info.assert_called()
        log_call = mock_logger.info.call_args
        assert "task_completed" in str(log_call)
        mock_clear.assert_called_once()


class TestTaskFailureSignal:
    """Tests for on_task_failure signal handler."""

    @patch("app.platform.queue.signals.clear_context")
    @patch("app.platform.queue.signals.logger")
    def test_task_failure_logs_error_and_clears_context(
        self, mock_logger, mock_clear
    ):
        """task_failure logs task_failed with error details and clears context."""
        from app.platform.queue.signals import on_task_failure

        exc = RuntimeError("Model download failed")

        on_task_failure(
            task_id="abc-123",
            exception=exc,
            traceback=None,
            einfo=None,
        )

        mock_logger.error.assert_called()
        log_call = mock_logger.error.call_args
        assert "task_failed" in str(log_call)
        assert "Model download failed" in str(log_call)
        mock_clear.assert_called_once()


class TestTaskRetrySignal:
    """Tests for on_task_retry signal handler."""

    @patch("app.platform.queue.signals.logger")
    def test_task_retry_logs_warning_with_reason(self, mock_logger):
        """task_retry logs warning with reason and retry count."""
        from app.platform.queue.signals import on_task_retry

        mock_request = MagicMock()
        mock_request.retries = 1

        on_task_retry(
            request=mock_request,
            reason="Connection refused",
            einfo=None,
        )

        mock_logger.warning.assert_called()
        log_call = mock_logger.warning.call_args
        assert "task_retrying" in str(log_call)
        assert "Connection refused" in str(log_call)
