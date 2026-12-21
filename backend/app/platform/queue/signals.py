"""Celery signal handlers for worker lifecycle + task lifecycle logging.

Initializes structlog on worker startup and provides structured context
for every task execution. Without this, the Celery worker process has
zero application logging — all logger.info()/error() calls are silently
dropped because setup_logging() is only called in main.py (FastAPI startup).

Signal handlers:
  - worker_ready: Initialize structlog, log hostname + PID
  - worker_shutting_down: Log clean shutdown
  - task_prerun: Bind task context (task_id, task_name, doc_id, org_id)
  - task_postrun: Log completion, clear context
  - task_failure: Log error with exception, clear context
  - task_retry: Log retry with reason and attempt count
"""

import os

from celery.signals import (
    worker_ready,
    worker_shutting_down,
    task_prerun,
    task_postrun,
    task_failure,
    task_retry,
)

from app.platform.logging import setup_logging, get_logger, bind_context, clear_context

logger = get_logger(__name__)


@worker_ready.connect
def on_worker_ready(sender, **kwargs):
    """Initialize logging once per worker process.

    Args:
        sender: Worker hostname string.
    """
    setup_logging()
    logger.info(
        f"celery_worker_ready hostname={sender} pid={os.getpid()}"
    )

    # Initialize Sentry for Celery worker (separate from FastAPI's init)
    from app.platform.config import get_settings
    _settings = get_settings()
    if _settings.sentry_dsn:
        try:
            import sentry_sdk
            from sentry_sdk.integrations.celery import CeleryIntegration
            sentry_sdk.init(
                dsn=_settings.sentry_dsn,
                environment=_settings.environment,
                traces_sample_rate=0.1,
                send_default_pii=False,
                server_name=f"celery-worker-{sender}",
                integrations=[CeleryIntegration()],
            )
            logger.info("sentry_initialized_celery")
        except ImportError:
            logger.warning("sentry_dsn configured but sentry-sdk not installed")


@worker_shutting_down.connect
def on_worker_shutdown(sender, **kwargs):
    """Log clean worker shutdown.

    Args:
        sender: Worker hostname string.
    """
    logger.info(f"celery_worker_shutdown hostname={sender}")


@task_prerun.connect
def on_task_prerun(task_id, task, args, kwargs, **kw):
    """Bind structured context for all logs during this task.

    Args:
        task_id: Celery task UUID.
        task: Task instance with .name attribute.
        args: Positional arguments to the task.
        kwargs: Keyword arguments to the task.
    """
    bind_context(
        task_id=task_id,
        task_name=task.name,
        doc_id=kwargs.get("doc_id", ""),
        org_id=kwargs.get("org_id", ""),
    )
    logger.info("task_started")


@task_postrun.connect
def on_task_postrun(task_id, task, retval, state, **kw):
    """Log task completion with final state.

    Args:
        task_id: Celery task UUID.
        task: Task instance.
        retval: Return value from the task.
        state: Final task state (SUCCESS, FAILURE, etc.).
    """
    logger.info(f"task_completed state={state}")
    clear_context()


@task_failure.connect
def on_task_failure(task_id, exception, traceback, einfo, **kw):
    """Log task failure with exception details.

    Args:
        task_id: Celery task UUID.
        exception: The exception that caused the failure.
        traceback: Traceback string.
        einfo: ExceptionInfo object.
    """
    logger.error(f"task_failed error={exception}")
    clear_context()


@task_retry.connect
def on_task_retry(request, reason, einfo, **kw):
    """Log task retry with reason and attempt count.

    Args:
        request: Task request object with .retries count.
        reason: String reason for the retry.
        einfo: ExceptionInfo object.
    """
    logger.warning(f"task_retrying reason={reason} retries={request.retries}")
