"""Task queue module for Leepi.ai."""

from app.platform.queue.protocol import ITaskQueue, TaskResult, TaskStatus
from app.platform.queue.sync_queue import SyncQueue

from app.platform.config import get_settings

# Lazy import for CeleryQueue to handle missing celery dependency
CeleryQueue = None


def _get_celery_queue():
    """Lazy import CeleryQueue."""
    global CeleryQueue
    if CeleryQueue is None:
        try:
            from app.platform.queue.celery_queue import CeleryQueue as _CeleryQueue
            CeleryQueue = _CeleryQueue
        except ImportError:
            CeleryQueue = None
    return CeleryQueue


def get_queue() -> ITaskQueue:
    """
    Factory function to get the appropriate queue implementation.

    Returns CeleryQueue in production, SyncQueue in development
    or when queue is disabled.
    """
    settings = get_settings()

    if not settings.queue_enabled:
        return SyncQueue()

    if settings.is_development:
        return SyncQueue()

    celery_queue_cls = _get_celery_queue()
    if celery_queue_cls is None:
        # Fallback to sync queue if celery not installed
        return SyncQueue()

    return celery_queue_cls(
        broker_url=settings.celery_broker_url,
        result_backend=settings.celery_result_backend,
    )


__all__ = [
    "ITaskQueue",
    "TaskResult",
    "TaskStatus",
    "SyncQueue",
    "get_queue",
]
