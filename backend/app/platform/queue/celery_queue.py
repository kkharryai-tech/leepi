"""
Celery task queue implementation.

Production-ready distributed task queue using Celery.
"""

import logging
from typing import Optional, Callable, Dict, Any
from datetime import datetime

from celery import Celery
from celery.result import AsyncResult

from app.platform.queue.protocol import TaskResult, TaskStatus

logger = logging.getLogger(__name__)


class CeleryQueue:
    """
    Celery-based task queue implementation.

    Features:
    - Distributed task execution
    - Result backend
    - Task scheduling
    - Priority queues
    - Retries with backoff
    """

    def __init__(
        self,
        broker_url: str = "redis://localhost:6379/1",
        result_backend: str = "redis://localhost:6379/2",
        app_name: str = "leepi",
    ):
        """
        Initialize Celery queue.

        Args:
            broker_url: Message broker URL
            result_backend: Result backend URL
            app_name: Celery application name
        """
        self.app = Celery(
            app_name,
            broker=broker_url,
            backend=result_backend,
        )

        # Configure Celery
        self.app.conf.update(
            task_serializer="json",
            accept_content=["json"],
            result_serializer="json",
            timezone="UTC",
            enable_utc=True,
            task_track_started=True,
            task_acks_late=True,
            worker_prefetch_multiplier=1,
            result_expires=3600,
        )

        self._tasks: Dict[str, Callable] = {}

    def enqueue(
        self,
        task_name: str,
        *args,
        **kwargs,
    ) -> str:
        """Enqueue a task for async execution."""
        task = self.app.tasks.get(task_name)
        if task is None:
            raise ValueError(f"Task {task_name} not registered")

        result = task.delay(*args, **kwargs)
        logger.debug(f"Enqueued task {task_name} with ID {result.id}")
        return result.id

    def enqueue_with_options(
        self,
        task_name: str,
        args: tuple = (),
        kwargs: Optional[Dict] = None,
        countdown: Optional[int] = None,
        eta: Optional[datetime] = None,
        expires: Optional[int] = None,
        retry: bool = True,
        max_retries: int = 3,
        priority: int = 0,
        queue: Optional[str] = None,
    ) -> str:
        """Enqueue a task with advanced options."""
        task = self.app.tasks.get(task_name)
        if task is None:
            raise ValueError(f"Task {task_name} not registered")

        result = task.apply_async(
            args=args,
            kwargs=kwargs or {},
            countdown=countdown,
            eta=eta,
            expires=expires,
            retry=retry,
            max_retries=max_retries,
            priority=priority,
            queue=queue,
        )
        logger.debug(f"Enqueued task {task_name} with ID {result.id}")
        return result.id

    def get_result(
        self,
        task_id: str,
        timeout: Optional[float] = None,
    ) -> TaskResult:
        """Get the result of a task."""
        result = AsyncResult(task_id, app=self.app)

        # Map Celery status to our status
        status_map = {
            "PENDING": TaskStatus.PENDING,
            "STARTED": TaskStatus.STARTED,
            "SUCCESS": TaskStatus.SUCCESS,
            "FAILURE": TaskStatus.FAILURE,
            "RETRY": TaskStatus.RETRY,
            "REVOKED": TaskStatus.REVOKED,
        }

        if timeout:
            try:
                result.get(timeout=timeout)
            except Exception:
                pass  # Timeout or task error

        return TaskResult(
            task_id=task_id,
            status=status_map.get(result.status, TaskStatus.PENDING),
            result=result.result if result.successful() else None,
            error=str(result.result) if result.failed() else None,
            traceback=result.traceback if result.failed() else None,
            retries=result.retries or 0,
        )

    def revoke(
        self,
        task_id: str,
        terminate: bool = False,
    ) -> bool:
        """Cancel/revoke a pending or running task."""
        try:
            self.app.control.revoke(task_id, terminate=terminate)
            logger.debug(f"Revoked task {task_id}")
            return True
        except Exception as e:
            logger.warning(f"Failed to revoke task {task_id}: {e}")
            return False

    def register_task(
        self,
        name: str,
        func: Callable,
        **options,
    ) -> None:
        """Register a function as a task."""
        task = self.app.task(
            name=name,
            bind=options.get("bind", False),
            max_retries=options.get("max_retries", 3),
            default_retry_delay=options.get("default_retry_delay", 60),
            rate_limit=options.get("rate_limit"),
            time_limit=options.get("time_limit"),
            soft_time_limit=options.get("soft_time_limit"),
            ignore_result=options.get("ignore_result", False),
        )(func)
        self._tasks[name] = task
        logger.debug(f"Registered task {name}")

    def get_pending_count(self, queue: Optional[str] = None) -> int:
        """Get count of pending tasks."""
        try:
            inspect = self.app.control.inspect()
            reserved = inspect.reserved() or {}
            scheduled = inspect.scheduled() or {}

            count = 0
            for tasks in reserved.values():
                count += len(tasks)
            for tasks in scheduled.values():
                count += len(tasks)
            return count
        except Exception as e:
            logger.warning(f"Failed to get pending count: {e}")
            return 0

    def purge(self, queue: Optional[str] = None) -> int:
        """Remove all pending tasks from queue."""
        try:
            count = self.app.control.purge()
            logger.debug(f"Purged {count} tasks")
            return count
        except Exception as e:
            logger.warning(f"Failed to purge queue: {e}")
            return 0

    def get_celery_app(self) -> Celery:
        """Get the underlying Celery application."""
        return self.app
