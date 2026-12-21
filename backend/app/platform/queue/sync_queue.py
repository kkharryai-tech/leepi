"""
Synchronous task queue implementation.

Development fallback that executes tasks synchronously.
"""

from __future__ import annotations

import logging
import traceback
from typing import Optional, Callable, Dict, Any
from datetime import datetime
from uuid import uuid4

from app.platform.queue.protocol import TaskResult, TaskStatus

logger = logging.getLogger(__name__)


class SyncQueue:
    """
    Synchronous task queue for development.

    Executes tasks immediately in the same thread.
    Useful for development and testing.
    """

    def __init__(self):
        """Initialize sync queue."""
        self._tasks: Dict[str, Callable] = {}
        self._results: Dict[str, TaskResult] = {}

    def enqueue(
        self,
        task_name: str,
        *args,
        **kwargs,
    ) -> str:
        """Execute a task synchronously."""
        return self.enqueue_with_options(
            task_name=task_name,
            args=args,
            kwargs=kwargs,
        )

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
        """Execute a task synchronously with options."""
        task = self._tasks.get(task_name)
        if task is None:
            raise ValueError(f"Task {task_name} not registered")

        task_id = str(uuid4())
        kwargs = kwargs or {}

        logger.debug(f"Executing task {task_name} synchronously (ID: {task_id})")

        started_at = datetime.utcnow()
        result_value = None
        error = None
        tb = None
        status = TaskStatus.SUCCESS

        retries = 0
        while retries <= max_retries:
            try:
                result_value = task(*args, **kwargs)
                break
            except Exception as e:
                error = str(e)
                tb = traceback.format_exc()
                if retry and retries < max_retries:
                    retries += 1
                    logger.warning(
                        f"Task {task_name} failed, retrying ({retries}/{max_retries})"
                    )
                else:
                    status = TaskStatus.FAILURE
                    break

        completed_at = datetime.utcnow()

        result = TaskResult(
            task_id=task_id,
            status=status,
            result=result_value,
            error=error,
            traceback=tb,
            started_at=started_at,
            completed_at=completed_at,
            retries=retries,
        )

        self._results[task_id] = result
        return task_id

    def get_result(
        self,
        task_id: str,
        timeout: Optional[float] = None,
    ) -> TaskResult:
        """Get the result of a task."""
        result = self._results.get(task_id)
        if result is None:
            return TaskResult(
                task_id=task_id,
                status=TaskStatus.PENDING,
            )
        return result

    def revoke(
        self,
        task_id: str,
        terminate: bool = False,
    ) -> bool:
        """
        Cancel/revoke a task.

        Since tasks are executed synchronously, this only marks
        the result as revoked if it exists.
        """
        if task_id in self._results:
            self._results[task_id].status = TaskStatus.REVOKED
            return True
        return False

    def register_task(
        self,
        name: str,
        func: Callable,
        **options,
    ) -> None:
        """Register a function as a task."""
        self._tasks[name] = func
        logger.debug(f"Registered sync task {name}")

    def get_pending_count(self, queue: Optional[str] = None) -> int:
        """Get count of pending tasks (always 0 for sync queue)."""
        return 0

    def purge(self, queue: Optional[str] = None) -> int:
        """Purge is a no-op for sync queue."""
        return 0

    def clear_results(self) -> None:
        """Clear stored results."""
        self._results.clear()

    def get_registered_tasks(self) -> list[str]:
        """Get list of registered task names."""
        return list(self._tasks.keys())
