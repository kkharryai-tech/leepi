"""
Task queue protocol definition.

Defines the interface for task queue implementations.
"""

from enum import Enum
from typing import Protocol, Optional, Any, Callable, Dict
from dataclasses import dataclass, field
from datetime import datetime


class TaskStatus(str, Enum):
    """Status of a queued task."""
    PENDING = "pending"
    STARTED = "started"
    SUCCESS = "success"
    FAILURE = "failure"
    RETRY = "retry"
    REVOKED = "revoked"


@dataclass
class TaskResult:
    """Result of a task execution."""
    task_id: str
    status: TaskStatus
    result: Optional[Any] = None
    error: Optional[str] = None
    traceback: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    retries: int = 0

    @property
    def is_complete(self) -> bool:
        """Check if task has finished (success or failure)."""
        return self.status in (TaskStatus.SUCCESS, TaskStatus.FAILURE, TaskStatus.REVOKED)

    @property
    def is_success(self) -> bool:
        """Check if task completed successfully."""
        return self.status == TaskStatus.SUCCESS

    @property
    def is_failure(self) -> bool:
        """Check if task failed."""
        return self.status == TaskStatus.FAILURE


class ITaskQueue(Protocol):
    """
    Interface for task queue implementations.

    All task queue implementations must implement these methods.
    """

    def enqueue(
        self,
        task_name: str,
        *args,
        **kwargs,
    ) -> str:
        """
        Enqueue a task for async execution.

        Args:
            task_name: Name of the registered task
            *args: Positional arguments for the task
            **kwargs: Keyword arguments for the task

        Returns:
            Task ID for tracking
        """
        ...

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
        """
        Enqueue a task with advanced options.

        Args:
            task_name: Name of the registered task
            args: Positional arguments tuple
            kwargs: Keyword arguments dict
            countdown: Delay in seconds before execution
            eta: Specific time to execute
            expires: Task expiration in seconds
            retry: Whether to retry on failure
            max_retries: Maximum retry attempts
            priority: Task priority (higher = more important)
            queue: Specific queue name

        Returns:
            Task ID for tracking
        """
        ...

    def get_result(
        self,
        task_id: str,
        timeout: Optional[float] = None,
    ) -> TaskResult:
        """
        Get the result of a task.

        Args:
            task_id: The task ID returned by enqueue
            timeout: Optional timeout in seconds to wait

        Returns:
            TaskResult with status and result/error
        """
        ...

    def revoke(
        self,
        task_id: str,
        terminate: bool = False,
    ) -> bool:
        """
        Cancel/revoke a pending or running task.

        Args:
            task_id: The task ID to revoke
            terminate: Whether to terminate if running

        Returns:
            True if revocation was requested
        """
        ...

    def register_task(
        self,
        name: str,
        func: Callable,
        **options,
    ) -> None:
        """
        Register a function as a task.

        Args:
            name: Task name for enqueue calls
            func: The function to execute
            **options: Additional task options
        """
        ...

    def get_pending_count(self, queue: Optional[str] = None) -> int:
        """
        Get count of pending tasks.

        Args:
            queue: Specific queue name (None for all)

        Returns:
            Number of pending tasks
        """
        ...

    def purge(self, queue: Optional[str] = None) -> int:
        """
        Remove all pending tasks from queue.

        Args:
            queue: Specific queue name (None for default)

        Returns:
            Number of tasks purged
        """
        ...


def task(
    name: Optional[str] = None,
    bind: bool = False,
    max_retries: int = 3,
    default_retry_delay: int = 60,
    rate_limit: Optional[str] = None,
    time_limit: Optional[int] = None,
    soft_time_limit: Optional[int] = None,
    ignore_result: bool = False,
    queue: Optional[str] = None,
):
    """
    Decorator to mark a function as a task.

    This is a placeholder decorator that will be replaced by the
    actual task queue implementation (Celery or sync).

    Usage:
        @task(name="process_document", max_retries=5)
        def process_document(document_id: str):
            ...
    """
    def decorator(func: Callable) -> Callable:
        # Store task metadata on the function
        func._task_name = name or func.__name__  # type: ignore[attr-defined]
        func._task_options = {  # type: ignore[attr-defined]
            "bind": bind,
            "max_retries": max_retries,
            "default_retry_delay": default_retry_delay,
            "rate_limit": rate_limit,
            "time_limit": time_limit,
            "soft_time_limit": soft_time_limit,
            "ignore_result": ignore_result,
            "queue": queue,
        }
        return func
    return decorator
