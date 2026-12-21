"""
Tests for queue module.
"""

import pytest
from unittest.mock import MagicMock, patch


class TestTaskResult:
    """Tests for TaskResult class."""

    def test_result_creation(self):
        """Test creating a task result."""
        from app.platform.queue.protocol import TaskResult, TaskStatus

        result = TaskResult(
            task_id="task-123",
            status=TaskStatus.SUCCESS,
            result={"key": "value"},
        )

        assert result.task_id == "task-123"
        assert result.status == TaskStatus.SUCCESS
        assert result.result == {"key": "value"}

    def test_is_complete(self):
        """Test is_complete property."""
        from app.platform.queue.protocol import TaskResult, TaskStatus

        pending = TaskResult(task_id="1", status=TaskStatus.PENDING)
        completed = TaskResult(task_id="2", status=TaskStatus.SUCCESS)
        failed = TaskResult(task_id="3", status=TaskStatus.FAILURE)
        revoked = TaskResult(task_id="4", status=TaskStatus.REVOKED)

        assert pending.is_complete is False
        assert completed.is_complete is True
        assert failed.is_complete is True
        assert revoked.is_complete is True

    def test_is_success(self):
        """Test is_success property."""
        from app.platform.queue.protocol import TaskResult, TaskStatus

        completed = TaskResult(task_id="1", status=TaskStatus.SUCCESS)
        failed = TaskResult(task_id="2", status=TaskStatus.FAILURE)

        assert completed.is_success is True
        assert failed.is_success is False

    def test_is_failure(self):
        """Test is_failure property."""
        from app.platform.queue.protocol import TaskResult, TaskStatus

        completed = TaskResult(task_id="1", status=TaskStatus.SUCCESS)
        failed = TaskResult(task_id="2", status=TaskStatus.FAILURE)

        assert completed.is_failure is False
        assert failed.is_failure is True


class TestTaskStatus:
    """Tests for TaskStatus enum."""

    def test_status_values(self):
        """Test all status values exist."""
        from app.platform.queue.protocol import TaskStatus

        assert TaskStatus.PENDING is not None
        assert TaskStatus.STARTED is not None
        assert TaskStatus.SUCCESS is not None
        assert TaskStatus.FAILURE is not None
        assert TaskStatus.REVOKED is not None


class TestSyncQueue:
    """Tests for SyncQueue."""

    @pytest.fixture
    def queue(self):
        """Create a sync queue instance."""
        from app.platform.queue.sync_queue import SyncQueue

        return SyncQueue()

    def test_register_and_execute_task(self, queue):
        """Test registering and executing a task."""
        def simple_task(x, y):
            return x + y

        # Register the task
        queue.register_task("add", simple_task)

        # Enqueue the task
        task_id = queue.enqueue("add", 1, 2)

        # Get result
        result = queue.get_result(task_id)

        assert result.is_complete is True
        assert result.is_success is True
        assert result.result == 3

    def test_enqueue_with_kwargs(self, queue):
        """Test enqueueing task with keyword arguments."""
        def task_with_kwargs(a, b=10):
            return a + b

        queue.register_task("kwargs_task", task_with_kwargs)
        task_id = queue.enqueue_with_options(
            task_name="kwargs_task",
            args=(5,),
            kwargs={"b": 20},
        )

        result = queue.get_result(task_id)
        assert result.result == 25

    def test_enqueue_failing_task(self, queue):
        """Test enqueueing a failing task."""
        def failing_task():
            raise ValueError("Task failed!")

        queue.register_task("failing", failing_task)
        task_id = queue.enqueue_with_options(
            task_name="failing",
            retry=False,
        )

        result = queue.get_result(task_id)

        assert result.is_complete is True
        assert result.is_success is False
        assert "Task failed!" in result.error

    def test_get_result_nonexistent(self, queue):
        """Test getting result for nonexistent task."""
        from app.platform.queue.protocol import TaskStatus

        result = queue.get_result("nonexistent-task-id")

        assert result.status == TaskStatus.PENDING

    def test_revoke_task(self, queue):
        """Test revoking a task."""
        from app.platform.queue.protocol import TaskStatus

        def simple_task():
            return "done"

        queue.register_task("simple", simple_task)
        task_id = queue.enqueue("simple")

        # Task is already done for sync queue
        revoked = queue.revoke(task_id)

        assert revoked is True
        result = queue.get_result(task_id)
        assert result.status == TaskStatus.REVOKED

    def test_revoke_nonexistent(self, queue):
        """Test revoking nonexistent task."""
        revoked = queue.revoke("nonexistent")
        assert revoked is False

    def test_get_registered_tasks(self, queue):
        """Test getting registered tasks."""
        def task1():
            pass

        def task2():
            pass

        queue.register_task("task1", task1)
        queue.register_task("task2", task2)

        tasks = queue.get_registered_tasks()
        assert "task1" in tasks
        assert "task2" in tasks

    def test_clear_results(self, queue):
        """Test clearing results."""
        def simple_task():
            return "done"

        queue.register_task("simple", simple_task)
        task_id = queue.enqueue("simple")

        # Verify result exists
        result = queue.get_result(task_id)
        assert result.result == "done"

        # Clear results
        queue.clear_results()

        # Result should no longer exist
        result = queue.get_result(task_id)
        assert result.result is None

    def test_task_with_retries(self, queue):
        """Test task retries on failure."""
        call_count = 0

        def flaky_task():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ValueError("Not yet!")
            return "success"

        queue.register_task("flaky", flaky_task)
        task_id = queue.enqueue_with_options(
            task_name="flaky",
            retry=True,
            max_retries=3,
        )

        result = queue.get_result(task_id)
        assert result.is_success is True
        assert result.result == "success"
        assert result.retries == 2

    def test_pending_count_always_zero(self, queue):
        """Test pending count is always 0 for sync queue."""
        assert queue.get_pending_count() == 0

    def test_purge_returns_zero(self, queue):
        """Test purge returns 0 for sync queue."""
        assert queue.purge() == 0

    def test_unregistered_task_raises_error(self, queue):
        """Test that unregistered task raises ValueError."""
        with pytest.raises(ValueError, match="not registered"):
            queue.enqueue("unregistered_task")


class TestQueueFactory:
    """Tests for queue factory."""

    def test_get_sync_queue(self):
        """Test getting sync queue."""
        from app.platform.queue import get_queue, SyncQueue

        # In development mode, should get sync queue
        with patch(
            "app.platform.queue.get_settings"
        ) as mock_settings:
            mock_settings.return_value = MagicMock(
                queue_enabled=False,
                is_development=True,
            )

            queue = get_queue()

            assert isinstance(queue, SyncQueue)

    def test_get_queue_disabled(self):
        """Test getting queue when disabled."""
        from app.platform.queue import get_queue, SyncQueue

        with patch(
            "app.platform.queue.get_settings"
        ) as mock_settings:
            mock_settings.return_value = MagicMock(
                queue_enabled=False,
            )

            queue = get_queue()

            assert isinstance(queue, SyncQueue)


class TestTaskDecorator:
    """Tests for task decorator."""

    def test_task_decorator(self):
        """Test task decorator applies metadata."""
        from app.platform.queue.protocol import task

        @task(name="my_task", max_retries=5)
        def sample_task():
            return "done"

        assert sample_task._task_name == "my_task"
        assert sample_task._task_options["max_retries"] == 5

    def test_task_decorator_default_name(self):
        """Test task decorator uses function name as default."""
        from app.platform.queue.protocol import task

        @task()
        def another_task():
            return "result"

        assert another_task._task_name == "another_task"
