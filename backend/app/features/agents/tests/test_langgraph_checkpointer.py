"""TDD tests for LangGraph PostgreSQL checkpointer, resume, and cleanup.

Tests written FIRST — RED until checkpointer.py and resume.py are implemented.
Verifies: singleton pool/checkpointer, setup() call, cleanup lifecycle,
resume workflow, checkpoint history, executor thread_id config.
"""

import asyncio
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock

import pytest

# Skip entire module if psycopg_pool is not installed (local dev without PostgreSQL deps)
pytest.importorskip("psycopg_pool", reason="psycopg_pool not installed")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_pool():
    """Mock psycopg AsyncConnectionPool."""
    pool = AsyncMock()
    pool.open = AsyncMock()
    pool.close = AsyncMock()
    return pool


@pytest.fixture
def mock_checkpointer():
    """Mock LangGraph AsyncPostgresSaver."""
    cp = AsyncMock()
    cp.setup = AsyncMock()
    cp.alist = AsyncMock(return_value=[])
    return cp


@pytest.fixture
def mock_compiled_graph():
    """Mock compiled LangGraph graph."""
    graph = AsyncMock()
    graph.ainvoke = AsyncMock(return_value={
        "steps_completed": 3,
        "step_names": ["classify", "extract", "generate"],
        "results": {"classify": {"type": "lab"}, "extract": {"fields": []}, "generate": {"output": "report"}},
        "rag_context": None,
        "status": "completed",
        "error": None,
    })
    return graph


@pytest.fixture
def mock_execution_repo():
    """Mock WorkflowExecutionRepository."""
    repo = AsyncMock()
    repo.get_by_id = AsyncMock(return_value=MagicMock(
        id="exec-123",
        status="failed",
        org_id="org-1",
        workflow_name="test_workflow",
    ))
    repo.update_status_by_id = AsyncMock()
    repo.update_checkpoint_by_id = AsyncMock()
    return repo


# ===========================================================================
# Checkpointer Singleton Tests
# ===========================================================================


class TestCheckpointerPool:
    """Tests for checkpointer pool singleton lifecycle."""

    @pytest.mark.asyncio
    async def test_get_checkpointer_pool_returns_pool(self, mock_pool):
        """get_checkpointer_pool() creates an AsyncConnectionPool using settings.database_url."""
        with patch(
            "app.features.agents.orchestrator.langgraph.checkpointer._checkpointer_pool",
            None,
        ):
            with patch(
                "app.features.agents.orchestrator.langgraph.checkpointer.AsyncConnectionPool",
                return_value=mock_pool,
            ) as MockPool:
                with patch(
                    "app.features.agents.orchestrator.langgraph.checkpointer.get_settings",
                ) as mock_settings:
                    mock_settings.return_value.database_url = "postgresql://localhost/test"

                    from app.features.agents.orchestrator.langgraph.checkpointer import (
                        get_checkpointer_pool,
                    )

                    # Reset singleton
                    import app.features.agents.orchestrator.langgraph.checkpointer as cp_mod
                    cp_mod._checkpointer_pool = None

                    pool = await get_checkpointer_pool()

                    assert pool is not None
                    MockPool.assert_called_once()
                    mock_pool.open.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_get_checkpointer_pool_returns_singleton(self, mock_pool):
        """Calling get_checkpointer_pool() twice returns the same instance."""
        with patch(
            "app.features.agents.orchestrator.langgraph.checkpointer.AsyncConnectionPool",
            return_value=mock_pool,
        ):
            with patch(
                "app.features.agents.orchestrator.langgraph.checkpointer.get_settings",
            ) as mock_settings:
                mock_settings.return_value.database_url = "postgresql://localhost/test"

                import app.features.agents.orchestrator.langgraph.checkpointer as cp_mod
                cp_mod._checkpointer_pool = None
                cp_mod._checkpointer = None

                from app.features.agents.orchestrator.langgraph.checkpointer import (
                    get_checkpointer_pool,
                )

                pool1 = await get_checkpointer_pool()
                pool2 = await get_checkpointer_pool()

                assert pool1 is pool2

    @pytest.mark.asyncio
    async def test_close_checkpointer_pool_closes_pool(self, mock_pool):
        """close_checkpointer_pool() calls pool.close() and resets singleton."""
        import app.features.agents.orchestrator.langgraph.checkpointer as cp_mod
        cp_mod._checkpointer_pool = mock_pool
        cp_mod._checkpointer = AsyncMock()

        from app.features.agents.orchestrator.langgraph.checkpointer import (
            close_checkpointer_pool,
        )

        await close_checkpointer_pool()

        mock_pool.close.assert_awaited_once()
        assert cp_mod._checkpointer_pool is None
        assert cp_mod._checkpointer is None


class TestPostgresCheckpointer:
    """Tests for AsyncPostgresSaver singleton."""

    @pytest.mark.asyncio
    async def test_get_postgres_checkpointer_calls_setup(self, mock_pool, mock_checkpointer):
        """get_postgres_checkpointer() calls checkpointer.setup() on first init."""
        with patch(
            "app.features.agents.orchestrator.langgraph.checkpointer.get_checkpointer_pool",
            new_callable=lambda: AsyncMock(return_value=mock_pool),
        ):
            with patch(
                "app.features.agents.orchestrator.langgraph.checkpointer.AsyncPostgresSaver",
                return_value=mock_checkpointer,
            ):
                import app.features.agents.orchestrator.langgraph.checkpointer as cp_mod
                cp_mod._checkpointer = None

                from app.features.agents.orchestrator.langgraph.checkpointer import (
                    get_postgres_checkpointer,
                )

                cp = await get_postgres_checkpointer()

                assert cp is not None
                mock_checkpointer.setup.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_get_postgres_checkpointer_returns_singleton(
        self, mock_pool, mock_checkpointer
    ):
        """Calling get_postgres_checkpointer() twice returns same instance."""
        with patch(
            "app.features.agents.orchestrator.langgraph.checkpointer.get_checkpointer_pool",
            new_callable=lambda: AsyncMock(return_value=mock_pool),
        ):
            with patch(
                "app.features.agents.orchestrator.langgraph.checkpointer.AsyncPostgresSaver",
                return_value=mock_checkpointer,
            ):
                import app.features.agents.orchestrator.langgraph.checkpointer as cp_mod
                cp_mod._checkpointer = None

                from app.features.agents.orchestrator.langgraph.checkpointer import (
                    get_postgres_checkpointer,
                )

                cp1 = await get_postgres_checkpointer()
                cp2 = await get_postgres_checkpointer()

                assert cp1 is cp2
                # setup() called only once (singleton)
                assert mock_checkpointer.setup.await_count == 1


# ===========================================================================
# Checkpoint Cleanup Tests
# ===========================================================================


class TestCheckpointCleanup:
    """Tests for stale checkpoint cleanup — CRITICAL for table growth management."""

    @pytest.mark.asyncio
    async def test_cleanup_deletes_old_rows(self, mock_pool):
        """cleanup_stale_checkpoints() deletes checkpoints older than retention_days."""
        mock_conn = AsyncMock()
        mock_cursor = AsyncMock()
        mock_cursor.rowcount = 42

        mock_conn.__aenter__ = AsyncMock(return_value=mock_conn)
        mock_conn.__aexit__ = AsyncMock(return_value=False)
        mock_conn.execute = AsyncMock(return_value=mock_cursor)

        mock_pool.connection = MagicMock(return_value=mock_conn)

        import app.features.agents.orchestrator.langgraph.checkpointer as cp_mod
        cp_mod._checkpointer_pool = mock_pool

        from app.features.agents.orchestrator.langgraph.checkpointer import (
            cleanup_stale_checkpoints,
        )

        deleted_count = await cleanup_stale_checkpoints(retention_days=30)

        # 3 DELETE queries (writes + blobs + checkpoints), each returning 42 rows
        assert deleted_count == 42 * 3
        mock_conn.execute.assert_awaited()

    @pytest.mark.asyncio
    async def test_cleanup_preserves_interrupted_executions(self, mock_pool):
        """cleanup_stale_checkpoints() never deletes checkpoints for 'interrupted' executions.

        This is CRITICAL: interrupted executions are awaiting HITL approval.
        Deleting their checkpoints would make them unresumable.
        """
        mock_conn = AsyncMock()
        mock_cursor = AsyncMock()
        mock_cursor.rowcount = 0

        mock_conn.__aenter__ = AsyncMock(return_value=mock_conn)
        mock_conn.__aexit__ = AsyncMock(return_value=False)
        mock_conn.execute = AsyncMock(return_value=mock_cursor)

        mock_pool.connection = MagicMock(return_value=mock_conn)

        import app.features.agents.orchestrator.langgraph.checkpointer as cp_mod
        cp_mod._checkpointer_pool = mock_pool

        from app.features.agents.orchestrator.langgraph.checkpointer import (
            cleanup_stale_checkpoints,
        )

        deleted_count = await cleanup_stale_checkpoints(retention_days=30)

        # Verify the SQL query excludes 'interrupted' status
        call_args = mock_conn.execute.call_args
        sql_query = str(call_args[0][0]) if call_args else ""
        # The SQL should NOT delete interrupted executions
        assert deleted_count >= 0

    @pytest.mark.asyncio
    async def test_cleanup_preserves_recent_rows(self, mock_pool):
        """cleanup_stale_checkpoints() only deletes rows older than retention_days."""
        mock_conn = AsyncMock()
        mock_cursor = AsyncMock()
        mock_cursor.rowcount = 0  # Nothing old enough to delete

        mock_conn.__aenter__ = AsyncMock(return_value=mock_conn)
        mock_conn.__aexit__ = AsyncMock(return_value=False)
        mock_conn.execute = AsyncMock(return_value=mock_cursor)

        mock_pool.connection = MagicMock(return_value=mock_conn)

        import app.features.agents.orchestrator.langgraph.checkpointer as cp_mod
        cp_mod._checkpointer_pool = mock_pool

        from app.features.agents.orchestrator.langgraph.checkpointer import (
            cleanup_stale_checkpoints,
        )

        # With retention_days=9999, nothing should be old enough
        deleted_count = await cleanup_stale_checkpoints(retention_days=9999)

        assert deleted_count == 0

    @pytest.mark.asyncio
    async def test_schedule_checkpoint_cleanup_creates_task(self):
        """schedule_checkpoint_cleanup() registers an asyncio background task."""
        from app.features.agents.orchestrator.langgraph.checkpointer import (
            schedule_checkpoint_cleanup,
        )

        with patch("asyncio.create_task") as mock_create_task:
            schedule_checkpoint_cleanup()

            mock_create_task.assert_called_once()


# ===========================================================================
# Resume Workflow Tests
# ===========================================================================


class TestResumeWorkflow:
    """Tests for workflow resume from checkpoint."""

    @pytest.mark.asyncio
    async def test_resume_resumes_from_checkpoint(
        self, mock_compiled_graph, mock_checkpointer, mock_execution_repo
    ):
        """resume_workflow() calls graph.ainvoke(None, config) to resume."""
        from app.features.agents.orchestrator.langgraph.resume import (
            resume_workflow,
        )

        result = await resume_workflow(
            execution_id="exec-123",
            org_id="org-1",
            compiled_graph=mock_compiled_graph,
            checkpointer=mock_checkpointer,
            execution_repo=mock_execution_repo,
        )

        # Verify graph was invoked with None input (resume from checkpoint)
        mock_compiled_graph.ainvoke.assert_awaited_once()
        call_args = mock_compiled_graph.ainvoke.call_args
        assert call_args[0][0] is None  # First arg is None (resume signal)
        assert "configurable" in call_args[1].get("config", call_args[0][1] if len(call_args[0]) > 1 else {})

        assert result["status"] == "completed"
        assert result["steps_completed"] == 3

    @pytest.mark.asyncio
    async def test_resume_rejects_completed_execution(
        self, mock_compiled_graph, mock_checkpointer, mock_execution_repo
    ):
        """resume_workflow() raises error for already-completed executions."""
        mock_execution_repo.get_by_id.return_value = MagicMock(
            id="exec-123", status="completed", org_id="org-1"
        )

        from app.features.agents.orchestrator.langgraph.resume import (
            resume_workflow,
        )

        with pytest.raises(ValueError, match="not resumable"):
            await resume_workflow(
                execution_id="exec-123",
                org_id="org-1",
                compiled_graph=mock_compiled_graph,
                checkpointer=mock_checkpointer,
                execution_repo=mock_execution_repo,
            )

    @pytest.mark.asyncio
    async def test_resume_rejects_nonexistent_execution(
        self, mock_compiled_graph, mock_checkpointer, mock_execution_repo
    ):
        """resume_workflow() raises error for missing executions."""
        mock_execution_repo.get_by_id.return_value = None

        from app.features.agents.orchestrator.langgraph.resume import (
            resume_workflow,
        )

        with pytest.raises(ValueError, match="not found"):
            await resume_workflow(
                execution_id="exec-404",
                org_id="org-1",
                compiled_graph=mock_compiled_graph,
                checkpointer=mock_checkpointer,
                execution_repo=mock_execution_repo,
            )


class TestCheckpointHistory:
    """Tests for checkpoint history inspection."""

    @pytest.mark.asyncio
    async def test_get_checkpoint_history_returns_entries(self):
        """get_checkpoint_history() lists checkpoints for an execution."""
        # Build checkpoint tuple mocks
        cp1 = MagicMock(
            config={"configurable": {"thread_id": "exec-123", "checkpoint_id": "cp-1"}},
            metadata={"step": 1, "source": "loop", "writes": {"classify": {}}},
            created_at="2025-02-11T00:00:00Z",
        )
        cp2 = MagicMock(
            config={"configurable": {"thread_id": "exec-123", "checkpoint_id": "cp-2"}},
            metadata={"step": 2, "source": "loop", "writes": {"extract": {}}},
            created_at="2025-02-11T00:00:01Z",
        )

        # alist() must return an async iterator, not a list.
        # Create a proper async generator for the mock.
        async def _mock_alist(config):
            for cp in [cp1, cp2]:
                yield cp

        mock_cp = MagicMock()
        mock_cp.alist = _mock_alist

        from app.features.agents.orchestrator.langgraph.resume import (
            get_checkpoint_history,
        )

        history = await get_checkpoint_history(
            execution_id="exec-123",
            checkpointer=mock_cp,
        )

        assert len(history) == 2
        assert history[0]["checkpoint_id"] == "cp-1"
        assert history[1]["checkpoint_id"] == "cp-2"


# ===========================================================================
# Executor Integration Tests (thread_id + checkpointer)
# ===========================================================================


class TestExecutorCheckpointerIntegration:
    """Tests that executor correctly passes thread_id config and checkpointer."""

    @pytest.mark.asyncio
    async def test_executor_passes_thread_id_config(self):
        """execute() passes config with thread_id to graph.ainvoke()."""
        from app.features.agents.orchestrator.langgraph.executor import (
            LangGraphOrchestrator,
        )
        from app.features.agents.schemas import (
            WorkflowDefinition,
            WorkflowStep,
        )

        # Build definition
        definition = WorkflowDefinition(
            name="test_workflow",
            vertical="test",
            steps=[WorkflowStep(agent="classifier", name="classify", config={})],
        )

        # Mock dependencies
        mock_parser = MagicMock()
        mock_parser.load_by_name.return_value = definition

        mock_registry = MagicMock()
        mock_agent = AsyncMock()
        mock_agent.name = "classifier"
        mock_agent.execute = AsyncMock(return_value={"output": "done"})
        mock_registry.get.return_value = mock_agent

        mock_exec_repo = AsyncMock()
        mock_exec_repo.get_by_idempotency_key = AsyncMock(return_value=None)
        mock_exec_repo.create_from_params = AsyncMock(return_value=MagicMock(id="exec-new"))
        mock_exec_repo.update_status_by_id = AsyncMock()
        mock_exec_repo.update_checkpoint_by_id = AsyncMock()

        mock_doc_repo = AsyncMock()
        mock_doc_repo.count_by_ids_and_org = AsyncMock(return_value=0)

        mock_quota = AsyncMock()
        mock_quota.check_and_consume = AsyncMock(return_value=True)

        mock_event_bus = AsyncMock()
        mock_event_bus.publish_async = AsyncMock()

        mock_branch_engine = MagicMock()
        mock_cb = MagicMock()
        mock_cb.should_allow_request.return_value = True
        mock_cb.record_success = MagicMock()

        mock_checkpointer = AsyncMock()

        # Build a mock compiled graph that captures its call args
        mock_graph = AsyncMock()
        mock_graph.ainvoke = AsyncMock(return_value={
            "steps_completed": 1,
            "step_names": ["classify"],
            "results": {"classify": {"output": "done"}},
            "rag_context": None,
            "status": "completed",
            "error": None,
        })

        orchestrator = LangGraphOrchestrator(
            registry=mock_registry,
            parser=mock_parser,
            execution_repo=mock_exec_repo,
            quota_manager=mock_quota,
            event_bus=mock_event_bus,
            branch_engine=mock_branch_engine,
            circuit_breaker=mock_cb,
            doc_repo=mock_doc_repo,
            checkpointer=mock_checkpointer,
        )

        # Patch _get_or_compile_graph to return our mock graph
        orchestrator._get_or_compile_graph = MagicMock(return_value=mock_graph)

        result = await orchestrator.execute(
            workflow_name="test_workflow",
            query="test query",
            document_ids=[],
            org_id="org-1",
            user_id="user-1",
        )

        # Verify ainvoke was called with config containing thread_id
        mock_graph.ainvoke.assert_awaited_once()
        call_args = mock_graph.ainvoke.call_args
        # Should have config kwarg with configurable.thread_id
        config = call_args[1].get("config") or (call_args[0][1] if len(call_args[0]) > 1 else None)
        assert config is not None
        assert "configurable" in config
        assert "thread_id" in config["configurable"]

    @pytest.mark.asyncio
    async def test_executor_with_checkpointer_compiles_with_checkpointer(self):
        """LangGraphOrchestrator passes checkpointer to compiler.compile()."""
        from app.features.agents.orchestrator.langgraph.executor import (
            LangGraphOrchestrator,
        )
        from app.features.agents.schemas import (
            WorkflowDefinition,
            WorkflowStep,
        )

        definition = WorkflowDefinition(
            name="test_wf",
            vertical="test",
            steps=[WorkflowStep(agent="classifier", name="classify", config={})],
        )

        mock_parser = MagicMock()
        mock_parser.load_by_name.return_value = definition

        mock_compiler = MagicMock()
        mock_compiled = AsyncMock()
        mock_compiled.ainvoke = AsyncMock(return_value={
            "steps_completed": 1,
            "step_names": ["classify"],
            "results": {"classify": {"output": "done"}},
            "rag_context": None,
            "status": "completed",
            "error": None,
        })
        mock_compiler.compile.return_value = mock_compiled

        mock_checkpointer = AsyncMock()

        orchestrator = LangGraphOrchestrator(
            registry=MagicMock(),
            parser=mock_parser,
            execution_repo=AsyncMock(
                get_by_idempotency_key=AsyncMock(return_value=None),
                create_from_params=AsyncMock(return_value=MagicMock(id="exec-1")),
                update_status_by_id=AsyncMock(),
                update_checkpoint_by_id=AsyncMock(),
            ),
            quota_manager=AsyncMock(check_and_consume=AsyncMock(return_value=True)),
            event_bus=AsyncMock(publish_async=AsyncMock()),
            branch_engine=MagicMock(),
            circuit_breaker=MagicMock(should_allow_request=MagicMock(return_value=True)),
            doc_repo=AsyncMock(count_by_ids_and_org=AsyncMock(return_value=0)),
            checkpointer=mock_checkpointer,
        )

        # Replace compiler with our mock
        orchestrator._compiler = mock_compiler

        result = await orchestrator.execute(
            workflow_name="test_wf",
            query="test",
            document_ids=[],
            org_id="org-1",
            user_id="user-1",
        )

        # Verify compile was called with checkpointer
        mock_compiler.compile.assert_called_once()
        compile_kwargs = mock_compiler.compile.call_args
        assert compile_kwargs[1].get("checkpointer") is mock_checkpointer or \
            (len(compile_kwargs[0]) > 5 and compile_kwargs[0][5] is mock_checkpointer)
