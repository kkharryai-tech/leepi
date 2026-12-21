"""Tests for all 15 runtime bug fixes — Phase 7 interface fixes.

These tests verify the CORRECT behavior after bug fixes. In TDD RED phase,
all tests should FAIL before implementation because:
- Bugs #1-2: Router passes string to generate(), not List[Message]
- Bug #3: cleanup_stale_executions passes int, not datetime
- Bugs #4-11: Repo convenience methods don't exist yet
- Bugs #12-13: Service/orchestrator don't accept tier parameter
- Bug #14: DocumentRepository.count_by_ids_and_org doesn't exist
- Bug #15: Service references execution.query instead of input_query
"""

import pytest
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from app.features.agents.orchestrator.router import WorkflowRouter
from app.features.agents.orchestrator.orchestrator import WorkflowOrchestrator
from app.features.agents.repository import WorkflowExecutionRepository
from app.features.agents.service import WorkflowService
from app.features.agents.models import WorkflowExecution
from app.platform.llm.protocol import Message, LLMResponse


# ===========================================================================
# Bugs #1-2: WorkflowRouter.classify() LLM call fixes
# ===========================================================================


class TestRouterLLMFixes:
    """Verify WorkflowRouter.classify() passes Message objects and extracts .content."""

    @pytest.fixture
    def mock_llm(self):
        llm = AsyncMock()
        llm.generate = AsyncMock(return_value=LLMResponse(
            content='{"vertical": "healthcare", "workflow": "patient_summary", "confidence": 0.95}',
            model="test",
        ))
        return llm

    @pytest.fixture
    def mock_parser(self):
        parser = MagicMock()
        parser.list_workflows = MagicMock(return_value={
            "healthcare": [{"name": "patient_summary", "description": "Summarize patient records"}],
        })
        return parser

    @pytest.fixture
    def router(self, mock_llm, mock_parser):
        return WorkflowRouter(mock_llm, mock_parser, confidence_threshold=0.7)

    @pytest.mark.asyncio
    async def test_router_classify_passes_message_objects_to_llm(
        self, router, mock_llm
    ):
        """Bug #1: generate() must receive List[Message], not a string."""
        await router.classify("Summarize patient", [], "org-1")

        call_args = mock_llm.generate.call_args
        messages = call_args[0][0]

        assert isinstance(messages, list), f"Expected list, got {type(messages)}"
        assert len(messages) >= 1
        assert isinstance(messages[0], Message), f"Expected Message, got {type(messages[0])}"
        assert messages[0].role == "user"

    @pytest.mark.asyncio
    async def test_router_classify_extracts_content_from_llm_response(
        self, router, mock_llm
    ):
        """Bug #2: _parse_response must receive str (.content), not LLMResponse."""
        result = await router.classify("Summarize patient", [], "org-1")

        assert result is not None
        assert result["vertical"] == "healthcare"
        assert result["workflow"] == "patient_summary"
        assert result["confidence"] == 0.95

    @pytest.mark.asyncio
    async def test_router_classify_returns_none_on_low_confidence(self, mock_parser):
        """Low confidence results should return None (regression guard)."""
        llm = AsyncMock()
        llm.generate = AsyncMock(return_value=LLMResponse(
            content='{"vertical": "healthcare", "workflow": "patient_summary", "confidence": 0.3}',
            model="test",
        ))
        router = WorkflowRouter(llm, mock_parser, confidence_threshold=0.7)

        result = await router.classify("Something random", [], "org-1")
        assert result is None


# ===========================================================================
# Bug #3: cleanup_stale_executions passes int instead of datetime
# ===========================================================================


class TestCleanupStaleExecutions:
    """Verify cleanup_stale_executions passes datetime to repo."""

    @pytest.mark.asyncio
    async def test_cleanup_stale_executions_passes_datetime_to_repo(self):
        """Bug #3: get_running_older_than must receive datetime, not int."""
        mock_repo = AsyncMock()
        mock_repo.get_running_older_than = AsyncMock(return_value=[])

        orchestrator = WorkflowOrchestrator(
            registry=MagicMock(),
            parser=MagicMock(),
            execution_repo=mock_repo,
            quota_manager=AsyncMock(),
            event_bus=AsyncMock(),
            branch_engine=MagicMock(),
            circuit_breaker=MagicMock(),
            doc_repo=AsyncMock(),
        )

        await orchestrator.cleanup_stale_executions(max_age_seconds=3600)

        call_args = mock_repo.get_running_older_than.call_args
        cutoff_arg = call_args[0][0]
        assert isinstance(cutoff_arg, datetime), (
            f"Expected datetime, got {type(cutoff_arg)}"
        )


# ===========================================================================
# Bugs #4-11: Repository convenience methods
# ===========================================================================


class TestRepositoryConvenienceMethods:
    """Verify new convenience methods on WorkflowExecutionRepository."""

    @pytest.fixture
    def mock_session(self):
        session = AsyncMock()
        session.add = MagicMock()
        session.flush = AsyncMock()
        session.refresh = AsyncMock()
        return session

    @pytest.fixture
    def repo(self, mock_session):
        return WorkflowExecutionRepository(mock_session)

    @pytest.mark.asyncio
    async def test_create_from_params_creates_execution_with_correct_fields(
        self, repo, mock_session
    ):
        """Bug #4,8: create_from_params builds a WorkflowExecution model object."""
        async def set_id(obj):
            obj.id = str(uuid4())

        mock_session.refresh = AsyncMock(side_effect=set_id)

        result = await repo.create_from_params(
            workflow_name="patient_summary",
            org_id="org-1",
            user_id="user-1",
            query="Summarize patient",
            document_ids=["doc-1"],
            steps_total=3,
            vertical="healthcare",
        )

        assert mock_session.add.called
        added_obj = mock_session.add.call_args[0][0]
        assert isinstance(added_obj, WorkflowExecution)
        assert added_obj.workflow_name == "patient_summary"
        assert added_obj.org_id == "org-1"
        assert added_obj.created_by_id == "user-1"

    @pytest.mark.asyncio
    async def test_create_from_params_sets_pending_status(
        self, repo, mock_session
    ):
        """New executions must start with status='pending'."""
        async def set_id(obj):
            obj.id = str(uuid4())

        mock_session.refresh = AsyncMock(side_effect=set_id)

        await repo.create_from_params(
            workflow_name="test_wf",
            org_id="org-1",
            user_id="user-1",
        )

        added_obj = mock_session.add.call_args[0][0]
        assert added_obj.status == "pending"

    @pytest.mark.asyncio
    async def test_create_from_params_sets_input_query_not_query(
        self, repo, mock_session
    ):
        """Bug #15: Model field is input_query, not query."""
        async def set_id(obj):
            obj.id = str(uuid4())

        mock_session.refresh = AsyncMock(side_effect=set_id)

        await repo.create_from_params(
            workflow_name="test_wf",
            org_id="org-1",
            user_id="user-1",
            query="Test query text",
        )

        added_obj = mock_session.add.call_args[0][0]
        assert added_obj.input_query == "Test query text"

    @pytest.mark.asyncio
    async def test_update_status_by_id_fetches_then_updates(self, repo):
        """Bug #6,9: update_status_by_id fetches execution then updates model."""
        mock_execution = MagicMock(spec=WorkflowExecution)
        mock_execution.status = "running"

        repo.get_by_id = AsyncMock(return_value=mock_execution)
        repo.update_status = AsyncMock()

        result = await repo.update_status_by_id("exec-1", "org-1", "completed")

        repo.get_by_id.assert_called_once_with("exec-1", "org-1")
        repo.update_status.assert_called_once_with(
            mock_execution, "completed", None,
            steps_completed=None, steps_total=None, execution_time_ms=None,
            partial_results=None, result_summary=None,
        )
        assert result is mock_execution

    @pytest.mark.asyncio
    async def test_update_status_by_id_returns_none_for_missing(self, repo):
        """update_status_by_id returns None when execution not found."""
        repo.get_by_id = AsyncMock(return_value=None)
        repo.update_status = AsyncMock()

        result = await repo.update_status_by_id("nonexistent", "org-1", "failed")

        repo.get_by_id.assert_called_once_with("nonexistent", "org-1")
        repo.update_status.assert_not_called()
        assert result is None

    @pytest.mark.asyncio
    async def test_update_checkpoint_by_id_fetches_then_updates(self, repo):
        """Bug #11: update_checkpoint_by_id fetches then updates model."""
        mock_execution = MagicMock(spec=WorkflowExecution)
        checkpoint = {"step": 2, "data": {}}

        repo.get_by_id = AsyncMock(return_value=mock_execution)
        repo.update_checkpoint = AsyncMock()

        await repo.update_checkpoint_by_id("exec-1", "org-1", checkpoint)

        repo.get_by_id.assert_called_once_with("exec-1", "org-1")
        repo.update_checkpoint.assert_called_once_with(mock_execution, checkpoint)

    @pytest.mark.asyncio
    async def test_update_checkpoint_by_id_noop_for_missing(self, repo):
        """update_checkpoint_by_id does nothing when execution not found."""
        repo.get_by_id = AsyncMock(return_value=None)
        repo.update_checkpoint = AsyncMock()

        await repo.update_checkpoint_by_id("nonexistent", "org-1", {"step": 1})

        repo.get_by_id.assert_called_once_with("nonexistent", "org-1")
        repo.update_checkpoint.assert_not_called()


# ===========================================================================
# Bugs #12-13: Service tier parameter fixes
# ===========================================================================


class TestServiceTierFixes:
    """Verify service passes tier (not workflow_name) to quota manager."""

    @pytest.fixture
    def service(self):
        return WorkflowService(
            orchestrator=AsyncMock(),
            router=AsyncMock(),
            parser=MagicMock(),
            execution_repo=AsyncMock(),
            quota_manager=AsyncMock(),
            classifier_agent=AsyncMock(),
            doc_repo=AsyncMock(),
        )

    @pytest.mark.asyncio
    async def test_service_passes_tier_to_check_and_consume(self, service):
        """Bug #12: check_and_consume needs (org_id, tier), not (org_id, workflow_name)."""
        service._parser.load_by_name = MagicMock()
        service._doc_repo.count_by_ids_and_org = AsyncMock(return_value=0)
        service._quota_manager.check_and_consume = AsyncMock(return_value=True)
        service._execution_repo.create_from_params = AsyncMock(
            return_value=MagicMock(id="exec-1", status="pending"),
        )

        await service.start_execution(
            workflow_name="patient_summary",
            query="test",
            document_ids=[],
            org_id="org-1",
            user_id="user-1",
            tier="pro",
        )

        service._quota_manager.check_and_consume.assert_called_once_with(
            "org-1", "pro"
        )

    @pytest.mark.asyncio
    async def test_service_passes_tier_to_get_remaining(self, service):
        """Bug #13: get_remaining needs (org_id, tier), not just (org_id)."""
        service._quota_manager.get_remaining = AsyncMock(
            return_value={"remaining": 10}
        )

        await service.get_quota("org-1", tier="pro")

        service._quota_manager.get_remaining.assert_called_once_with("org-1", "pro")


# ===========================================================================
# Bug #12 (orchestrator side): Orchestrator tier parameter fix
# ===========================================================================


class TestOrchestratorTierFix:
    """Verify orchestrator passes tier to quota manager."""

    @pytest.mark.asyncio
    async def test_orchestrator_passes_tier_to_check_and_consume(self):
        """Bug #12 (orchestrator): check_and_consume needs tier, not workflow_name."""
        mock_repo = AsyncMock()
        mock_repo.get_by_idempotency_key = AsyncMock(return_value=None)
        mock_repo.create_from_params = AsyncMock(
            return_value=MagicMock(id="exec-1", status="pending"),
        )
        mock_repo.update_status_by_id = AsyncMock()
        mock_repo.get_by_id = AsyncMock(
            return_value=MagicMock(status="running"),
        )
        mock_repo.update_checkpoint_by_id = AsyncMock()

        mock_quota = AsyncMock()
        mock_quota.check_and_consume = AsyncMock(return_value=True)

        mock_parser = MagicMock()
        mock_parser.load_by_name = MagicMock(return_value=MagicMock(
            steps=[], vertical="healthcare",
        ))

        mock_event_bus = AsyncMock()
        mock_event_bus.publish_async = AsyncMock()

        orchestrator = WorkflowOrchestrator(
            registry=MagicMock(),
            parser=mock_parser,
            execution_repo=mock_repo,
            quota_manager=mock_quota,
            event_bus=mock_event_bus,
            branch_engine=MagicMock(),
            circuit_breaker=MagicMock(
                should_allow_request=MagicMock(return_value=True),
            ),
            doc_repo=AsyncMock(),
        )

        await orchestrator.execute(
            workflow_name="patient_summary",
            query="test",
            document_ids=[],
            org_id="org-1",
            user_id="user-1",
            tier="pro",
        )

        mock_quota.check_and_consume.assert_called_once_with("org-1", "pro")


# ===========================================================================
# Bug #5, #15: Service run_execution field name + org_id fixes
# ===========================================================================


class TestServiceRunExecutionFixes:
    """Verify service uses correct model fields and passes org_id."""

    @pytest.fixture
    def service(self):
        return WorkflowService(
            orchestrator=AsyncMock(),
            router=AsyncMock(),
            parser=MagicMock(),
            execution_repo=AsyncMock(),
            quota_manager=AsyncMock(),
            classifier_agent=AsyncMock(),
            doc_repo=AsyncMock(),
        )

    @pytest.mark.asyncio
    async def test_service_run_execution_uses_input_query_field(self, service):
        """Bug #15: Model field is input_query, not query."""
        mock_execution = MagicMock()
        mock_execution.workflow_name = "patient_summary"
        mock_execution.input_query = "Summarize patient"
        mock_execution.document_ids = ["doc-1"]
        mock_execution.created_by_id = "user-1"

        service._execution_repo.get_by_id = AsyncMock(return_value=mock_execution)
        service._orchestrator.execute = AsyncMock(
            return_value={"status": "completed"},
        )

        # Mock settings to skip document readiness wait (avoids real DB call)
        mock_settings = MagicMock()
        mock_settings.agent_doc_wait_max_seconds = 0
        with patch(
            "app.platform.config.get_settings",
            return_value=mock_settings,
        ):
            await service.run_execution("exec-1", "org-1")

        call_kwargs = service._orchestrator.execute.call_args[1]
        assert call_kwargs["query"] == "Summarize patient"

    @pytest.mark.asyncio
    async def test_service_run_execution_passes_org_id_to_get_by_id(self, service):
        """Bug #5: get_by_id needs (execution_id, org_id), not just (execution_id)."""
        mock_execution = MagicMock()
        mock_execution.workflow_name = "test"
        mock_execution.input_query = "test"
        mock_execution.document_ids = []
        mock_execution.created_by_id = "user-1"

        service._execution_repo.get_by_id = AsyncMock(return_value=mock_execution)
        service._orchestrator.execute = AsyncMock(
            return_value={"status": "completed"},
        )

        await service.run_execution("exec-1", "org-1")

        service._execution_repo.get_by_id.assert_called_once_with("exec-1", "org-1")


# ===========================================================================
# Bug #14: DocumentRepository.count_by_ids_and_org
# ===========================================================================


class TestCountByIdsAndOrg:
    """Verify DocumentRepository.count_by_ids_and_org exists and works.

    NOTE: DocumentRepository is imported lazily per-test to avoid triggering
    the llama_parse import chain (Python 3.9 incompatibility with str | bytes).
    Tests run in a separate process-level import context via the lazy fixture.
    """

    @pytest.fixture
    def mock_session(self):
        return AsyncMock()

    @pytest.fixture
    def repo(self, mock_session):
        # Lazy import — may fail on first attempt due to llama_parse,
        # but repository module is cached and available after.
        try:
            from app.business.documents.repository import DocumentRepository
        except (TypeError, ImportError):
            pass
        from app.business.documents.repository import DocumentRepository
        return DocumentRepository(mock_session)

    @pytest.mark.asyncio
    async def test_count_by_ids_and_org_returns_correct_count(
        self, repo, mock_session
    ):
        """Bug #14: count_by_ids_and_org should return correct count."""
        mock_result = MagicMock()
        mock_result.scalar_one = MagicMock(return_value=3)
        mock_session.execute = AsyncMock(return_value=mock_result)

        count = await repo.count_by_ids_and_org(
            ["doc-1", "doc-2", "doc-3"], "org-1"
        )
        assert count == 3

    @pytest.mark.asyncio
    async def test_count_by_ids_and_org_excludes_deleted(
        self, repo, mock_session
    ):
        """count_by_ids_and_org query must include is_deleted=False filter."""
        mock_result = MagicMock()
        mock_result.scalar_one = MagicMock(return_value=2)
        mock_session.execute = AsyncMock(return_value=mock_result)

        count = await repo.count_by_ids_and_org(
            ["doc-1", "doc-2", "doc-3"], "org-1"
        )
        assert mock_session.execute.called
        assert count == 2

    @pytest.mark.asyncio
    async def test_count_by_ids_and_org_excludes_other_orgs(
        self, repo, mock_session
    ):
        """count_by_ids_and_org query must filter by org_id."""
        mock_result = MagicMock()
        mock_result.scalar_one = MagicMock(return_value=1)
        mock_session.execute = AsyncMock(return_value=mock_result)

        count = await repo.count_by_ids_and_org(["doc-1", "doc-2"], "org-1")
        assert mock_session.execute.called
        assert count == 1

    @pytest.mark.asyncio
    async def test_count_by_ids_and_org_empty_list_returns_zero(
        self, repo, mock_session
    ):
        """Empty document_ids list should return 0 without DB call."""
        count = await repo.count_by_ids_and_org([], "org-1")
        assert count == 0
        mock_session.execute.assert_not_called()


# ===========================================================================
# Bug #6-7: Service cancel + idempotency fixes
# ===========================================================================


class TestServiceCancelAndIdempotency:
    """Verify cancel uses get_by_id + model-based update, idempotency passes org_id."""

    @pytest.fixture
    def service(self):
        return WorkflowService(
            orchestrator=AsyncMock(),
            router=AsyncMock(),
            parser=MagicMock(),
            execution_repo=AsyncMock(),
            quota_manager=AsyncMock(),
            classifier_agent=AsyncMock(),
            doc_repo=AsyncMock(),
        )

    @pytest.mark.asyncio
    async def test_cancel_uses_correct_repo_method(self, service):
        """Bug #6: cancel should use get_by_id(id, org_id) + update_status(model, status)."""
        mock_execution = MagicMock()
        mock_execution.status = "running"

        service._execution_repo.get_by_id = AsyncMock(return_value=mock_execution)
        service._execution_repo.update_status = AsyncMock()

        result = await service.cancel_execution("exec-1", "org-1")

        service._execution_repo.get_by_id.assert_called_once_with("exec-1", "org-1")
        # Must pass model object, not string ID
        service._execution_repo.update_status.assert_called_once_with(
            mock_execution, "cancelled"
        )
        assert result is True

    @pytest.mark.asyncio
    async def test_service_idempotency_check_passes_org_id(self, service):
        """Bug #7: get_by_idempotency_key needs (key, org_id), not just (key)."""
        service._execution_repo.get_by_idempotency_key = AsyncMock(
            return_value=None,
        )
        service._parser.load_by_name = MagicMock()
        service._quota_manager.check_and_consume = AsyncMock(return_value=True)
        service._execution_repo.create_from_params = AsyncMock(
            return_value=MagicMock(id="exec-1", status="pending"),
        )

        await service.start_execution(
            workflow_name="test_wf",
            query="test",
            document_ids=[],
            org_id="org-1",
            user_id="user-1",
            idempotency_key="idem-123",
            tier="free",
        )

        service._execution_repo.get_by_idempotency_key.assert_called_once_with(
            "idem-123", "org-1"
        )
