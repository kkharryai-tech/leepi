"""Tests for DI wiring — dependencies.py + NullRefPackStore.

Verifies that all dependency factories return correct types,
singletons are stable, agent registry wires all 6 agents,
null stores return empty results, and the background task
function exists with correct signature.
"""

import asyncio
import inspect
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


# ---------------------------------------------------------------------------
# NullRefPackStore
# ---------------------------------------------------------------------------

class TestNullRefPackStore:
    """NullRefPackStore returns empty results for all IRefPackStore methods."""

    @pytest.mark.asyncio
    async def test_null_ref_pack_store_search_returns_empty(self):
        from app.features.agents.reference.null_store import NullRefPackStore
        store = NullRefPackStore()
        result = await store.search("icd10", "diabetes", "org-1")
        assert result == []

    @pytest.mark.asyncio
    async def test_null_ref_pack_store_search_batch_returns_empty_lists(self):
        from app.features.agents.reference.null_store import NullRefPackStore
        store = NullRefPackStore()
        result = await store.search_batch("icd10", ["diabetes", "hypertension"], "org-1")
        assert result == [[], []]


# ---------------------------------------------------------------------------
# No-op repos
# ---------------------------------------------------------------------------

class TestNoOpRepos:
    """No-op search history and saved search repos for SearchService."""

    @pytest.mark.asyncio
    async def test_noop_search_history_repo_create_returns_none(self):
        from app.features.agents.dependencies import _NoOpSearchHistoryRepo
        repo = _NoOpSearchHistoryRepo()
        result = await repo.create()
        assert result is None

    @pytest.mark.asyncio
    async def test_noop_saved_search_repo_create_returns_none(self):
        from app.features.agents.dependencies import _NoOpSavedSearchRepo
        repo = _NoOpSavedSearchRepo()
        result = await repo.create()
        assert result is None


# ---------------------------------------------------------------------------
# Singletons
# ---------------------------------------------------------------------------

class TestSingletons:
    """Module-level singletons return stable instances."""

    def test_get_circuit_breaker_returns_singleton(self):
        from app.features.agents.dependencies import get_circuit_breaker
        cb1 = get_circuit_breaker()
        cb2 = get_circuit_breaker()
        assert cb1 is cb2

    def test_get_workflow_parser_returns_singleton(self):
        from app.features.agents.dependencies import get_workflow_parser
        p1 = get_workflow_parser()
        p2 = get_workflow_parser()
        assert p1 is p2

    def test_get_branch_engine_returns_singleton(self):
        from app.features.agents.dependencies import get_branch_engine
        be1 = get_branch_engine()
        be2 = get_branch_engine()
        assert be1 is be2

    def test_get_template_renderer_returns_singleton(self):
        from app.features.agents.dependencies import get_template_renderer
        tr1 = get_template_renderer()
        tr2 = get_template_renderer()
        assert tr1 is tr2


# ---------------------------------------------------------------------------
# Agent registry
# ---------------------------------------------------------------------------

class TestAgentRegistry:
    """build_agent_registry() registers all 6 agents."""

    @pytest.fixture
    def registry(self):
        from app.features.agents.dependencies import build_agent_registry
        # All deps are mocked — we only test that 6 agents get registered
        return build_agent_registry(
            intelligence_service=MagicMock(),
            llm_provider=AsyncMock(),
            chunk_repo=AsyncMock(),
            circuit_breaker=MagicMock(),
            template_renderer=MagicMock(),
            agent_retriever=AsyncMock(),
            prompt_guard=None,
        )

    def test_build_agent_registry_registers_six_agents(self, registry):
        assert len(registry._agents) == 6

    def test_build_agent_registry_classifier_name(self, registry):
        assert "classifier" in registry._agents

    def test_build_agent_registry_extractor_name(self, registry):
        assert "extractor" in registry._agents

    def test_build_agent_registry_cross_referencer_name(self, registry):
        assert "cross_referencer" in registry._agents

    def test_build_agent_registry_checklist_name(self, registry):
        assert "checklist" in registry._agents

    def test_build_agent_registry_generator_name(self, registry):
        assert "generator" in registry._agents

    def test_build_agent_registry_retriever_name(self, registry):
        assert "retriever" in registry._agents


# ---------------------------------------------------------------------------
# Prompt guard
# ---------------------------------------------------------------------------

class TestPromptGuard:
    """PromptGuard factory handles missing dependencies gracefully."""

    def test_prompt_guard_returns_none_on_failure(self):
        from app.features.agents.dependencies import get_prompt_guard
        # Should return None or PromptInjectionDetector — not raise
        result = get_prompt_guard()
        # Either None (if dependency not available) or a detector instance
        assert result is None or hasattr(result, "detect")


# ---------------------------------------------------------------------------
# get_workflow_service
# ---------------------------------------------------------------------------

class TestGetWorkflowService:
    """get_workflow_service() returns a WorkflowService instance."""

    @pytest.mark.asyncio
    async def test_get_workflow_service_returns_service(self):
        from app.features.agents.dependencies import get_workflow_service
        from app.features.agents.service import WorkflowService

        mock_session = AsyncMock()
        service = get_workflow_service(db=mock_session)
        assert isinstance(service, WorkflowService)


# ---------------------------------------------------------------------------
# Background task function
# ---------------------------------------------------------------------------

class TestBackgroundTask:
    """Background task function exists with correct signature."""

    def test_background_task_function_exists(self):
        from app.features.agents.dependencies import run_workflow_background
        assert asyncio.iscoroutinefunction(run_workflow_background)

    def test_background_task_function_signature(self):
        from app.features.agents.dependencies import run_workflow_background
        sig = inspect.signature(run_workflow_background)
        params = list(sig.parameters.keys())
        assert "execution_id" in params
        assert "org_id" in params


# ---------------------------------------------------------------------------
# Branch registration
# ---------------------------------------------------------------------------

class TestBranchRegistration:
    """BranchEngine singleton has all branch functions registered."""

    @pytest.fixture(autouse=True)
    def _reset_branch_engine(self):
        """Reset singleton so tests get freshly-registered branches."""
        import app.features.agents.dependencies as deps
        deps._branch_engine = None
        yield
        deps._branch_engine = None

    def test_branch_engine_has_four_registered_functions(self):
        """get_branch_engine() registers all 4 branch functions."""
        from app.features.agents.dependencies import get_branch_engine
        engine = get_branch_engine()
        names = engine._branch_registry.list_names()
        assert len(names) == 4

    def test_branch_engine_has_real_estate_contract_router(self):
        """YAML contract_review.yaml references this exact name."""
        from app.features.agents.dependencies import get_branch_engine
        engine = get_branch_engine()
        fn = engine._branch_registry.get("real_estate_contract_router")
        assert callable(fn)

    def test_branch_engine_has_medical_document_router(self):
        from app.features.agents.dependencies import get_branch_engine
        engine = get_branch_engine()
        fn = engine._branch_registry.get("medical_document_router")
        assert callable(fn)


# ---------------------------------------------------------------------------
# Real factory functions (replace stubs)
# ---------------------------------------------------------------------------

class TestRealFactories:
    """Real factory functions return correct types, not _AsyncStub."""

    def test_real_intelligence_service_factory_returns_service(self):
        """_get_intelligence_service_real() returns IntelligenceService."""
        from app.features.agents.dependencies import (
            _get_intelligence_service_real,
            _AsyncStub,
        )
        from app.features.intelligence.service import IntelligenceService

        result = _get_intelligence_service_real()
        assert isinstance(result, IntelligenceService)
        assert not isinstance(result, _AsyncStub)

    def test_real_agent_retriever_factory_returns_adapter(self):
        """_get_agent_retriever_real() returns AgentRetrieverAdapter."""
        from app.features.agents.dependencies import (
            _get_agent_retriever_real,
            _AsyncStub,
        )
        from app.features.agents.adapters.rag_adapter import AgentRetrieverAdapter

        result = _get_agent_retriever_real()
        assert isinstance(result, AgentRetrieverAdapter)
        assert not isinstance(result, _AsyncStub)

    def test_get_workflow_service_uses_real_intelligence_service(self):
        """get_workflow_service() wires real IntelligenceService, not stub."""
        from app.features.agents.dependencies import _AsyncStub

        # Build service and inspect the classifier agent's intelligence_service
        mock_session = AsyncMock()
        from app.features.agents.dependencies import get_workflow_service
        service = get_workflow_service(db=mock_session)
        # The classifier_agent holds a reference to the intelligence_service
        intel_svc = service._classifier_agent._intelligence_service
        assert not isinstance(intel_svc, _AsyncStub)


# ---------------------------------------------------------------------------
# Settings wiring — circuit breaker + orchestrator timeouts
# ---------------------------------------------------------------------------

class TestSettingsWiring:
    """Verify DI factories read config from settings.py."""

    @pytest.fixture(autouse=True)
    def _reset_circuit_breaker_singleton(self):
        """Reset circuit breaker singleton so we get fresh config reads."""
        import app.features.agents.dependencies as deps
        original = deps._circuit_breaker
        deps._circuit_breaker = None
        yield
        deps._circuit_breaker = original

    def test_get_circuit_breaker_reads_failure_threshold_from_settings(self):
        """get_circuit_breaker() uses agent_circuit_breaker_failure_threshold."""
        mock_settings = MagicMock()
        mock_settings.agent_circuit_breaker_failure_threshold = 7
        mock_settings.agent_circuit_breaker_recovery_seconds = 90

        with patch(
            "app.platform.config.get_settings",
            return_value=mock_settings,
        ):
            from app.features.agents.dependencies import get_circuit_breaker
            import app.features.agents.dependencies as deps
            deps._circuit_breaker = None  # force re-create
            cb = get_circuit_breaker()
            assert cb._failure_threshold == 7
            assert cb._recovery_seconds == 90

    def test_get_circuit_breaker_default_values_backward_compatible(self):
        """Default settings produce the same values as the old hardcoded 3/60."""
        from app.features.agents.dependencies import get_circuit_breaker
        cb = get_circuit_breaker()
        assert cb._failure_threshold == 3
        assert cb._recovery_seconds == 60

    def test_get_workflow_service_passes_timeout_settings_to_orchestrator(self):
        """get_workflow_service() passes step/workflow/branch settings."""
        from app.features.agents.dependencies import get_workflow_service

        mock_session = AsyncMock()
        service = get_workflow_service(db=mock_session)
        orch = service._orchestrator
        # Defaults from settings.py: 30, 120, 20
        assert orch._step_timeout == 30
        assert orch._workflow_timeout == 120
        assert orch._max_branch_depth == 20

    def test_build_agent_registry_passes_chunk_limits_from_settings(self):
        """build_agent_registry() wires AGENT_EXTRACTOR/CHECKLIST_MAX_CHUNKS."""
        from app.features.agents.dependencies import get_workflow_service

        mock_session = AsyncMock()
        service = get_workflow_service(db=mock_session)
        orch = service._orchestrator
        registry = orch._registry

        # A2 Extractor — default is 50 from settings
        extractor = registry.get("extractor")
        assert extractor._max_chunks == 50

        # A4 Checklist — default is 50 from settings
        checklist = registry.get("checklist")
        assert checklist._max_chunks == 50

    def test_chunk_limit_settings_are_configurable(self):
        """Custom AGENT_EXTRACTOR_MAX_CHUNKS values propagate to agents."""
        mock_settings = MagicMock()
        mock_settings.agent_extractor_max_chunks = 100
        mock_settings.agent_checklist_max_chunks = 75
        mock_settings.enable_structured_output = False

        with patch(
            "app.platform.config.get_settings",
            return_value=mock_settings,
        ):
            from app.features.agents.dependencies import build_agent_registry

            registry = build_agent_registry(
                intelligence_service=MagicMock(),
                llm_provider=MagicMock(),
                chunk_repo=MagicMock(),
                circuit_breaker=MagicMock(),
                template_renderer=MagicMock(),
                agent_retriever=MagicMock(),
            )
            extractor = registry.get("extractor")
            checklist = registry.get("checklist")
            assert extractor._max_chunks == 100
            assert checklist._max_chunks == 75
