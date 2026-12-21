"""DI wiring for Agent Orchestrator workflows.

Provides factory functions for all agent dependencies. Singletons
(circuit breaker, parser, branch engine, template renderer) are
module-level and thread-safe. Request-scoped dependencies (repos,
service) use FastAPI Depends(get_db).

Background tasks get their own session via AsyncSessionLocal.
"""

import logging
from typing import Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.features.agents.orchestrator.circuit_breaker import LLMCircuitBreaker
from app.features.agents.orchestrator.parser import WorkflowDefinitionParser
from app.features.agents.orchestrator.branching import BranchEngine
from app.features.agents.orchestrator.conditions import ConditionParser
from app.features.agents.branches.registry import BranchRegistry
from app.features.templates.renderer import TemplateRenderer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Event bus adapter — bridges orchestrator's (name, data) calls to platform bus
# ---------------------------------------------------------------------------

class _WorkflowEventBus:
    """Lightweight adapter that accepts (event_name, data_dict) calls.

    The orchestrator emits events as publish_async("workflow_started", {...}).
    The platform EventBus expects a DomainEvent object. This adapter bridges
    the gap by logging the event (no DomainEvent classes defined yet).
    """

    async def publish_async(self, event_name: str, data: dict) -> None:
        """Log workflow event. No DomainEvent classes yet — fire-and-forget."""
        logger.info(f"workflow_event event={event_name} data={data}")


_workflow_event_bus = _WorkflowEventBus()


# ---------------------------------------------------------------------------
# Singletons — created once, reused across requests
# ---------------------------------------------------------------------------

_circuit_breaker: Optional[LLMCircuitBreaker] = None
_parser: Optional[WorkflowDefinitionParser] = None
_branch_engine: Optional[BranchEngine] = None
_template_renderer: Optional[TemplateRenderer] = None
_ref_pack_store: Optional[Any] = None
_workflow_registry: Optional[Any] = None


def get_circuit_breaker() -> LLMCircuitBreaker:
    """Return singleton LLMCircuitBreaker (3-state: closed/open/half-open)."""
    global _circuit_breaker
    if _circuit_breaker is None:
        from app.platform.config import get_settings
        settings = get_settings()
        _circuit_breaker = LLMCircuitBreaker(
            failure_threshold=settings.agent_circuit_breaker_failure_threshold,
            recovery_seconds=settings.agent_circuit_breaker_recovery_seconds,
        )
    return _circuit_breaker


def get_workflow_parser() -> WorkflowDefinitionParser:
    """Return singleton WorkflowDefinitionParser with YAML cache.

    Calls validate_all() on first creation to populate the cache with
    all workflow definitions. This ensures list_workflows() returns the
    full catalog without requiring each workflow to be loaded on-demand.
    """
    global _parser
    if _parser is None:
        _parser = WorkflowDefinitionParser(
            definitions_path="app/features/agents/workflows",
        )
        try:
            _parser.validate_all()
        except Exception as e:
            logger.warning(f"workflow_validation_partial error={e}")
    return _parser


def get_workflow_registry() -> Any:
    """Return singleton WorkflowRegistry merging Python + JSON workflows.

    # ARCHITECTURE DECISION (Feb 2026):
    # The WorkflowRegistry is the unified lookup for all workflows.
    # Python workflows (workflows_python/) are loaded via PythonWorkflowLoader.
    # JSON workflows (workflows/) are loaded via WorkflowDefinitionParser.
    # Python-first lookup: if a name exists in both, Python wins.
    # Graph compilation deps are set lazily via set_graph_deps() when the
    # orchestrator is built (since the agent registry isn't available yet).
    """
    global _workflow_registry
    if _workflow_registry is None:
        from app.features.agents.orchestrator.python_loader import PythonWorkflowLoader
        from app.features.agents.orchestrator.workflow_registry import WorkflowRegistry

        parser = get_workflow_parser()
        python_loader = PythonWorkflowLoader(
            workflows_python_path="app/features/agents/workflows_python",
        )
        try:
            python_loader.discover()
        except Exception as e:
            logger.warning(f"python_workflow_discovery_failed error={e}")

        _workflow_registry = WorkflowRegistry(
            parser=parser,
            python_loader=python_loader,
        )
    return _workflow_registry


def get_branch_engine() -> BranchEngine:
    """Return singleton BranchEngine with all branch functions registered.

    Registers healthcare, real_estate, and common branch functions
    using names that match workflow transition references.
    """
    global _branch_engine
    if _branch_engine is None:
        from app.features.agents.branches.healthcare import medical_document_router
        from app.features.agents.branches.real_estate import real_estate_contract_router
        from app.features.agents.branches.common import confidence_gate, entity_count_gate

        registry = BranchRegistry()
        registry.register("medical_document_router", medical_document_router)
        registry.register("real_estate_contract_router", real_estate_contract_router)
        registry.register("confidence_gate", confidence_gate)
        registry.register("entity_count_gate", entity_count_gate)

        _branch_engine = BranchEngine(
            condition_parser=ConditionParser(),
            branch_registry=registry,
        )
    return _branch_engine


def get_template_renderer() -> TemplateRenderer:
    """Return singleton TemplateRenderer (autoescape=False for markdown output)."""
    global _template_renderer
    if _template_renderer is None:
        _template_renderer = TemplateRenderer(autoescape=False)
    return _template_renderer


# ---------------------------------------------------------------------------
# RefPackStore — singleton backed by ref_global Qdrant collection
# ---------------------------------------------------------------------------

def get_ref_pack_store() -> Any:
    """Return singleton RefPackStore that queries ref_global Qdrant collection.

    Falls back to NullRefPackStore if Qdrant connection fails (e.g., local
    dev without Qdrant).
    """
    global _ref_pack_store
    if _ref_pack_store is None:
        try:
            from qdrant_client import AsyncQdrantClient
            from app.platform.config import get_settings
            from app.features.agents.reference.pack_store import RefPackStore
            from app.features.agents.reference.registry_defaults import build_default_registry
            from app.platform.llm.factory import get_smart_llm_provider

            settings = get_settings()
            client = AsyncQdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key,
                timeout=30,
            )
            embedding_provider = get_smart_llm_provider()
            pack_registry = build_default_registry()

            _ref_pack_store = RefPackStore(
                qdrant_client=client,
                embedding_provider=embedding_provider,
                pack_registry=pack_registry,
                collection_name=settings.ref_global_collection,
            )
            logger.info("ref_pack_store_initialized collection=ref_global")
        except Exception as e:
            logger.warning(f"ref_pack_store_init_failed error={e} using_null_store=true")
            from app.features.agents.reference.null_store import NullRefPackStore
            _ref_pack_store = NullRefPackStore()
    return _ref_pack_store


# ---------------------------------------------------------------------------
# Prompt guard — optional, returns None if unavailable
# ---------------------------------------------------------------------------

def get_prompt_guard() -> Optional[Any]:
    """Return PromptInjectionDetector or None if not available."""
    try:
        from app.security.prompt_protection import PromptInjectionDetector
        return PromptInjectionDetector()
    except Exception:
        logger.warning("prompt_guard_unavailable falling_back_to_none=true")
        return None


# ---------------------------------------------------------------------------
# No-op repos for SearchService (agents don't need search history)
# ---------------------------------------------------------------------------

class _NoOpSearchHistoryRepo:
    """No-op search history repo — agents don't persist search history."""

    async def create(self, *args: Any, **kwargs: Any) -> None:
        return None

    async def list_by_user(self, *args: Any, **kwargs: Any) -> tuple:
        return [], 0


class _NoOpSavedSearchRepo:
    """No-op saved search repo — agents don't use saved searches."""

    async def create(self, *args: Any, **kwargs: Any) -> None:
        return None

    async def list_by_user(self, *args: Any, **kwargs: Any) -> tuple:
        return [], 0


# ---------------------------------------------------------------------------
# Agent registry builder
# ---------------------------------------------------------------------------

def build_agent_registry(
    intelligence_service: Any,
    llm_provider: Any,
    chunk_repo: Any,
    circuit_breaker: Any,
    template_renderer: Any,
    agent_retriever: Any,
    prompt_guard: Optional[Any] = None,
    session_factory: Optional[Any] = None,
) -> Any:
    """Build AgentRegistry with all 6 agents wired.

    Args:
        intelligence_service: IIntelligenceService for A1/A2.
        llm_provider: ILLMProvider for all agents.
        chunk_repo: IDocumentChunkRepository for A2/A4.
        circuit_breaker: LLMCircuitBreaker shared across agents.
        template_renderer: TemplateRenderer for A5.
        agent_retriever: IAgentRetriever adapter for A7.
        prompt_guard: Optional PromptInjectionDetector.

    Returns:
        AgentRegistry with 6 agents registered.
    """
    from app.features.agents.core.registry import AgentRegistry
    from app.features.agents.core.classifier import DocumentClassifierAgent
    from app.features.agents.core.extractor import StructuredExtractorAgent
    from app.features.agents.core.cross_referencer import CrossReferencerAgent
    from app.features.agents.core.checklist import ChecklistEvaluatorAgent
    from app.features.agents.core.generator import OutputGeneratorAgent
    from app.features.agents.core.retriever import RetrieverAgent
    registry = AgentRegistry()

    registry.register(DocumentClassifierAgent(
        intelligence_service=intelligence_service,
        llm_provider=llm_provider,
        circuit_breaker=circuit_breaker,
        prompt_guard=prompt_guard,
    ))

    # Read chunk limits from settings — controls how many chunks A2/A4 load per doc.
    # Production data (Feb 2026): median=4, avg=50, P90=111, P95=152 chunks/doc.
    # Default 50 covers 82% of docs fully; previous default of 10 truncated 35%.
    from app.platform.config import get_settings as _get_chunk_settings
    _chunk_cfg = _get_chunk_settings()

    registry.register(StructuredExtractorAgent(
        intelligence_service=intelligence_service,
        llm_provider=llm_provider,
        chunk_repo=chunk_repo,
        circuit_breaker=circuit_breaker,
        prompt_guard=prompt_guard,
        session_factory=session_factory,
        max_chunks=_chunk_cfg.agent_extractor_max_chunks,
    ))

    registry.register(CrossReferencerAgent(
        ref_pack_store=get_ref_pack_store(),
        llm_provider=llm_provider,
        circuit_breaker=circuit_breaker,
        prompt_guard=prompt_guard,
    ))

    registry.register(ChecklistEvaluatorAgent(
        llm_provider=llm_provider,
        circuit_breaker=circuit_breaker,
        chunk_repo=chunk_repo,
        prompt_guard=prompt_guard,
        session_factory=session_factory,
        max_chunks=_chunk_cfg.agent_checklist_max_chunks,
    ))

    # A9: DesignAgent (optional — passed directly to generator for post-pass)
    from app.platform.config import get_settings as _get_settings
    _gen_settings = _get_settings()
    design_agent_instance = None
    if _gen_settings.enable_design_agent:
        try:
            from app.features.agents.core.design_agent import DesignAgent
            design_agent_instance = DesignAgent(
                llm_provider=llm_provider,
                circuit_breaker=circuit_breaker,
                prompt_guard=prompt_guard,
            )
            logger.info("design_agent_initialized for_generator_post_pass=true")
        except Exception as e:
            logger.warning(f"design_agent_init_failed error={e}")

    # OutputQualityVerifier (optional — post-generation quality checks)
    output_verifier_instance = None
    if _gen_settings.enable_studio_quality_verification:
        try:
            from app.features.agents.core.output_verifier import OutputQualityVerifier
            from app.platform.llm.dependencies import get_llm_provider
            fast_llm = get_llm_provider(mode="fast")
            output_verifier_instance = OutputQualityVerifier(
                llm_provider=fast_llm,
                settings=_gen_settings,
                min_score=_gen_settings.studio_quality_min_score,
            )
            logger.info("output_quality_verifier_initialized")
        except Exception as e:
            logger.warning(f"output_quality_verifier_init_failed error={e}")

    registry.register(OutputGeneratorAgent(
        llm_provider=llm_provider,
        template_renderer=template_renderer,
        circuit_breaker=circuit_breaker,
        prompt_guard=prompt_guard,
        max_output_tokens=_gen_settings.studio_max_output_tokens,
        settings=_gen_settings,
        design_agent=design_agent_instance,
        output_verifier=output_verifier_instance,
    ))

    registry.register(RetrieverAgent(
        agent_retriever=agent_retriever,
        llm_provider=llm_provider,
        circuit_breaker=circuit_breaker,
        prompt_guard=prompt_guard,
        default_min_score=_gen_settings.agent_retriever_min_score,
    ))

    # A8: ConnectorAgent (optional — requires Nango + enabled feature flag)
    try:
        from app.platform.config import get_settings as _get_connector_settings
        _conn_settings = _get_connector_settings()
        if _conn_settings.enable_connectors and _conn_settings.nango_secret_key:
            from app.integrations.connectors.agent import ConnectorAgent
            from app.integrations.connectors.tool_registry import ConnectorToolRegistry
            from app.integrations.connectors.nango_client import NangoClient

            _nango = NangoClient(
                secret_key=_conn_settings.nango_secret_key,
                base_url=_conn_settings.nango_base_url,
                timeout=_conn_settings.connector_import_timeout_seconds,
            )
            _connector_registry = ConnectorToolRegistry()

            if _conn_settings.enable_google_drive_connector:
                from app.integrations.connectors.providers.google_drive import GoogleDriveProvider
                _connector_registry.register(GoogleDriveProvider())
            if _conn_settings.enable_notion_connector:
                from app.integrations.connectors.providers.notion import NotionProvider
                _connector_registry.register(NotionProvider())
            if _conn_settings.enable_slack_connector:
                from app.integrations.connectors.providers.slack import SlackProvider
                _connector_registry.register(SlackProvider())

            registry.register(ConnectorAgent(
                nango=_nango,
                tool_registry=_connector_registry,
                llm_provider=llm_provider,
                circuit_breaker=circuit_breaker,
                prompt_guard=prompt_guard,
                session_factory=session_factory,
            ))
            logger.info(
                f"connector_agent_registered providers={_connector_registry.count}"
            )
    except Exception as e:
        logger.warning(f"connector_agent_registration_skipped error={e}")

    return registry


# ---------------------------------------------------------------------------
# Checkpointer — singleton, lazy-initialized
# ---------------------------------------------------------------------------

_langgraph_checkpointer: Optional[Any] = None


def _get_checkpointer_safe() -> Optional[Any]:
    """Get LangGraph PostgreSQL checkpointer singleton (graceful degradation).

    Returns the AsyncPostgresSaver if it was pre-initialized (e.g., during
    FastAPI startup lifespan). Returns None if not yet initialized — the
    orchestrator works without checkpointing (no resume/HITL, but execution
    still completes normally).

    Note: The checkpointer requires async initialization (pool.open() +
    setup()), so we can't create it here synchronously. It must be
    pre-initialized via init_langgraph_checkpointer() during app startup.

    Returns:
        AsyncPostgresSaver instance or None if not initialized.
    """
    return _langgraph_checkpointer


async def init_langgraph_checkpointer() -> Optional[Any]:
    """Initialize the LangGraph checkpointer singleton (call from FastAPI lifespan).

    Creates the psycopg3 connection pool, instantiates AsyncPostgresSaver,
    and calls setup() to create checkpoint tables. Safe to call multiple
    times — returns existing singleton.

    Returns:
        AsyncPostgresSaver instance, or None on failure.
    """
    global _langgraph_checkpointer

    if _langgraph_checkpointer is not None:
        return _langgraph_checkpointer

    try:
        from app.features.agents.orchestrator.langgraph.checkpointer import (
            get_postgres_checkpointer,
        )
        _langgraph_checkpointer = await get_postgres_checkpointer()
        logger.info("langgraph_checkpointer_initialized")
        return _langgraph_checkpointer
    except Exception as e:
        logger.warning(f"langgraph_checkpointer_init_failed error={e}")
        return None


# ---------------------------------------------------------------------------
# get_workflow_service — request-scoped entry point
# ---------------------------------------------------------------------------

def get_workflow_service(db: AsyncSession) -> Any:
    """Build WorkflowService with all real dependencies.

    Args:
        db: AsyncSession from FastAPI Depends(get_db).

    Returns:
        Fully wired WorkflowService.
    """
    from app.features.agents.service import WorkflowService
    from app.features.agents.orchestrator.orchestrator import WorkflowOrchestrator
    from app.features.agents.orchestrator.router import WorkflowRouter
    from app.features.agents.repository import (
        WorkflowExecutionRepository,
        CustomWorkflowRepository,
    )
    from app.features.agents.quota import WorkflowQuotaManager
    from app.platform.cache import get_cache
    from app.platform.llm.factory import get_smart_llm_provider

    # Singletons
    parser = get_workflow_parser()
    cb = get_circuit_breaker()
    branch_engine = get_branch_engine()
    renderer = get_template_renderer()
    prompt_guard = get_prompt_guard()

    # LLM provider
    llm = get_smart_llm_provider()

    # Request-scoped repos
    exec_repo = WorkflowExecutionRepository(db)
    custom_wf_repo = CustomWorkflowRepository(db)
    doc_repo = _get_doc_repo(db)
    chunk_repo = _get_chunk_repo(db)

    # Intelligence service (for A1/A2) — real IntelligenceService with caller session
    try:
        intel_service = _get_intelligence_service_real(session=db)
    except Exception as e:
        logger.warning(f"intelligence_service_unavailable error={e} using_stub=true")
        intel_service = _AsyncStub()

    # Agent retriever adapter (for A7) — real RAG pipeline
    try:
        agent_retriever = _get_agent_retriever_real()
    except Exception as e:
        logger.warning(f"agent_retriever_unavailable error={e} using_stub=true")
        agent_retriever = _AsyncStub()

    # Agent registry with all 6 agents
    from app.platform.database.connection import AsyncSessionLocal
    agent_registry = build_agent_registry(
        intelligence_service=intel_service,
        llm_provider=llm,
        chunk_repo=chunk_repo,
        circuit_breaker=cb,
        template_renderer=renderer,
        agent_retriever=agent_retriever,
        prompt_guard=prompt_guard,
        session_factory=AsyncSessionLocal,
    )

    # Orchestrator — read timeout/branch settings from config
    from app.platform.config import get_settings
    settings = get_settings()

    # Unified workflow registry (Python + JSON workflows)
    wf_registry = get_workflow_registry()
    checkpointer = _get_checkpointer_safe()
    wf_registry.set_graph_deps(
        registry=agent_registry,
        branch_engine=branch_engine,
        circuit_breaker=cb,
        step_timeout=settings.agent_workflow_step_timeout,
        checkpointer=checkpointer,
    )

    if settings.use_langgraph_engine:
        # LangGraph engine — graph-based orchestration with optional checkpointing
        from app.features.agents.orchestrator.langgraph.executor import (
            LangGraphOrchestrator,
        )

        orchestrator = LangGraphOrchestrator(
            registry=agent_registry,
            parser=parser,
            execution_repo=exec_repo,
            quota_manager=WorkflowQuotaManager(cache=get_cache()),
            event_bus=_workflow_event_bus,
            branch_engine=branch_engine,
            circuit_breaker=cb,
            doc_repo=doc_repo,
            step_timeout=settings.agent_workflow_step_timeout,
            workflow_timeout=settings.agent_workflow_timeout,
            max_branch_depth=settings.agent_workflow_max_branch_depth,
            checkpointer=checkpointer,
            workflow_registry=wf_registry,
        )
        logger.info(
            f"orchestrator_engine=langgraph "
            f"checkpointer={'enabled' if checkpointer else 'disabled'}"
        )
    else:
        # Custom state machine engine (fallback)
        orchestrator = WorkflowOrchestrator(
            registry=agent_registry,
            parser=parser,
            execution_repo=exec_repo,
            quota_manager=WorkflowQuotaManager(cache=get_cache()),
            event_bus=_workflow_event_bus,
            branch_engine=branch_engine,
            circuit_breaker=cb,
            doc_repo=doc_repo,
            step_timeout=settings.agent_workflow_step_timeout,
            workflow_timeout=settings.agent_workflow_timeout,
            max_branch_depth=settings.agent_workflow_max_branch_depth,
        )
        logger.info("orchestrator_engine=custom_state_machine")

    # Router (intent classifier)
    router = WorkflowRouter(
        llm_provider=llm,
        parser=parser,
    )

    # Classifier agent for triage endpoint
    from app.features.agents.core.classifier import DocumentClassifierAgent
    classifier = DocumentClassifierAgent(
        intelligence_service=intel_service,
        llm_provider=llm,
        circuit_breaker=cb,
        prompt_guard=prompt_guard,
    )

    return WorkflowService(
        orchestrator=orchestrator,
        router=router,
        parser=parser,
        execution_repo=exec_repo,
        quota_manager=WorkflowQuotaManager(cache=get_cache()),
        classifier_agent=classifier,
        doc_repo=doc_repo,
        workflow_registry=wf_registry,
        custom_workflow_repo=custom_wf_repo,
    )


# ---------------------------------------------------------------------------
# Helper factories for external dependencies
# ---------------------------------------------------------------------------

def _get_doc_repo(db: AsyncSession) -> Any:
    """Get DocumentRepository — lazy import to avoid circular deps."""
    try:
        from app.business.documents.repository import DocumentRepository
        return DocumentRepository(db)
    except Exception as e:
        logger.warning(f"doc_repo_unavailable error={e}")
        return _AsyncStub()


def _get_chunk_repo(db: AsyncSession) -> Any:
    """Get DocumentChunkRepository — lazy import to avoid circular deps."""
    try:
        from app.business.documents.repository import DocumentChunkRepository
        return DocumentChunkRepository(db)
    except Exception as e:
        logger.warning(f"chunk_repo_unavailable error={e}")
        return _AsyncStub()


class _AttrDict:
    """Object that returns empty defaults for any attribute access.

    Supports `.entities`, `.fields`, `.items` with empty lists.
    Used as return value from stub services so agents can safely access
    any attribute without AttributeError.
    """

    def __getattr__(self, name: str) -> Any:
        return []

    def __iter__(self):
        return iter([])


class _AsyncStub:
    """Generic async stub that handles any method call.

    Returns _AttrDict with proper attribute access for any method.
    Used as a placeholder for services not yet fully wired (IntelligenceService,
    AgentRetrieverAdapter) — ensures agents can access .entities, .fields, etc.
    without crashing, and all results are JSON-serializable.
    """

    def __getattr__(self, name: str) -> Any:
        """Return an async callable that returns an _AttrDict."""
        async def _stub_method(*args: Any, **kwargs: Any) -> _AttrDict:
            return _AttrDict()
        return _stub_method


def _get_intelligence_service_stub() -> Any:
    """Get stub IntelligenceService — async stub for any method call."""
    return _AsyncStub()


def _get_agent_retriever_stub() -> Any:
    """Get stub AgentRetrieverAdapter — async stub for any method call."""
    return _AsyncStub()


def _get_intelligence_service_real(session: Any = None) -> Any:
    """Get real IntelligenceService with async DB repos + LLM.

    Args:
        session: AsyncSession to use. If None, creates a bare
            AsyncSessionLocal() (caller must ensure cleanup).

    Returns:
        IntelligenceService with real repos, LLM, and extractor factory.
    """
    from app.platform.database.connection import AsyncSessionLocal
    from app.features.intelligence.service import IntelligenceService
    from app.features.intelligence.repository import (
        EntityRepository,
        ClassificationRepository,
        FormFieldRepository,
        FormTemplateRepository,
    )
    from app.features.intelligence.extractors import ExtractorFactory
    from app.features.intelligence.dependencies import DocumentContentProvider
    from app.platform.llm.factory import get_fast_llm_provider
    from app.platform.events import event_bus

    db = session if session is not None else AsyncSessionLocal()
    llm = get_fast_llm_provider()

    return IntelligenceService(
        entity_repo=EntityRepository(db),
        classification_repo=ClassificationRepository(db),
        form_field_repo=FormFieldRepository(db),
        form_template_repo=FormTemplateRepository(db),
        document_service=DocumentContentProvider(db),
        event_bus=event_bus,
        extractor_factory=ExtractorFactory(llm_provider=llm, enable_llm=True),
        llm_provider=llm,
    )


def _get_agent_retriever_real() -> Any:
    """Get real AgentRetrieverAdapter backed by RAG pipeline.

    Wires SearchService (with no-op history repos) → Retriever →
    ContextBuilder → AgentRetrieverAdapter. All async-compatible.

    Returns:
        AgentRetrieverAdapter with real hybrid search + reranking.
    """
    from app.features.agents.adapters.rag_adapter import AgentRetrieverAdapter
    from app.business.rag.pipeline.retriever import Retriever
    from app.business.rag.pipeline.context_builder import ContextBuilder
    from app.business.search.service import SearchService
    from app.business.search.engines.factory import get_search_engine_factory
    from app.business.search.reranking.factory import get_reranker_factory

    search_service = SearchService(
        history_repo=_NoOpSearchHistoryRepo(),
        saved_search_repo=_NoOpSavedSearchRepo(),
        engine_factory=get_search_engine_factory(),
        reranker_factory=get_reranker_factory(),
    )

    # Graph expansion — lazy service construction per retrieve() call
    graph_retriever = None
    from app.platform.config import get_settings
    settings = get_settings()
    if settings.enable_graph_rag:
        try:
            from app.features.knowledge_graph.retrieval.graph_retriever import GraphRAGRetriever
            from app.features.knowledge_graph.retrieval.query_entity_detector import QueryEntityDetector

            nlp = None
            try:
                import spacy
                nlp = spacy.load("en_core_web_sm")
            except Exception:
                pass
            entity_detector = QueryEntityDetector(nlp=nlp)
            graph_retriever = GraphRAGRetriever(
                entity_detector=entity_detector,
                hop_depth=settings.kg_graph_hop_depth,
                max_results=settings.kg_graph_max_results,
                score_discount=settings.kg_graph_score_discount,
                timeout_ms=settings.kg_graph_expansion_timeout_ms,
            )
        except Exception as e:
            logger.warning(f"agent_graph_retriever_init_failed error={e}")

    retriever = Retriever(
        search_service=search_service, graph_retriever=graph_retriever
    )
    context_builder = ContextBuilder(max_tokens=4000)

    return AgentRetrieverAdapter(
        retriever=retriever,
        context_builder=context_builder,
    )


# ---------------------------------------------------------------------------
# Background task — standalone function with isolated session
# ---------------------------------------------------------------------------

async def run_workflow_background(
    execution_id: str,
    org_id: str,
    tier: str = "free",
) -> None:
    """Run a workflow execution in background with isolated DB session.

    Creates its own AsyncSession and sync Session, builds the entire
    dependency tree from scratch, executes the workflow, and cleans
    up sessions on exit.

    Args:
        execution_id: Execution record ID to process.
        org_id: Organization ID for tenant isolation.
        tier: Subscription tier for quota checking.
    """
    from app.platform.database.connection import AsyncSessionLocal

    async with AsyncSessionLocal() as session:
        try:
            service = get_workflow_service(db=session)
            await service.run_execution(execution_id, org_id)
            await session.commit()
        except Exception as e:
            logger.error(
                f"workflow_background_failed execution_id={execution_id} error={e}"
            )
            try:
                from app.features.agents.repository import (
                    WorkflowExecutionRepository,
                )
                exec_repo = WorkflowExecutionRepository(session)
                await exec_repo.update_status_by_id(
                    execution_id, org_id, "failed", str(e)
                )
                await session.commit()
            except Exception as inner_err:
                logger.error(
                    f"workflow_background_status_update_failed execution_id={execution_id} error={inner_err}"
                )
