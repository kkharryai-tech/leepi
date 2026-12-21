"""Tests for RAG pipeline integration across agent components.

Covers: WorkflowState RAG context, parser rag_config, generator RAG
preamble, extractor RAG context, orchestrator RAG propagation, and
RAGConfig schema validation.
"""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.features.agents.orchestrator.state import WorkflowState
from app.features.agents.schemas import RAGConfig, WorkflowDefinition


# ---------------------------------------------------------------------------
# Sample RAG context
# ---------------------------------------------------------------------------

SAMPLE_RAG_CONTEXT = {
    "text": "[Patient Record] Jane Doe diagnosed with Acute bronchitis",
    "chunks": [
        {
            "chunk_id": "chunk-1",
            "document_id": "doc-1",
            "document_title": "Patient Record",
            "content": "Jane Doe diagnosed with Acute bronchitis",
            "score": 0.92,
            "page_number": 1,
            "chunk_index": 0,
            "metadata": {},
        },
    ],
    "token_count": 80,
    "truncated": False,
    "retrieval_stats": {
        "total_retrieved": 10,
        "total_after_filter": 1,
        "reranked": True,
        "latency_ms": 120,
    },
}


# ===========================================================================
# WorkflowState RAG context
# ===========================================================================

class TestWorkflowStateRAGContext:
    """WorkflowState must store and expose RAG context."""

    def test_state_rag_context_is_none_by_default(self):
        state = WorkflowState(query="test", document_ids=["doc-1"])
        assert state.rag_context is None

    def test_state_set_rag_context_stores_context(self):
        state = WorkflowState(query="test", document_ids=["doc-1"])
        state.set_rag_context(SAMPLE_RAG_CONTEXT)
        assert state.rag_context is not None
        assert state.rag_context["text"] == SAMPLE_RAG_CONTEXT["text"]

    def test_state_to_dict_includes_rag_context(self):
        state = WorkflowState(query="test", document_ids=["doc-1"])
        state.set_rag_context(SAMPLE_RAG_CONTEXT)
        d = state.to_dict()
        assert "_rag_context" in d
        assert d["_rag_context"]["token_count"] == 80

    def test_state_to_dict_omits_rag_context_when_not_set(self):
        state = WorkflowState(query="test", document_ids=["doc-1"])
        d = state.to_dict()
        assert "_rag_context" not in d

    def test_state_to_checkpoint_excludes_full_rag_chunks(self):
        state = WorkflowState(query="test", document_ids=["doc-1"])
        state.set_rag_context(SAMPLE_RAG_CONTEXT)
        cp = state.to_checkpoint()
        # Full chunks should NOT be in checkpoint (too large)
        assert "_rag_context" not in cp
        # Summary stats should be present
        assert "_rag_context_summary" in cp
        assert cp["_rag_context_summary"]["token_count"] == 80

    def test_state_to_checkpoint_omits_rag_summary_when_not_set(self):
        state = WorkflowState(query="test", document_ids=["doc-1"])
        cp = state.to_checkpoint()
        assert "_rag_context_summary" not in cp


# ===========================================================================
# RAGConfig schema
# ===========================================================================

class TestRAGConfigSchema:
    """RAGConfig Pydantic model validation."""

    def test_rag_config_defaults_to_disabled(self):
        config = RAGConfig()
        assert config.enabled is False
        assert config.top_k == 10
        assert config.rerank is True
        assert config.min_score == 0.3
        assert config.context_max_tokens == 4000

    def test_rag_config_accepts_valid_overrides(self):
        config = RAGConfig(enabled=True, top_k=25, min_score=0.3, context_max_tokens=8000)
        assert config.enabled is True
        assert config.top_k == 25
        assert config.min_score == 0.3

    def test_rag_config_rejects_top_k_zero(self):
        with pytest.raises(Exception):
            RAGConfig(top_k=0)

    def test_rag_config_rejects_top_k_over_100(self):
        with pytest.raises(Exception):
            RAGConfig(top_k=101)

    def test_rag_config_rejects_negative_min_score(self):
        with pytest.raises(Exception):
            RAGConfig(min_score=-0.1)

    def test_rag_config_rejects_min_score_over_1(self):
        with pytest.raises(Exception):
            RAGConfig(min_score=1.1)

    def test_rag_config_rejects_context_tokens_below_100(self):
        with pytest.raises(Exception):
            RAGConfig(context_max_tokens=50)


# ===========================================================================
# WorkflowDefinition with RAGConfig
# ===========================================================================

class TestWorkflowDefinitionRAGConfig:
    """WorkflowDefinition should carry rag_config."""

    def test_workflow_definition_defaults_rag_config_disabled(self):
        defn = WorkflowDefinition(
            name="test",
            vertical="test",
            steps=[{"agent": "classifier", "config": {}}],
        )
        assert defn.rag_config.enabled is False

    def test_workflow_definition_accepts_custom_rag_config(self):
        defn = WorkflowDefinition(
            name="test",
            vertical="test",
            steps=[{"agent": "classifier", "config": {}}],
            rag_config=RAGConfig(enabled=True, top_k=20),
        )
        assert defn.rag_config.enabled is True
        assert defn.rag_config.top_k == 20


# ===========================================================================
# Parser rag_config support
# ===========================================================================

class TestParserRAGConfig:
    """Parser must parse rag_config from YAML."""

    @pytest.fixture
    def parser(self):
        from app.features.agents.orchestrator.parser import WorkflowDefinitionParser
        return WorkflowDefinitionParser(definitions_path="/tmp/nonexistent")

    def test_parser_parses_rag_config_from_yaml(self, parser):
        yaml_content = """
name: test_rag
vertical: test
steps:
  - agent: retriever
    name: retrieve
    config: {}
  - agent: extractor
    name: extract
    config:
      use_rag_context: true
rag_config:
  enabled: true
  top_k: 20
  rerank: false
  min_score: 0.3
  context_max_tokens: 8000
"""
        defn = parser.parse(yaml_content)
        assert defn.rag_config.enabled is True
        assert defn.rag_config.top_k == 20
        assert defn.rag_config.rerank is False
        assert defn.rag_config.context_max_tokens == 8000

    def test_parser_defaults_rag_config_when_missing(self, parser):
        yaml_content = """
name: test_no_rag
vertical: test
steps:
  - agent: classifier
    name: classify
    config: {}
"""
        defn = parser.parse(yaml_content)
        assert defn.rag_config.enabled is False

    def test_parser_accepts_retriever_as_valid_agent(self, parser):
        yaml_content = """
name: test_retriever
vertical: test
steps:
  - agent: retriever
    name: retrieve
    config: {}
"""
        defn = parser.parse(yaml_content)
        assert defn.steps[0].agent == "retriever"

    def test_parser_rejects_invalid_rag_config(self, parser):
        from app.features.agents.exceptions import AgentConfigError
        yaml_content = """
name: test_bad_rag
vertical: test
steps:
  - agent: classifier
    name: classify
    config: {}
rag_config:
  enabled: true
  top_k: 999
"""
        with pytest.raises(AgentConfigError, match="rag_config"):
            parser.parse(yaml_content)


# ===========================================================================
# Generator RAG context
# ===========================================================================

class TestGeneratorRAGContext:
    """Generator A5 must inject RAG context into output when enabled."""

    @pytest.fixture
    def mock_llm(self):
        provider = AsyncMock()
        provider.generate = AsyncMock(return_value=MagicMock(
            content="# Summary\n\nPatient Jane Doe has acute bronchitis."
        ))
        return provider

    @pytest.fixture
    def mock_template_renderer(self):
        renderer = MagicMock()
        renderer.render = MagicMock(return_value="Generate summary for patient")
        return renderer

    @pytest.fixture
    def mock_circuit_breaker(self):
        cb = MagicMock()
        cb.is_open = False
        cb.should_allow_request = MagicMock(return_value=True)
        cb.record_success = MagicMock()
        cb.record_failure = MagicMock()
        return cb

    @pytest.fixture
    def generator(self, mock_llm, mock_template_renderer, mock_circuit_breaker):
        from app.features.agents.core.generator import OutputGeneratorAgent
        return OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=mock_template_renderer,
            circuit_breaker=mock_circuit_breaker,
        )

    @pytest.mark.asyncio
    async def test_generator_prepends_rag_context_to_prompt(
        self, generator, mock_llm
    ):
        """When use_rag_context=true and _rag_context in state, LLM sees source material."""
        config = {"document_id": "doc-1", "format": "markdown", "use_rag_context": True}
        state = {
            "query": "Summarize",
            "_rag_context": SAMPLE_RAG_CONTEXT,
            "extract": {"entities": []},
        }

        await generator.execute(config, state, "org-1")

        call_args = mock_llm.generate.call_args
        messages = call_args.args[0]
        user_content = messages[1].content
        assert "Source Material" in user_content

    @pytest.mark.asyncio
    async def test_generator_skips_rag_when_not_configured(
        self, generator, mock_llm
    ):
        """Without use_rag_context, no RAG preamble."""
        config = {"document_id": "doc-1", "format": "markdown"}
        state = {
            "query": "Summarize",
            "_rag_context": SAMPLE_RAG_CONTEXT,
            "extract": {"entities": []},
        }

        await generator.execute(config, state, "org-1")

        call_args = mock_llm.generate.call_args
        messages = call_args.args[0]
        user_content = messages[1].content
        assert "Source Material" not in user_content

    @pytest.mark.asyncio
    async def test_generator_graceful_when_rag_context_missing(
        self, generator, mock_llm
    ):
        """use_rag_context=true but no _rag_context in state should not crash."""
        config = {"document_id": "doc-1", "format": "markdown", "use_rag_context": True}
        state = {"query": "Summarize"}

        result = await generator.execute(config, state, "org-1")
        assert "content" in result

    @pytest.mark.asyncio
    async def test_generator_build_variables_includes_rag_when_enabled(
        self, generator
    ):
        """_build_variables should inject rag_context, rag_chunks, rag_stats."""
        state = {"query": "test", "extract": {}, "_rag_context": SAMPLE_RAG_CONTEXT}
        config = {"use_rag_context": True}
        variables = generator._build_variables(state, config)
        assert "rag_context" in variables
        assert "rag_chunks" in variables
        assert "rag_stats" in variables

    @pytest.mark.asyncio
    async def test_generator_build_variables_excludes_rag_when_disabled(
        self, generator
    ):
        """Without use_rag_context, no rag_ variables."""
        state = {"query": "test", "extract": {}, "_rag_context": SAMPLE_RAG_CONTEXT}
        config = {}
        variables = generator._build_variables(state, config)
        assert "rag_context" not in variables

    @pytest.mark.asyncio
    async def test_generator_llm_grounding_instruction_when_rag(
        self, generator, mock_llm
    ):
        """System prompt should include grounding instruction when RAG active."""
        config = {"document_id": "doc-1", "format": "markdown", "use_rag_context": True}
        state = {
            "query": "Summarize",
            "_rag_context": SAMPLE_RAG_CONTEXT,
        }

        await generator.execute(config, state, "org-1")

        call_args = mock_llm.generate.call_args
        messages = call_args.args[0]
        system_content = messages[0].content
        assert "source material" in system_content.lower()


# ===========================================================================
# Extractor RAG context
# ===========================================================================

class TestExtractorRAGContext:
    """Extractor A2 must use RAG chunks when use_rag_context is enabled."""

    @pytest.fixture
    def mock_llm(self):
        provider = AsyncMock()
        provider.generate = AsyncMock(return_value=MagicMock(
            content='{"medications": [{"name": "Amoxicillin"}]}'
        ))
        return provider

    @pytest.fixture
    def mock_intelligence_service(self):
        service = AsyncMock()
        service.extract_entities = AsyncMock(return_value=MagicMock(
            entities=[]
        ))
        service.extract_form_fields = AsyncMock(return_value=MagicMock(
            fields=[]
        ))
        return service

    @pytest.fixture
    def mock_chunk_repo(self):
        repo = AsyncMock()
        repo.get_by_document = AsyncMock(return_value=([], 0))
        return repo

    @pytest.fixture
    def mock_circuit_breaker(self):
        cb = MagicMock()
        cb.is_open = False
        cb.should_allow_request = MagicMock(return_value=True)
        cb.record_success = MagicMock()
        cb.record_failure = MagicMock()
        return cb

    @pytest.fixture
    def extractor(self, mock_intelligence_service, mock_llm, mock_chunk_repo, mock_circuit_breaker):
        from app.features.agents.core.extractor import StructuredExtractorAgent
        return StructuredExtractorAgent(
            intelligence_service=mock_intelligence_service,
            llm_provider=mock_llm,
            chunk_repo=mock_chunk_repo,
            circuit_breaker=mock_circuit_breaker,
        )

    @pytest.mark.asyncio
    async def test_extractor_uses_rag_chunks_when_enabled(
        self, extractor, mock_chunk_repo
    ):
        """When use_rag_context=true and _rag_context in state, skip DB load."""
        config = {"document_id": "doc-1", "use_rag_context": True}
        state = {
            "query": "Extract medications",
            "user_id": "user-1",
            "_rag_context": SAMPLE_RAG_CONTEXT,
        }

        await extractor.execute(config, state, "org-1")

        # Should NOT call chunk_repo since RAG chunks are used
        mock_chunk_repo.get_by_document.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_extractor_falls_back_to_db_when_rag_missing(
        self, extractor, mock_chunk_repo
    ):
        """use_rag_context=true but no _rag_context should fall back to DB."""
        config = {"document_id": "doc-1", "use_rag_context": True}
        state = {
            "query": "Extract medications",
            "user_id": "user-1",
        }

        await extractor.execute(config, state, "org-1")

        mock_chunk_repo.get_by_document.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_extractor_uses_db_when_rag_not_configured(
        self, extractor, mock_chunk_repo
    ):
        """Without use_rag_context, always load from DB."""
        config = {"document_id": "doc-1"}
        state = {
            "query": "Extract",
            "user_id": "user-1",
            "_rag_context": SAMPLE_RAG_CONTEXT,
        }

        await extractor.execute(config, state, "org-1")

        mock_chunk_repo.get_by_document.assert_awaited_once()

    def test_extractor_deserialize_rag_chunks(self, extractor):
        """_deserialize_rag_chunks should convert dicts to namespace objects."""
        chunks_data = [
            {"content": "test content", "metadata": {"key": "val"}, "chunk_id": "c1", "document_id": "d1"},
        ]
        result = extractor._deserialize_rag_chunks(chunks_data)
        assert len(result) == 1
        assert result[0].content == "test content"
        assert result[0].chunk_id == "c1"


# ===========================================================================
# Orchestrator RAG context propagation
# ===========================================================================

class TestOrchestratorRAGPropagation:
    """Orchestrator must propagate _rag_context from retriever to state."""

    @pytest.fixture
    def mock_registry(self):
        registry = MagicMock()

        # Retriever agent returns _rag_context
        retriever_agent = AsyncMock()
        retriever_agent.execute = AsyncMock(return_value={
            "_rag_context": SAMPLE_RAG_CONTEXT,
        })

        # Extractor agent returns entities
        extractor_agent = AsyncMock()
        extractor_agent.execute = AsyncMock(return_value={
            "entities": [{"type": "PERSON", "value": "Jane Doe"}],
        })

        # Generator agent returns content
        generator_agent = AsyncMock()
        generator_agent.execute = AsyncMock(return_value={
            "content": "Summary output",
            "format": "markdown",
        })

        def get_agent(name):
            return {
                "retriever": retriever_agent,
                "extractor": extractor_agent,
                "generator": generator_agent,
            }[name]

        registry.get = MagicMock(side_effect=get_agent)
        return registry

    @pytest.fixture
    def mock_parser(self):
        """Parser that returns a 3-step workflow with retriever."""
        from app.features.agents.schemas import (
            WorkflowDefinition, WorkflowStep, WorkflowTransition, RAGConfig,
        )
        defn = WorkflowDefinition(
            name="test_rag_workflow",
            vertical="test",
            steps=[
                WorkflowStep(
                    agent="retriever", name="retrieve", config={},
                    transitions=[WorkflowTransition(default="extract")],
                ),
                WorkflowStep(
                    agent="extractor", name="extract",
                    config={"document_id": "doc-1", "use_rag_context": True},
                    transitions=[WorkflowTransition(default="generate")],
                ),
                WorkflowStep(
                    agent="generator", name="generate",
                    config={"document_id": "doc-1", "format": "markdown", "use_rag_context": True},
                ),
            ],
            rag_config=RAGConfig(enabled=True),
        )
        parser = MagicMock()
        parser.load_by_name = MagicMock(return_value=defn)
        return parser

    @pytest.fixture
    def orchestrator(self, mock_registry, mock_parser):
        from app.features.agents.orchestrator.orchestrator import WorkflowOrchestrator
        return WorkflowOrchestrator(
            registry=mock_registry,
            parser=mock_parser,
            execution_repo=AsyncMock(
                get_by_idempotency_key=AsyncMock(return_value=None),
                create=AsyncMock(return_value=MagicMock(id="exec-1")),
                update_status=AsyncMock(),
                update_checkpoint=AsyncMock(),
                get_by_id=AsyncMock(return_value=MagicMock(status="running")),
                count_by_ids_and_org=AsyncMock(return_value=1),
            ),
            quota_manager=AsyncMock(check_and_consume=AsyncMock(return_value=True)),
            event_bus=AsyncMock(publish_async=AsyncMock()),
            branch_engine=MagicMock(evaluate=MagicMock(return_value=None)),
            circuit_breaker=MagicMock(
                should_allow_request=MagicMock(return_value=True),
                record_success=MagicMock(),
                record_failure=MagicMock(),
            ),
            doc_repo=AsyncMock(count_by_ids_and_org=AsyncMock(return_value=1)),
        )

    @pytest.mark.asyncio
    async def test_orchestrator_propagates_rag_context_to_state(
        self, orchestrator, mock_registry
    ):
        """After retriever step, _rag_context must be in state for downstream agents."""
        result = await orchestrator.execute(
            "test_rag_workflow", "Summarize", ["doc-1"], "org-1", "user-1"
        )

        # Extractor should have received state with _rag_context
        extractor_agent = mock_registry.get("extractor")
        call_args = extractor_agent.execute.call_args
        state_dict = call_args.args[1]  # second positional arg is state dict
        assert "_rag_context" in state_dict

    @pytest.mark.asyncio
    async def test_orchestrator_completes_rag_workflow(
        self, orchestrator
    ):
        """Full RAG workflow should complete successfully."""
        result = await orchestrator.execute(
            "test_rag_workflow", "Summarize", ["doc-1"], "org-1", "user-1"
        )

        assert result["status"] == "completed"
        assert result["steps_completed"] == 3


# ===========================================================================
# Agent Retriever Graph Expansion
# ===========================================================================

class TestAgentRetrieverGraphExpansion:
    """Agent retriever should include graph_retriever when enable_graph_rag is True."""

    def test_agent_retriever_includes_graph_retriever_when_enabled(self):
        """Retriever accepts GraphRAGRetriever for agent graph expansion."""
        from app.features.knowledge_graph.retrieval.graph_retriever import (
            GraphRAGRetriever,
        )
        from app.business.rag.pipeline.retriever import Retriever

        graph_retriever = GraphRAGRetriever(
            entity_detector=AsyncMock(),
            hop_depth=2,
            max_results=20,
            score_discount=0.9,
            timeout_ms=500,
        )
        retriever = Retriever(
            search_service=AsyncMock(),
            graph_retriever=graph_retriever,
        )
        assert retriever._graph_retriever is not None
        assert isinstance(retriever._graph_retriever, GraphRAGRetriever)
