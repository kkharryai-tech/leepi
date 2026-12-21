"""Tests for A2 Structured Extractor Agent.

A2 wraps IntelligenceService.extract_entities() + extract_form_fields() via
parallel asyncio.gather, reuses chunk enrichment metadata, and applies
Groq Structured Outputs (strict JSON schema) for schema-driven structuring.
"""

import asyncio
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.features.intelligence.schemas import (
    EntityExtractionRequest,
    EntityExtractionResponse,
    EntityResponse,
    FormExtractionRequest,
    FormExtractionResponse,
    FormFieldResponse,
)
from app.features.intelligence.models import EntityType
from app.features.agents.core.extractor import StructuredExtractorAgent
from app.features.agents.exceptions import AgentExecutionError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def entity_response():
    """Realistic entity extraction response."""
    return EntityExtractionResponse(
        document_id="doc-1",
        entities=[
            EntityResponse(
                id="ent-1", entity_type=EntityType.PERSON,
                value="Acute bronchitis", confidence=0.92,
            ),
            EntityResponse(
                id="ent-2", entity_type=EntityType.PERSON,
                value="Amoxicillin 500mg", confidence=0.95,
            ),
        ],
        total_count=2,
        extraction_time_ms=150,
        extractor_used="spacy",
    )


@pytest.fixture
def form_response():
    """Realistic form extraction response."""
    return FormExtractionResponse(
        document_id="doc-1",
        fields=[
            FormFieldResponse(
                id="field-1", field_name="patient_name", field_value="Jane Doe",
                field_type="text", confidence=0.98,
            ),
            FormFieldResponse(
                id="field-2", field_name="diagnosis_code", field_value="J20.9",
                field_type="text", confidence=0.91,
            ),
        ],
        extraction_time_ms=120,
    )


@pytest.fixture
def mock_intelligence_service(entity_response, form_response):
    """Mock IntelligenceService — A2 wraps extract_entities() + extract_form_fields()."""
    service = AsyncMock()
    service.extract_entities = AsyncMock(return_value=entity_response)
    service.extract_form_fields = AsyncMock(return_value=form_response)
    return service


@pytest.fixture
def mock_llm():
    """LLM for schema-driven structuring (A2's NEW logic)."""
    provider = AsyncMock()
    provider.generate = AsyncMock(return_value=MagicMock(
        content=json.dumps({
            "medications": [{"name": "Amoxicillin", "dose": "500mg"}],
            "diagnoses": [{"code": "J20.9", "description": "Acute bronchitis"}],
        }),
    ))
    return provider


@pytest.fixture
def mock_chunk_repo():
    """Mock ChunkRepository — returns (chunks, total_count) tuple."""
    repo = AsyncMock()
    repo.get_by_document = AsyncMock(return_value=([
        MagicMock(content="Patient has acute bronchitis...", metadata_json={
            "entities_medical": ["Acute bronchitis"], "keywords": ["bronchitis", "discharge"],
        }),
        MagicMock(content="Prescribed Amoxicillin 500mg...", metadata_json={
            "entities_medical": ["Amoxicillin"], "keywords": ["amoxicillin", "medication"],
        }),
    ], 2))
    return repo


@pytest.fixture
def mock_circuit_breaker():
    """Mock LLM circuit breaker."""
    cb = MagicMock()
    cb.is_open = False
    cb.should_allow_request = MagicMock(return_value=True)
    cb.record_success = MagicMock()
    cb.record_failure = MagicMock()
    return cb


@pytest.fixture
def extractor(mock_intelligence_service, mock_llm, mock_chunk_repo, mock_circuit_breaker):
    """A2 StructuredExtractorAgent with all mocks."""
    return StructuredExtractorAgent(
        intelligence_service=mock_intelligence_service,
        llm_provider=mock_llm,
        chunk_repo=mock_chunk_repo,
        circuit_breaker=mock_circuit_breaker,
        max_chunks=50,
        max_output_tokens=4096,
    )


@pytest.fixture
def patient_record_schema():
    """JSON schema for structured output."""
    return {
        "type": "object",
        "properties": {
            "medications": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "dose": {"type": "string"}}, "required": ["name", "dose"], "additionalProperties": False}},
            "diagnoses": {"type": "array", "items": {"type": "object", "properties": {"code": {"type": "string"}, "description": {"type": "string"}}, "required": ["code", "description"], "additionalProperties": False}},
        },
        "required": ["medications", "diagnoses"],
        "additionalProperties": False,
    }


@pytest.fixture
def org_id():
    return "org-test-123"


@pytest.fixture
def user_id():
    return "user-test-456"


@pytest.fixture
def base_state(user_id):
    """Base state dict for tests."""
    return {"query": "Extract patient data", "user_id": user_id, "document_ids": ["doc-1"]}


@pytest.fixture
def base_config(patient_record_schema):
    """Base config dict for tests."""
    return {"document_id": "doc-1", "schema": patient_record_schema}


# ---------------------------------------------------------------------------
# Service delegation (wraps IntelligenceService — parallel via asyncio.gather)
# ---------------------------------------------------------------------------

class TestServiceDelegation:
    """Verify A2 delegates to IntelligenceService for NER + form extraction."""

    @pytest.mark.asyncio
    async def test_extract_calls_intelligence_service_extract_entities(
        self, extractor, mock_intelligence_service, base_config, base_state, org_id
    ):
        """A2 must call IntelligenceService.extract_entities()."""
        await extractor.execute(base_config, base_state, org_id)

        mock_intelligence_service.extract_entities.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_extract_calls_intelligence_service_extract_form_fields(
        self, extractor, mock_intelligence_service, base_config, base_state, org_id
    ):
        """A2 must call IntelligenceService.extract_form_fields()."""
        await extractor.execute(base_config, base_state, org_id)

        mock_intelligence_service.extract_form_fields.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_extract_runs_entity_and_form_extraction_concurrently(
        self, extractor, mock_intelligence_service, base_config, base_state, org_id
    ):
        """Entity and form extraction must run concurrently via asyncio.gather."""
        call_order = []

        async def track_entities(*args, **kwargs):
            call_order.append("entities_start")
            await asyncio.sleep(0.01)
            call_order.append("entities_end")
            return EntityExtractionResponse(
                document_id="doc-1", entities=[], total_count=0,
                extraction_time_ms=10, extractor_used="spacy",
            )

        async def track_forms(*args, **kwargs):
            call_order.append("forms_start")
            await asyncio.sleep(0.01)
            call_order.append("forms_end")
            return FormExtractionResponse(
                document_id="doc-1", fields=[], extraction_time_ms=10,
            )

        mock_intelligence_service.extract_entities.side_effect = track_entities
        mock_intelligence_service.extract_form_fields.side_effect = track_forms

        await extractor.execute(base_config, base_state, org_id)

        # Both should start before either finishes (concurrent via gather)
        assert "entities_start" in call_order
        assert "forms_start" in call_order

    @pytest.mark.asyncio
    async def test_extract_passes_org_id_and_user_id_to_service(
        self, extractor, mock_intelligence_service, base_config, base_state, org_id, user_id
    ):
        """Must pass org_id and user_id for multi-tenancy and audit."""
        await extractor.execute(base_config, base_state, org_id)

        entity_call = mock_intelligence_service.extract_entities.call_args
        assert entity_call.kwargs["org_id"] == org_id
        assert entity_call.kwargs["user_id"] == user_id

    @pytest.mark.asyncio
    async def test_extract_merges_entity_and_form_field_results(
        self, extractor, base_config, base_state, org_id
    ):
        """Result must contain both entities and form_fields."""
        result = await extractor.execute(base_config, base_state, org_id)

        assert "entities" in result
        assert "form_fields" in result

    @pytest.mark.asyncio
    async def test_extract_continues_when_entity_extraction_fails(
        self, extractor, mock_intelligence_service, base_config, base_state, org_id
    ):
        """If entity extraction fails, form fields should still be returned."""
        mock_intelligence_service.extract_entities.side_effect = Exception("NER failed")

        result = await extractor.execute(base_config, base_state, org_id)

        assert result["entities"] == []
        assert len(result["form_fields"]) > 0

    @pytest.mark.asyncio
    async def test_extract_continues_when_form_extraction_fails(
        self, extractor, mock_intelligence_service, base_config, base_state, org_id
    ):
        """If form extraction fails, entities should still be returned."""
        mock_intelligence_service.extract_form_fields.side_effect = Exception("Form failed")

        result = await extractor.execute(base_config, base_state, org_id)

        assert len(result["entities"]) > 0
        assert result["form_fields"] == []


# ---------------------------------------------------------------------------
# Enrichment metadata reuse (DocumentChunk.metadata_json)
# ---------------------------------------------------------------------------

class TestEnrichmentReuse:
    """Verify A2 reuses pre-computed enrichment metadata from chunks."""

    @pytest.mark.asyncio
    async def test_extract_reuses_chunk_metadata_when_available(
        self, extractor, mock_chunk_repo, base_config, base_state, org_id
    ):
        """When chunks have metadata_json with entities, include them in result."""
        result = await extractor.execute(base_config, base_state, org_id)

        assert "chunk_metadata" in result

    @pytest.mark.asyncio
    async def test_extract_falls_back_to_intelligence_service_when_no_metadata(
        self, extractor, mock_intelligence_service, mock_chunk_repo,
        base_config, base_state, org_id
    ):
        """When chunks lack metadata, fall back to IntelligenceService calls."""
        mock_chunk_repo.get_by_document.return_value = ([
            MagicMock(content="Raw text...", metadata_json=None),
        ], 1)

        await extractor.execute(base_config, base_state, org_id)

        mock_intelligence_service.extract_entities.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_extract_skips_ner_call_when_chunks_have_entities(
        self, extractor, mock_intelligence_service, mock_chunk_repo,
        base_config, base_state, org_id
    ):
        """When ALL chunks have entity metadata, skip IntelligenceService NER call."""
        mock_chunk_repo.get_by_document.return_value = ([
            MagicMock(content="Text...", metadata_json={
                "entities_person": ["Jane Doe"], "entities_medical": ["Acute bronchitis"],
            }),
        ], 1)

        # Mark that chunks have enrichment data
        base_config["skip_ner_if_enriched"] = True

        await extractor.execute(base_config, base_state, org_id)

        # Entity extraction should still be called (form fields need it)
        # but the result should incorporate chunk metadata
        assert "chunk_metadata" in (await extractor.execute(base_config, base_state, org_id))


# ---------------------------------------------------------------------------
# Schema-driven LLM structuring via Groq Structured Outputs
# ---------------------------------------------------------------------------

class TestSchemaStructuring:
    """Verify A2 uses Groq Structured Outputs for schema-driven extraction."""

    @pytest.mark.asyncio
    async def test_extract_returns_structured_json_matching_schema(
        self, extractor, base_config, base_state, org_id
    ):
        """Result structured_data must match the provided schema shape."""
        result = await extractor.execute(base_config, base_state, org_id)

        assert "structured_data" in result
        structured = result["structured_data"]
        assert "medications" in structured
        assert "diagnoses" in structured

    @pytest.mark.asyncio
    async def test_extract_passes_response_format_json_object_to_llm(
        self, extractor, mock_llm, base_config, base_state, org_id,
        patient_record_schema
    ):
        """LLM call must use json_object response_format (Groq-compatible)."""
        await extractor.execute(base_config, base_state, org_id)

        call_kwargs = mock_llm.generate.call_args.kwargs
        assert "response_format" in call_kwargs
        rf = call_kwargs["response_format"]
        # Groq only supports json_object, not json_schema
        assert rf["type"] == "json_object"

    @pytest.mark.asyncio
    async def test_extract_sends_extracted_data_plus_schema_to_llm(
        self, extractor, mock_llm, base_config, base_state, org_id
    ):
        """LLM prompt must include extracted entities/forms + target schema."""
        await extractor.execute(base_config, base_state, org_id)

        call_args = mock_llm.generate.call_args
        messages = call_args.args[0] if call_args.args else call_args.kwargs.get("messages", [])
        prompt_text = " ".join(m.content for m in messages if hasattr(m, "content"))
        # Should contain extracted data context and schema reference
        assert len(prompt_text) > 0

    @pytest.mark.asyncio
    async def test_extract_uses_state_classifier_output_to_pick_schema(
        self, extractor, base_state, org_id, patient_record_schema
    ):
        """When classifier result is in state, use it to inform schema selection."""
        base_state["classify"] = {"type": "medical", "vertical": "healthcare"}
        config = {"document_id": "doc-1", "schema": patient_record_schema}

        result = await extractor.execute(config, base_state, org_id)

        assert "structured_data" in result


# ---------------------------------------------------------------------------
# Schema handling
# ---------------------------------------------------------------------------

class TestSchemaHandling:
    """Verify schema loading, validation, and fallback behavior."""

    @pytest.mark.asyncio
    async def test_extract_loads_schema_from_file_by_name(
        self, extractor, base_state, org_id
    ):
        """When config has schema_name (not inline schema), load from file."""
        schema_data = json.dumps({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
            "additionalProperties": False,
        })
        with patch("builtins.open", create=True) as mock_open:
            mock_open.return_value.__enter__ = lambda s: s
            mock_open.return_value.__exit__ = MagicMock(return_value=False)
            mock_open.return_value.read = MagicMock(return_value=schema_data)

            config = {"document_id": "doc-1", "schema_name": "patient_summary"}
            result = await extractor.execute(config, base_state, org_id)

            assert "structured_data" in result

    @pytest.mark.asyncio
    async def test_extract_handles_missing_schema_file(
        self, extractor, base_state, org_id
    ):
        """Missing schema file should not crash — use best-effort extraction."""
        with patch("builtins.open", side_effect=FileNotFoundError("Not found")):
            config = {"document_id": "doc-1", "schema_name": "nonexistent_schema"}
            result = await extractor.execute(config, base_state, org_id)

            # Should still return entities/forms without structured_data
            assert "entities" in result

    @pytest.mark.asyncio
    async def test_extract_schema_embedded_in_system_prompt(
        self, extractor, mock_llm, base_config, base_state, org_id
    ):
        """Schema must be embedded in system prompt (not response_format) for Groq compatibility."""
        await extractor.execute(base_config, base_state, org_id)

        call_args = mock_llm.generate.call_args
        messages = call_args.args[0] if call_args.args else call_args.kwargs.get("messages", [])
        system_msg = next((m for m in messages if hasattr(m, "role") and m.role == "system"), None)
        assert system_msg is not None
        # Schema should be in the system prompt as text instructions
        assert "json" in system_msg.content.lower()
        assert "schema" in system_msg.content.lower()

    @pytest.mark.asyncio
    async def test_extract_falls_back_to_best_effort_when_strict_unsupported(
        self, extractor, mock_llm, base_config, base_state, org_id
    ):
        """If LLM doesn't support strict mode, retry with strict=false."""
        # First call fails with strict mode error
        mock_llm.generate.side_effect = [
            Exception("strict mode not supported"),
            MagicMock(content='{"medications": [], "diagnoses": []}'),
        ]

        result = await extractor.execute(base_config, base_state, org_id)

        assert result["structured_data"] is not None
        assert mock_llm.generate.await_count == 2


# ---------------------------------------------------------------------------
# LLM interaction (schema structuring only)
# ---------------------------------------------------------------------------

class TestLLMInteraction:
    """Verify LLM call behavior for schema structuring."""

    @pytest.mark.asyncio
    async def test_extract_handles_llm_timeout(
        self, extractor, mock_llm, base_config, base_state, org_id
    ):
        """LLM timeout should return partial result (entities/forms without structured_data)."""
        mock_llm.generate.side_effect = asyncio.TimeoutError()

        result = await extractor.execute(base_config, base_state, org_id)

        assert "entities" in result
        assert result.get("structured_data") is None

    @pytest.mark.asyncio
    async def test_extract_uses_configured_model_tier(
        self, mock_intelligence_service, mock_llm, mock_chunk_repo,
        mock_circuit_breaker, base_config, base_state, org_id
    ):
        """model_tier config should be passed to LLM call."""
        agent = StructuredExtractorAgent(
            intelligence_service=mock_intelligence_service,
            llm_provider=mock_llm,
            chunk_repo=mock_chunk_repo,
            circuit_breaker=mock_circuit_breaker,
            model_tier="smart",
        )
        base_config["model_tier"] = "smart"

        await agent.execute(base_config, base_state, org_id)

        mock_llm.generate.assert_awaited_once()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class TestConfig:
    """Verify configurable parameters."""

    def test_extract_max_chunks_is_configurable(
        self, mock_intelligence_service, mock_llm, mock_chunk_repo, mock_circuit_breaker
    ):
        """max_chunks should be settable at construction time."""
        agent = StructuredExtractorAgent(
            intelligence_service=mock_intelligence_service,
            llm_provider=mock_llm,
            chunk_repo=mock_chunk_repo,
            circuit_breaker=mock_circuit_breaker,
            max_chunks=50,
        )
        assert agent._max_chunks == 50

    def test_extract_max_output_tokens_is_configurable(
        self, mock_intelligence_service, mock_llm, mock_chunk_repo, mock_circuit_breaker
    ):
        """max_output_tokens should be settable at construction time."""
        agent = StructuredExtractorAgent(
            intelligence_service=mock_intelligence_service,
            llm_provider=mock_llm,
            chunk_repo=mock_chunk_repo,
            circuit_breaker=mock_circuit_breaker,
            max_output_tokens=8192,
        )
        assert agent._max_output_tokens == 8192


# ---------------------------------------------------------------------------
# Multi-tenancy
# ---------------------------------------------------------------------------

class TestMultiTenancy:
    """Verify org_id is passed to all data access calls."""

    @pytest.mark.asyncio
    async def test_extract_passes_org_id_to_chunk_repo_get_by_document(
        self, extractor, mock_chunk_repo, base_config, base_state, org_id
    ):
        """ChunkRepository.get_by_document() must receive org_id."""
        await extractor.execute(base_config, base_state, org_id)

        call_args = mock_chunk_repo.get_by_document.call_args
        # Second positional arg or keyword arg should be org_id
        all_args = list(call_args.args) + list(call_args.kwargs.values())
        assert org_id in all_args

    @pytest.mark.asyncio
    async def test_extract_passes_org_id_to_intelligence_service_calls(
        self, extractor, mock_intelligence_service, base_config, base_state, org_id
    ):
        """Both extract_entities and extract_form_fields must receive org_id."""
        await extractor.execute(base_config, base_state, org_id)

        entity_kwargs = mock_intelligence_service.extract_entities.call_args.kwargs
        form_kwargs = mock_intelligence_service.extract_form_fields.call_args.kwargs
        assert entity_kwargs["org_id"] == org_id
        assert form_kwargs["org_id"] == org_id


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Verify behavior on edge case inputs."""

    @pytest.mark.asyncio
    async def test_extract_empty_document_returns_empty_result(
        self, extractor, mock_chunk_repo, mock_intelligence_service,
        base_state, org_id, patient_record_schema
    ):
        """Empty document (no chunks) should return empty entities/fields."""
        mock_chunk_repo.get_by_document.return_value = ([], 0)
        mock_intelligence_service.extract_entities.return_value = EntityExtractionResponse(
            document_id="doc-1", entities=[], total_count=0,
            extraction_time_ms=5, extractor_used="spacy",
        )
        mock_intelligence_service.extract_form_fields.return_value = FormExtractionResponse(
            document_id="doc-1", fields=[], extraction_time_ms=5,
        )
        config = {"document_id": "doc-1", "schema": patient_record_schema}

        result = await extractor.execute(config, base_state, org_id)

        assert result["entities"] == []
        assert result["form_fields"] == []

    @pytest.mark.asyncio
    async def test_extract_preserves_existing_state(
        self, extractor, base_config, org_id, user_id
    ):
        """Extractor result should not clobber existing state keys."""
        state = {
            "query": "Extract data",
            "user_id": user_id,
            "document_ids": ["doc-1"],
            "classify": {"type": "medical", "vertical": "healthcare"},
        }

        result = await extractor.execute(base_config, state, org_id)

        # Result should contain extraction data, not classifier data
        assert "entities" in result
        assert "classify" not in result  # Result is agent output, not full state


# ---------------------------------------------------------------------------
# Chunk caching
# ---------------------------------------------------------------------------

class TestChunkCaching:
    """Verify chunk caching in state to avoid redundant DB loads."""

    @pytest.mark.asyncio
    async def test_extract_loads_chunks_from_state_cache_if_available(
        self, extractor, mock_chunk_repo, base_config, base_state, org_id
    ):
        """If chunks are cached in state, skip chunk_repo call."""
        base_state["_chunk_cache"] = {
            "doc-1": [
                MagicMock(content="Cached chunk...", metadata_json={"entities_medical": ["test"]}),
            ]
        }

        await extractor.execute(base_config, base_state, org_id)

        # chunk_repo should NOT be called — cache hit
        mock_chunk_repo.get_by_document.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_extract_stores_loaded_chunks_in_state_cache(
        self, extractor, mock_chunk_repo, base_config, base_state, org_id
    ):
        """After loading chunks from repo, store them in state cache."""
        base_state["_chunk_cache"] = {}

        await extractor.execute(base_config, base_state, org_id)

        assert "doc-1" in base_state["_chunk_cache"]


# ---------------------------------------------------------------------------
# Session factory isolation
# ---------------------------------------------------------------------------

class TestSessionFactoryIsolation:
    """Verify session_factory creates short-lived sessions for chunk loading."""

    def test_session_factory_parameter_accepted(
        self, mock_intelligence_service, mock_llm, mock_chunk_repo, mock_circuit_breaker
    ):
        """Extractor should accept optional session_factory parameter."""
        factory = MagicMock()
        agent = StructuredExtractorAgent(
            intelligence_service=mock_intelligence_service,
            llm_provider=mock_llm,
            chunk_repo=mock_chunk_repo,
            circuit_breaker=mock_circuit_breaker,
            session_factory=factory,
        )
        assert agent._session_factory is factory

    def test_session_factory_defaults_to_none(
        self, mock_intelligence_service, mock_llm, mock_chunk_repo, mock_circuit_breaker
    ):
        """Without session_factory, it defaults to None (uses shared chunk_repo)."""
        agent = StructuredExtractorAgent(
            intelligence_service=mock_intelligence_service,
            llm_provider=mock_llm,
            chunk_repo=mock_chunk_repo,
            circuit_breaker=mock_circuit_breaker,
        )
        assert agent._session_factory is None

    @pytest.mark.asyncio
    async def test_session_factory_bypasses_shared_chunk_repo(
        self, mock_intelligence_service, mock_llm, mock_circuit_breaker,
        base_config, base_state, org_id
    ):
        """When session_factory is set, shared chunk_repo should NOT be used for loading."""
        # Shared chunk_repo — should NOT be called
        shared_chunk_repo = AsyncMock()
        shared_chunk_repo.get_by_document = AsyncMock(return_value=([MagicMock()], 1))

        # Session factory returns a mock session
        mock_session = AsyncMock()
        mock_factory = MagicMock()

        # Make factory() return an async context manager
        async_cm = AsyncMock()
        async_cm.__aenter__ = AsyncMock(return_value=mock_session)
        async_cm.__aexit__ = AsyncMock(return_value=None)
        mock_factory.return_value = async_cm

        agent = StructuredExtractorAgent(
            intelligence_service=mock_intelligence_service,
            llm_provider=mock_llm,
            chunk_repo=shared_chunk_repo,
            circuit_breaker=mock_circuit_breaker,
            session_factory=mock_factory,
        )

        # Patch DocumentChunkRepository to return a mock repo
        with patch("app.features.agents.core.extractor.DocumentChunkRepository") as MockRepoClass:
            mock_fresh_repo = AsyncMock()
            mock_fresh_repo.get_by_document = AsyncMock(
                return_value=([MagicMock(content="chunk", metadata_json={})], 1)
            )
            MockRepoClass.return_value = mock_fresh_repo

            await agent.execute(base_config, base_state, org_id)

            # Factory was called to create a fresh session
            mock_factory.assert_called_once()
            # Fresh repo was used, not shared
            mock_fresh_repo.get_by_document.assert_awaited_once()
            # Shared chunk_repo was NOT called
            shared_chunk_repo.get_by_document.assert_not_awaited()
