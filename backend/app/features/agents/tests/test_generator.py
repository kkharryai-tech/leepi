"""Tests for A5 Output Generator Agent.

A5 wraps ITemplateRenderer.render() for Jinja2 prompt rendering,
then sends the rendered prompt to LLM for final output generation.
"""

import asyncio
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.features.agents.core.generator import OutputGeneratorAgent
from app.features.agents.exceptions import AgentExecutionError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_llm():
    """Mock LLM returning a patient summary."""
    provider = AsyncMock()
    provider.generate = AsyncMock(return_value=MagicMock(
        content=(
            "# Patient Summary\n\n"
            "## Demographics\n- Name: Jane Doe\n- DOB: 03/15/1985\n\n"
            "## Diagnoses\n- Acute bronchitis (J20.9)\n\n"
            "## Medications\n- Amoxicillin 500mg TID x 7 days"
        ),
    ))
    return provider


@pytest.fixture
def mock_template_renderer():
    """Mock ITemplateRenderer — wraps existing Jinja2 renderer."""
    renderer = MagicMock()
    renderer.render = MagicMock(return_value=(
        "Generate a patient summary for Jane Doe with diagnoses: "
        "Acute bronchitis (J20.9). Medications: Amoxicillin 500mg."
    ))
    renderer.validate_syntax = MagicMock(return_value=True)
    renderer.extract_variables = MagicMock(return_value=["medications", "diagnoses", "patient_name"])
    return renderer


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
def generator(mock_llm, mock_template_renderer, mock_circuit_breaker):
    """A5 OutputGeneratorAgent with mocks."""
    return OutputGeneratorAgent(
        llm_provider=mock_llm,
        template_renderer=mock_template_renderer,
        circuit_breaker=mock_circuit_breaker,
        max_output_tokens=8192,
    )


@pytest.fixture
def extraction_state():
    """State with previous classifier + extractor results."""
    return {
        "query": "Generate a patient summary",
        "user_id": "user-123",
        "classify": {"type": "medical", "vertical": "healthcare"},
        "extract": {
            "entities": [{"entity_type": "PERSON", "value": "Jane Doe"}],
            "form_fields": [{"field_name": "diagnosis_code", "field_value": "J20.9"}],
            "structured_data": {
                "medications": [{"name": "Amoxicillin", "dose": "500mg"}],
                "diagnoses": [{"code": "J20.9", "description": "Acute bronchitis"}],
            },
        },
    }


@pytest.fixture
def org_id():
    return "org-test-123"


@pytest.fixture
def base_config():
    return {
        "document_id": "doc-1",
        "template_name": "patient_summary",
        "format": "markdown",
    }


# ---------------------------------------------------------------------------
# Template rendering (delegates to ITemplateRenderer)
# ---------------------------------------------------------------------------

class TestTemplateRendering:
    """Verify A5 delegates template rendering to ITemplateRenderer."""

    @pytest.mark.asyncio
    async def test_generate_calls_template_renderer_render(
        self, generator, mock_template_renderer, base_config, extraction_state, org_id
    ):
        """A5 must call ITemplateRenderer.render()."""
        await generator.execute(base_config, extraction_state, org_id)

        mock_template_renderer.render.assert_called_once()

    @pytest.mark.asyncio
    async def test_generate_passes_state_as_template_variables(
        self, generator, mock_template_renderer, base_config, extraction_state, org_id
    ):
        """State data must be passed as template variables for Jinja2 rendering."""
        await generator.execute(base_config, extraction_state, org_id)

        call_args = mock_template_renderer.render.call_args
        # Second argument should be the variables dict
        variables = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get("variables", {})
        assert isinstance(variables, dict)

    @pytest.mark.asyncio
    async def test_generate_loads_template_content_from_file(
        self, generator, mock_template_renderer, extraction_state, org_id
    ):
        """When template_name is given, load template content from file."""
        template_content = "Generate a summary for {{ patient_name }}"
        with patch("builtins.open", create=True) as mock_open:
            mock_open.return_value.__enter__ = lambda s: s
            mock_open.return_value.__exit__ = MagicMock(return_value=False)
            mock_open.return_value.read = MagicMock(return_value=template_content)

            config = {"document_id": "doc-1", "template_name": "patient_summary", "format": "markdown"}
            await generator.execute(config, extraction_state, org_id)

            mock_template_renderer.render.assert_called_once()


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

class TestGeneration:
    """Verify output generation in different formats."""

    @pytest.mark.asyncio
    async def test_generate_returns_formatted_markdown(
        self, generator, base_config, extraction_state, org_id
    ):
        """Result must contain formatted content."""
        result = await generator.execute(base_config, extraction_state, org_id)

        assert "content" in result
        assert len(result["content"]) > 0

    @pytest.mark.asyncio
    async def test_generate_uses_rendered_prompt_as_llm_input(
        self, generator, mock_llm, base_config, extraction_state, org_id
    ):
        """LLM must receive the template-rendered prompt, not raw state."""
        await generator.execute(base_config, extraction_state, org_id)

        mock_llm.generate.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_generate_produces_json_when_format_json(
        self, generator, mock_llm, extraction_state, org_id
    ):
        """When format=json, output should be parseable JSON."""
        mock_llm.generate.return_value = MagicMock(
            content='{"summary": "Patient Jane Doe diagnosed with bronchitis"}'
        )
        config = {"document_id": "doc-1", "template_name": "patient_summary", "format": "json"}

        result = await generator.execute(config, extraction_state, org_id)

        assert result["format"] == "json"

    @pytest.mark.asyncio
    async def test_generate_produces_markdown_when_format_markdown(
        self, generator, base_config, extraction_state, org_id
    ):
        """When format=markdown, output should be markdown content."""
        result = await generator.execute(base_config, extraction_state, org_id)

        assert result["format"] == "markdown"


# ---------------------------------------------------------------------------
# Template handling
# ---------------------------------------------------------------------------

class TestTemplateHandling:
    """Verify template loading and variable filling."""

    @pytest.mark.asyncio
    async def test_generate_loads_template_by_name(
        self, generator, extraction_state, org_id
    ):
        """template_name in config triggers file-based template loading."""
        config = {"document_id": "doc-1", "template_name": "custom_report", "format": "markdown"}

        # Even without real file, generator should use inline fallback
        result = await generator.execute(config, extraction_state, org_id)

        assert "content" in result

    @pytest.mark.asyncio
    async def test_generate_handles_missing_template(
        self, generator, mock_template_renderer, extraction_state, org_id
    ):
        """Missing template should use fallback prompt without crashing."""
        with patch("builtins.open", side_effect=FileNotFoundError("Not found")):
            config = {"document_id": "doc-1", "template_name": "nonexistent", "format": "markdown"}

            result = await generator.execute(config, extraction_state, org_id)

            assert "content" in result

    @pytest.mark.asyncio
    async def test_generate_fills_template_variables_from_state(
        self, generator, mock_template_renderer, base_config, extraction_state, org_id
    ):
        """Template variables should come from accumulated workflow state."""
        await generator.execute(base_config, extraction_state, org_id)

        call_args = mock_template_renderer.render.call_args
        variables = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get("variables", {})
        # Should include data from extract step
        assert "extract" in variables or "classify" in variables


# ---------------------------------------------------------------------------
# LLM interaction
# ---------------------------------------------------------------------------

class TestLLMInteraction:
    """Verify LLM call behavior."""

    @pytest.mark.asyncio
    async def test_generate_sends_rendered_prompt_to_llm(
        self, generator, mock_llm, base_config, extraction_state, org_id
    ):
        """LLM must receive the rendered prompt as user message."""
        await generator.execute(base_config, extraction_state, org_id)

        call_args = mock_llm.generate.call_args
        messages = call_args.args[0] if call_args.args else call_args.kwargs.get("messages", [])
        assert len(messages) >= 1

    @pytest.mark.asyncio
    async def test_generate_handles_llm_timeout(
        self, generator, mock_llm, mock_template_renderer,
        base_config, extraction_state, org_id
    ):
        """LLM timeout should return template-only output without narrative."""
        mock_llm.generate.side_effect = asyncio.TimeoutError()

        result = await generator.execute(base_config, extraction_state, org_id)

        # Should fall back to template-rendered content without LLM enhancement
        assert "content" in result
        assert result.get("llm_enhanced") is False

    @pytest.mark.asyncio
    async def test_generate_respects_max_output_tokens(
        self, mock_llm, mock_template_renderer, mock_circuit_breaker,
        base_config, extraction_state, org_id
    ):
        """max_output_tokens should be passed to LLM generate call."""
        agent = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=mock_template_renderer,
            circuit_breaker=mock_circuit_breaker,
            max_output_tokens=2048,
        )

        await agent.execute(base_config, extraction_state, org_id)

        call_kwargs = mock_llm.generate.call_args.kwargs
        assert call_kwargs.get("max_tokens") == 2048


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestStructuredDataFlattening:
    """Verify _build_variables flattens extractor structured_data for templates.

    Extractor returns {"entities": [...], "form_fields": [...], "structured_data": {...}}.
    Templates expect to access fields at the step-result level (e.g.,
    extract_lease_terms.monthly_rent, not extract_lease_terms.structured_data.monthly_rent).
    _build_variables must promote structured_data fields to top-level of each step result.
    """

    def test_build_variables_flattens_structured_data(
        self, generator
    ):
        """structured_data fields should be accessible at step-result top level."""
        state = {
            "query": "Analyze this lease",
            "extract_lease_terms": {
                "entities": [{"entity_type": "PERSON", "value": "John Smith"}],
                "form_fields": [{"field_name": "rent", "field_value": "2500"}],
                "chunk_metadata": [],
                "structured_data": {
                    "landlord": {"name": "John Smith", "address": "123 Main St"},
                    "tenant": {"name": "Jane Doe", "address": "456 Oak Ave"},
                    "monthly_rent": 2500,
                    "security_deposit": 5000,
                    "term_start": "2026-01-01",
                    "term_end": "2027-01-01",
                },
            },
        }
        config = {"document_id": "doc-1"}

        variables = generator._build_variables(state, config)

        # Template accesses extract_lease_terms.monthly_rent directly
        lease = variables["extract_lease_terms"]
        assert lease["monthly_rent"] == 2500
        assert lease["landlord"]["name"] == "John Smith"
        assert lease["term_start"] == "2026-01-01"

    def test_build_variables_preserves_entities_and_form_fields(
        self, generator
    ):
        """Flattening structured_data must not discard entities/form_fields."""
        state = {
            "query": "Extract invoice",
            "extract_invoice_fields": {
                "entities": [{"entity_type": "ORG", "value": "Acme Corp"}],
                "form_fields": [{"field_name": "total", "field_value": "1500"}],
                "chunk_metadata": [{"page": 1}],
                "structured_data": {
                    "invoice_number": "INV-001",
                    "total_due": 1500.00,
                },
            },
        }
        config = {"document_id": "doc-1"}

        variables = generator._build_variables(state, config)

        inv = variables["extract_invoice_fields"]
        # structured_data fields promoted
        assert inv["invoice_number"] == "INV-001"
        assert inv["total_due"] == 1500.00
        # original keys still present
        assert "entities" in inv
        assert "form_fields" in inv

    def test_build_variables_handles_null_structured_data(
        self, generator
    ):
        """When structured_data is None (schema not found), no crash."""
        state = {
            "query": "Extract something",
            "extract_fields": {
                "entities": [],
                "form_fields": [],
                "chunk_metadata": [],
                "structured_data": None,
            },
        }
        config = {"document_id": "doc-1"}

        variables = generator._build_variables(state, config)

        # Should not crash — step result unchanged
        assert variables["extract_fields"]["entities"] == []
        assert variables["extract_fields"]["structured_data"] is None

    def test_build_variables_handles_non_extractor_steps(
        self, generator
    ):
        """Non-extractor steps (no structured_data key) must pass through unchanged."""
        state = {
            "query": "Check compliance",
            "check_completeness": {
                "items": [{"requirement": "Has title", "status": "pass"}],
                "pass_rate": 0.8,
                "checklist_name": "Contract Completeness",
            },
            "classify_document": {
                "type": "medical",
                "confidence": 0.95,
            },
        }
        config = {"document_id": "doc-1"}

        variables = generator._build_variables(state, config)

        # Checklist and classifier results unchanged
        assert variables["check_completeness"]["pass_rate"] == 0.8
        assert variables["classify_document"]["type"] == "medical"

    def test_build_variables_flattens_multiple_extractors(
        self, generator
    ):
        """Multiple extractor steps should all be flattened independently."""
        state = {
            "query": "Review contract",
            "extract_terms_simple": {
                "entities": [],
                "form_fields": [],
                "chunk_metadata": [],
                "structured_data": {
                    "property_address": "789 Elm St",
                    "purchase_price": 350000,
                },
            },
            "extract_terms_detailed": {
                "entities": [],
                "form_fields": [],
                "chunk_metadata": [],
                "structured_data": {
                    "property_address": "789 Elm St",
                    "purchase_price": 350000,
                    "financing_terms": {"loan_type": "conventional"},
                },
            },
        }
        config = {"document_id": "doc-1"}

        variables = generator._build_variables(state, config)

        assert variables["extract_terms_simple"]["property_address"] == "789 Elm St"
        assert variables["extract_terms_detailed"]["financing_terms"]["loan_type"] == "conventional"


class TestEdgeCases:
    """Verify behavior on edge case inputs."""

    @pytest.mark.asyncio
    async def test_generate_empty_state_produces_minimal_output(
        self, generator, base_config, org_id
    ):
        """Empty state should still produce output (minimal)."""
        empty_state = {"query": "Generate something", "user_id": "user-1"}

        result = await generator.execute(base_config, empty_state, org_id)

        assert "content" in result


# ---------------------------------------------------------------------------
# Metadata-Aware Generator Tests
# ---------------------------------------------------------------------------


class TestMetadataAwareTemplate:
    """Tests for metadata_aware template loading."""

    def test_load_template_metadata_aware(self, generator):
        """template_name='metadata_aware' returns METADATA_AWARE_FALLBACK_PROMPT."""
        from app.features.agents.core.generator import METADATA_AWARE_FALLBACK_PROMPT

        result = generator._load_template("metadata_aware")
        assert result == METADATA_AWARE_FALLBACK_PROMPT
        # Must use Jinja2 syntax ({{ var }}) not Python format strings ({var})
        assert "{{ workflow_intent }}" in result
        assert "{{ rag_context }}" in result
        assert "{{ metadata_summary }}" in result

    def test_metadata_aware_template_renders_via_jinja2(self, generator):
        """Metadata-aware template variables are substituted by Jinja2 renderer."""
        from app.features.agents.core.generator import METADATA_AWARE_FALLBACK_PROMPT
        from app.features.templates.renderer import TemplateRenderer

        renderer = TemplateRenderer(autoescape=False)
        variables = {
            "workflow_intent": "Extract ingredients from recipes",
            "rag_context": "Recipe text here",
            "metadata_summary": "entities_food: chicken, rice",
            "ref_pack_context": "",
            "schema_context": "",
        }
        rendered = renderer.render(METADATA_AWARE_FALLBACK_PROMPT, variables, strict=False)
        assert "Extract ingredients from recipes" in rendered
        assert "Recipe text here" in rendered
        assert "entities_food: chicken, rice" in rendered
        # Must NOT contain raw Jinja2 placeholders
        assert "{{ workflow_intent }}" not in rendered


class TestAggregateChunkMetadata:
    """Tests for _aggregate_chunk_metadata() method."""

    def test_collects_entities(self, generator):
        """Entities from chunk metadata are aggregated by type."""
        chunks = [
            {
                "content": "text",
                "metadata": {
                    "entities_disease": ["hypertension", "diabetes"],
                    "entities_chemical": ["metformin"],
                },
            },
            {
                "content": "more text",
                "metadata": {
                    "entities_disease": ["asthma"],
                    "entities_person": ["Dr. Smith"],
                },
            },
        ]
        result = generator._aggregate_chunk_metadata(chunks)
        assert "hypertension" in result
        assert "diabetes" in result
        assert "metformin" in result
        assert "asthma" in result
        assert "Dr. Smith" in result

    def test_empty_chunks(self, generator):
        """Empty chunks list returns fallback string."""
        result = generator._aggregate_chunk_metadata([])
        assert "no" in result.lower() or "none" in result.lower() or result == ""

    def test_caps_entities_at_20(self, generator):
        """Per-type entity cap at 20."""
        chunks = [
            {
                "content": "text",
                "metadata": {
                    "entities_disease": [f"disease_{i}" for i in range(30)],
                },
            },
        ]
        result = generator._aggregate_chunk_metadata(chunks)
        # Should not contain all 30 diseases
        disease_count = sum(1 for i in range(30) if f"disease_{i}" in result)
        assert disease_count <= 20

    def test_collects_keywords(self, generator):
        """meta_keywords are collected from chunk metadata."""
        chunks = [
            {"content": "text", "metadata": {"meta_keywords": ["cardiology", "treatment"]}},
            {"content": "text", "metadata": {"meta_keywords": ["diagnosis"]}},
        ]
        result = generator._aggregate_chunk_metadata(chunks)
        assert "cardiology" in result
        assert "treatment" in result
        assert "diagnosis" in result


class TestBuildVariablesMetadataAware:
    """Tests for _build_variables() with metadata-aware injections."""

    def test_injects_metadata_summary(self, generator):
        """_build_variables injects metadata_summary when rag chunks have metadata."""
        state = {
            "query": "Analyze documents",
            "_rag_context": {
                "text": "Some context",
                "chunks": [
                    {"content": "text", "metadata": {"entities_disease": ["flu"]}},
                ],
            },
        }
        config = {"use_rag_context": True, "workflow_intent": "Test intent"}
        result = generator._build_variables(state, config)
        assert "metadata_summary" in result
        assert "flu" in result["metadata_summary"]

    def test_injects_workflow_intent_from_config(self, generator):
        """workflow_intent from config is injected."""
        state = {"query": "fallback query", "_rag_context": {"text": "", "chunks": []}}
        config = {"use_rag_context": True, "workflow_intent": "Extract all invoice fields"}
        result = generator._build_variables(state, config)
        assert result["workflow_intent"] == "Extract all invoice fields"

    def test_workflow_intent_fallback_to_query(self, generator):
        """When config has no workflow_intent, falls back to state.query."""
        state = {"query": "Analyze my documents", "_rag_context": {"text": "", "chunks": []}}
        config = {"use_rag_context": True}
        result = generator._build_variables(state, config)
        assert result["workflow_intent"] == "Analyze my documents"

    def test_injects_ref_pack_context(self, generator):
        """Ref pack matches from cross_referencer are injected."""
        state = {
            "query": "Analyze",
            "match_icd10": {
                "matches": [
                    {
                        "entity": "hypertension",
                        "references": [{"content": "I10 - Essential hypertension", "score": 0.94}],
                    },
                ],
            },
            "_rag_context": {"text": "", "chunks": []},
        }
        config = {"use_rag_context": True}
        result = generator._build_variables(state, config)
        assert "ref_pack_context" in result
        assert "hypertension" in result["ref_pack_context"]
        assert "I10" in result["ref_pack_context"]

    def test_no_ref_pack_context_when_absent(self, generator):
        """No ref pack matches → empty string."""
        state = {"query": "Analyze", "_rag_context": {"text": "", "chunks": []}}
        config = {"use_rag_context": True}
        result = generator._build_variables(state, config)
        assert result.get("ref_pack_context", "") == ""


class TestSchemaHint:
    """Tests for schema loading and formatting."""

    def test_load_schema_hint_valid_schema(self, generator):
        """_load_schema_hint loads invoice_fields.json successfully."""
        schema = generator._load_schema_hint("invoice_fields")
        assert schema is not None
        assert "properties" in schema
        assert "invoice_number" in schema["properties"]

    def test_load_schema_hint_missing_schema(self, generator):
        """_load_schema_hint returns None for nonexistent schema."""
        schema = generator._load_schema_hint("nonexistent_schema_xyz")
        assert schema is None

    def test_format_schema_for_prompt_flat_fields(self, generator):
        """_format_schema_for_prompt produces readable field list."""
        schema = {
            "title": "TestSchema",
            "properties": {
                "name": {"type": "string", "description": "Full name"},
                "age": {"type": "number", "description": "Age in years"},
            },
        }
        result = generator._format_schema_for_prompt(schema)
        assert "TestSchema" in result
        assert "**name**" in result
        assert "**age**" in result
        assert "Full name" in result

    def test_format_schema_for_prompt_nested_objects(self, generator):
        """_format_schema_for_prompt walks nested object properties."""
        schema = {
            "title": "Invoice",
            "properties": {
                "vendor": {
                    "type": "object",
                    "description": "Vendor info",
                    "properties": {
                        "name": {"type": "string", "description": "Vendor name"},
                        "address": {"type": "string", "description": "Address"},
                    },
                },
            },
        }
        result = generator._format_schema_for_prompt(schema)
        assert "**vendor**" in result
        assert "**name**" in result
        assert "**address**" in result

    def test_format_schema_for_prompt_array_items(self, generator):
        """_format_schema_for_prompt walks array item properties."""
        schema = {
            "title": "Invoice",
            "properties": {
                "line_items": {
                    "type": "array",
                    "description": "List of items",
                    "items": {
                        "type": "object",
                        "properties": {
                            "description": {"type": "string", "description": "Item desc"},
                            "quantity": {"type": "number", "description": "Qty"},
                        },
                    },
                },
            },
        }
        result = generator._format_schema_for_prompt(schema)
        assert "**line_items**" in result
        assert "**description**" in result
        assert "**quantity**" in result

    def test_build_variables_injects_schema_context(self, generator):
        """schema_hint in config triggers schema loading and prompt injection."""
        state = {"query": "Extract invoice", "_rag_context": {"text": "", "chunks": []}}
        config = {"use_rag_context": True, "schema_hint": "invoice_fields"}
        result = generator._build_variables(state, config)
        assert "schema_context" in result
        assert "invoice_number" in result["schema_context"]

    def test_build_variables_no_schema_context_when_absent(self, generator):
        """No schema_hint → empty string."""
        state = {"query": "Analyze", "_rag_context": {"text": "", "chunks": []}}
        config = {"use_rag_context": True}
        result = generator._build_variables(state, config)
        assert result.get("schema_context", "") == ""


class TestLLMSectionsDefensiveChecks:
    """Tests for _generate_llm_sections handling malformed LLM output."""

    @pytest.mark.asyncio
    async def test_string_items_in_sections_are_filtered(self, generator, mock_llm):
        """LLM returning strings instead of dicts in sections array should not crash."""
        # Simulate LLM returning a list with strings mixed in
        mock_llm.generate = AsyncMock(return_value=MagicMock(
            content='["not a dict", {"type": "text", "title": "Summary", "data": {"content": "hello"}}]'
        ))

        requests = [
            {"id": "s1", "type": "text", "title": "Summary", "order": 1},
        ]
        result = await generator._generate_llm_sections(requests, "Some prompt", use_rag=False)
        # Should not crash — string items filtered, dict item matched
        assert len(result) == 1
        assert result[0]["type"] == "text"

    @pytest.mark.asyncio
    async def test_all_string_items_returns_defaults(self, generator, mock_llm):
        """LLM returning only strings should produce default sections."""
        mock_llm.generate = AsyncMock(return_value=MagicMock(
            content='["just a string", "another string"]'
        ))

        requests = [
            {"id": "s1", "type": "text", "title": "Summary", "order": 1},
        ]
        result = await generator._generate_llm_sections(requests, "Some prompt", use_rag=False)
        assert len(result) == 1
        # Should get default data since no matching dict sections
        assert result[0]["id"] == "s1"
        assert "data" in result[0]

    @pytest.mark.asyncio
    async def test_markdown_fenced_json_is_parsed(self, generator, mock_llm):
        """LLM response wrapped in markdown fences should be parsed correctly."""
        fenced_response = '```json\n[{"type": "table", "title": "Produce", "id": "s1", "order": 1, "data": {"headers": ["Item", "Qty"], "rows": [["Cucumber", "1"]]}}]\n```'
        mock_llm.generate = AsyncMock(return_value=MagicMock(content=fenced_response))

        requests = [
            {"id": "s1", "type": "table", "title": "Produce", "order": 1},
        ]
        result = await generator._generate_llm_sections(requests, "Some prompt", use_rag=False)
        assert len(result) == 1
        assert result[0]["type"] == "table"
        assert result[0]["data"]["headers"] == ["Item", "Qty"]
        assert result[0]["data"]["rows"] == [["Cucumber", "1"]]

    @pytest.mark.asyncio
    async def test_preamble_text_with_json_is_parsed(self, generator, mock_llm):
        """LLM response with preamble text before JSON should be extracted."""
        preamble_response = 'Here are the sections:\n\n[{"type": "text", "title": "Summary", "id": "s1", "order": 1, "data": {"content": "Analysis complete"}}]'
        mock_llm.generate = AsyncMock(return_value=MagicMock(content=preamble_response))

        requests = [
            {"id": "s1", "type": "text", "title": "Summary", "order": 1},
        ]
        result = await generator._generate_llm_sections(requests, "Some prompt", use_rag=False)
        assert len(result) == 1
        assert result[0]["data"]["content"] == "Analysis complete"
