"""Tests for OutputGeneratorAgent structured JSON output path.

Covers _generate_structured_json(), fallback behavior, RAG integration,
and backward compatibility with existing markdown/json formats.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.features.agents.core.generator import OutputGeneratorAgent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_llm() -> AsyncMock:
    """Mock LLM provider with generate() method."""
    llm = AsyncMock()
    llm.generate = AsyncMock()
    return llm


@pytest.fixture
def mock_template_renderer() -> MagicMock:
    """Mock Jinja2 template renderer."""
    renderer = MagicMock()
    renderer.render = MagicMock(return_value="Rendered prompt content")
    return renderer


@pytest.fixture
def mock_circuit_breaker() -> MagicMock:
    return MagicMock()


@pytest.fixture
def generator(
    mock_llm: AsyncMock,
    mock_template_renderer: MagicMock,
    mock_circuit_breaker: MagicMock,
) -> OutputGeneratorAgent:
    return OutputGeneratorAgent(
        llm_provider=mock_llm,
        template_renderer=mock_template_renderer,
        circuit_breaker=mock_circuit_breaker,
    )


@pytest.fixture
def valid_structured_json_response() -> str:
    """A valid structured JSON output that the LLM would produce."""
    return json.dumps({
        "title": "Patient Summary",
        "subtitle": "Jane Doe",
        "vertical": "healthcare",
        "template_name": "patient_summary",
        "generated_at": "2026-02-11T10:30:00Z",
        "sections": [
            {
                "id": "section_1",
                "type": "header",
                "title": "Patient Overview",
                "order": 1,
                "data": {"content": "Jane Doe is a 38-year-old female."},
            },
            {
                "id": "section_2",
                "type": "key_value",
                "title": "Demographics",
                "order": 2,
                "data": {
                    "items": [
                        {"label": "Name", "value": "Jane Doe"},
                        {"label": "Age", "value": "38"},
                    ],
                    "columns": 2,
                },
            },
        ],
        "metadata": {},
    })


@pytest.fixture
def base_config() -> dict:
    return {
        "document_id": "doc-1",
        "template": "patient_summary",
        "format": "structured_json",
    }


@pytest.fixture
def base_state() -> dict:
    return {
        "extract_patient_data": {
            "entities": [{"type": "PERSON", "text": "Jane Doe"}],
            "structured_data": {"patient_name": "Jane Doe", "age": "38"},
        },
    }


# ---------------------------------------------------------------------------
# TestStructuredJsonGeneration
# ---------------------------------------------------------------------------


class TestStructuredJsonGeneration:
    """Tests for the structured JSON generation path."""

    @pytest.mark.asyncio
    async def test_returns_structured_sections_on_valid_llm_output(
        self,
        generator: OutputGeneratorAgent,
        mock_llm: AsyncMock,
        base_config: dict,
        base_state: dict,
        valid_structured_json_response: str,
    ) -> None:
        """When LLM returns valid structured JSON, result contains structured_sections."""
        mock_llm.generate.return_value = MagicMock(content=valid_structured_json_response)

        with patch.object(generator, "_load_template", return_value="template content"):
            result = await generator._execute_impl(base_config, base_state, "org-1")

        assert result["format"] == "structured_json"
        assert result["llm_enhanced"] is True
        assert "structured_sections" in result
        assert len(result["structured_sections"]) == 2
        assert result["structured_sections"][0]["type"] == "header"
        assert result["structured_sections"][1]["type"] == "key_value"

    @pytest.mark.asyncio
    async def test_content_field_contains_serialized_json(
        self,
        generator: OutputGeneratorAgent,
        mock_llm: AsyncMock,
        base_config: dict,
        base_state: dict,
        valid_structured_json_response: str,
    ) -> None:
        """The content field should contain the full serialized JSON for backward compat."""
        mock_llm.generate.return_value = MagicMock(content=valid_structured_json_response)

        with patch.object(generator, "_load_template", return_value="template content"):
            result = await generator._execute_impl(base_config, base_state, "org-1")

        parsed_content = json.loads(result["content"])
        assert parsed_content["title"] == "Patient Summary"
        assert len(parsed_content["sections"]) == 2

    @pytest.mark.asyncio
    async def test_llm_called_with_structured_system_prompt(
        self,
        generator: OutputGeneratorAgent,
        mock_llm: AsyncMock,
        base_config: dict,
        base_state: dict,
        valid_structured_json_response: str,
    ) -> None:
        """The system prompt should mention structured JSON schema."""
        mock_llm.generate.return_value = MagicMock(content=valid_structured_json_response)

        with patch.object(generator, "_load_template", return_value="template content"):
            await generator._execute_impl(base_config, base_state, "org-1")

        call_args = mock_llm.generate.call_args
        messages = call_args[0][0]
        system_msg = messages[0].content
        assert "structured JSON" in system_msg or "sections" in system_msg


# ---------------------------------------------------------------------------
# TestStructuredJsonFallback
# ---------------------------------------------------------------------------


class TestStructuredJsonFallback:
    """Tests for fallback behavior when LLM output is invalid."""

    @pytest.mark.asyncio
    async def test_invalid_json_falls_back_to_text_section(
        self,
        generator: OutputGeneratorAgent,
        mock_llm: AsyncMock,
        base_config: dict,
        base_state: dict,
    ) -> None:
        """When LLM returns invalid JSON, wraps content in a text section."""
        mock_llm.generate.return_value = MagicMock(content="Just plain markdown output")

        with patch.object(generator, "_load_template", return_value="template content"):
            result = await generator._execute_impl(base_config, base_state, "org-1")

        assert result["format"] == "structured_json"
        assert result["llm_enhanced"] is True
        assert len(result["structured_sections"]) == 1
        assert result["structured_sections"][0]["type"] == "text"

    @pytest.mark.asyncio
    async def test_llm_exception_falls_back_to_text_section(
        self,
        generator: OutputGeneratorAgent,
        mock_llm: AsyncMock,
        base_config: dict,
        base_state: dict,
    ) -> None:
        """When LLM call throws, wraps rendered prompt in a text section."""
        mock_llm.generate.side_effect = RuntimeError("LLM unavailable")

        with patch.object(generator, "_load_template", return_value="template content"):
            result = await generator._execute_impl(base_config, base_state, "org-1")

        assert result["format"] == "structured_json"
        assert result["llm_enhanced"] is False
        assert len(result["structured_sections"]) == 1
        assert result["structured_sections"][0]["type"] == "text"

    @pytest.mark.asyncio
    async def test_fenced_json_from_llm_is_extracted(
        self,
        generator: OutputGeneratorAgent,
        mock_llm: AsyncMock,
        base_config: dict,
        base_state: dict,
        valid_structured_json_response: str,
    ) -> None:
        """LLM wrapping JSON in fences should still parse correctly."""
        fenced = f"```json\n{valid_structured_json_response}\n```"
        mock_llm.generate.return_value = MagicMock(content=fenced)

        with patch.object(generator, "_load_template", return_value="template content"):
            result = await generator._execute_impl(base_config, base_state, "org-1")

        assert len(result["structured_sections"]) == 2


# ---------------------------------------------------------------------------
# TestStructuredJsonWithRag
# ---------------------------------------------------------------------------


class TestStructuredJsonWithRag:
    """Tests for RAG context integration with structured output."""

    @pytest.mark.asyncio
    async def test_rag_context_included_in_prompt(
        self,
        generator: OutputGeneratorAgent,
        mock_llm: AsyncMock,
        valid_structured_json_response: str,
    ) -> None:
        """When use_rag_context=True, RAG context is prepended to the prompt."""
        config = {
            "document_id": "doc-1",
            "template": "patient_summary",
            "format": "structured_json",
            "use_rag_context": True,
        }
        state = {
            "extract_data": {"entities": []},
            "_rag_context": {"text": "Source material from documents", "token_count": 100},
        }
        mock_llm.generate.return_value = MagicMock(content=valid_structured_json_response)

        with patch.object(generator, "_load_template", return_value="template content"):
            result = await generator._execute_impl(config, state, "org-1")

        # Verify the user message contains RAG preamble
        call_args = mock_llm.generate.call_args
        messages = call_args[0][0]
        user_msg = messages[1].content
        assert "Source Material" in user_msg


# ---------------------------------------------------------------------------
# TestBackwardCompatibility
# ---------------------------------------------------------------------------


class TestBackwardCompatibility:
    """Verify existing markdown/json format paths are unchanged."""

    @pytest.mark.asyncio
    async def test_markdown_format_uses_existing_path(
        self,
        generator: OutputGeneratorAgent,
        mock_llm: AsyncMock,
    ) -> None:
        """format=markdown should NOT produce structured_sections."""
        config = {"document_id": "doc-1", "template": "test", "format": "markdown"}
        state = {"extract": {"data": "value"}}
        mock_llm.generate.return_value = MagicMock(content="# Markdown Output")

        with patch.object(generator, "_load_template", return_value="template"):
            result = await generator._execute_impl(config, state, "org-1")

        assert result["format"] == "markdown"
        assert "structured_sections" not in result
        assert result["content"] == "# Markdown Output"

    @pytest.mark.asyncio
    async def test_json_format_uses_existing_path(
        self,
        generator: OutputGeneratorAgent,
        mock_llm: AsyncMock,
    ) -> None:
        """format=json should NOT produce structured_sections."""
        config = {"document_id": "doc-1", "template": "test", "format": "json"}
        state = {"extract": {"data": "value"}}
        mock_llm.generate.return_value = MagicMock(content='{"key": "value"}')

        with patch.object(generator, "_load_template", return_value="template"):
            result = await generator._execute_impl(config, state, "org-1")

        assert result["format"] == "json"
        assert "structured_sections" not in result


# ---------------------------------------------------------------------------
# TestFeatureFlagDowngrade
# ---------------------------------------------------------------------------


class TestFeatureFlagDowngrade:
    """Tests for ENABLE_STRUCTURED_OUTPUT feature flag behavior."""

    @pytest.mark.asyncio
    async def test_flag_disabled_downgrades_to_markdown(
        self,
        mock_llm: AsyncMock,
        mock_template_renderer: MagicMock,
        mock_circuit_breaker: MagicMock,
    ) -> None:
        """When ENABLE_STRUCTURED_OUTPUT=False, structured_json downgrades to markdown."""
        settings = MagicMock()
        settings.ENABLE_STRUCTURED_OUTPUT = False
        gen = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=mock_template_renderer,
            circuit_breaker=mock_circuit_breaker,
            settings=settings,
        )
        config = {"document_id": "doc-1", "template": "test", "format": "structured_json"}
        state = {"extract": {"data": "value"}}
        mock_llm.generate.return_value = MagicMock(content="# Markdown Output")

        with patch.object(gen, "_load_template", return_value="template"):
            result = await gen._execute_impl(config, state, "org-1")

        assert result["format"] == "markdown"
        assert "structured_sections" not in result
        assert result["content"] == "# Markdown Output"

    @pytest.mark.asyncio
    async def test_flag_enabled_produces_structured_json(
        self,
        mock_llm: AsyncMock,
        mock_template_renderer: MagicMock,
        mock_circuit_breaker: MagicMock,
        valid_structured_json_response: str,
    ) -> None:
        """When ENABLE_STRUCTURED_OUTPUT=True, structured_json path works normally."""
        settings = MagicMock()
        settings.ENABLE_STRUCTURED_OUTPUT = True
        gen = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=mock_template_renderer,
            circuit_breaker=mock_circuit_breaker,
            settings=settings,
        )
        config = {"document_id": "doc-1", "template": "test", "format": "structured_json"}
        state = {"extract": {"data": "value"}}
        mock_llm.generate.return_value = MagicMock(content=valid_structured_json_response)

        with patch.object(gen, "_load_template", return_value="template"):
            result = await gen._execute_impl(config, state, "org-1")

        assert result["format"] == "structured_json"
        assert "structured_sections" in result

    @pytest.mark.asyncio
    async def test_settings_none_treated_as_enabled(
        self,
        mock_llm: AsyncMock,
        mock_template_renderer: MagicMock,
        mock_circuit_breaker: MagicMock,
        valid_structured_json_response: str,
    ) -> None:
        """When settings=None (backward compat), structured_json works normally."""
        gen = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=mock_template_renderer,
            circuit_breaker=mock_circuit_breaker,
            settings=None,
        )
        config = {"document_id": "doc-1", "template": "test", "format": "structured_json"}
        state = {"extract": {"data": "value"}}
        mock_llm.generate.return_value = MagicMock(content=valid_structured_json_response)

        with patch.object(gen, "_load_template", return_value="template"):
            result = await gen._execute_impl(config, state, "org-1")

        assert result["format"] == "structured_json"
        assert "structured_sections" in result
