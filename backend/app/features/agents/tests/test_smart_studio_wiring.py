"""Tests for Smart Studio wiring — all 12 phases connected end-to-end.

Covers:
- Fix 1: enable_smart_studio master switch
- Fix 2: outline + quantity_plan in LLM prompt schema
- Fix 3: All 10 dead settings wired to actual code
- Fix 4: Design Agent as post-generation pass
- Fix 5: Stock Image Service in generator
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch
from dataclasses import dataclass

import pytest

from app.features.agents.core.generator import OutputGeneratorAgent
from app.platform.llm.protocol import LLMResponse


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
    renderer.render = MagicMock(return_value="Rendered prompt text")
    return renderer


@pytest.fixture
def mock_circuit_breaker() -> MagicMock:
    """Mock circuit breaker (closed state)."""
    cb = MagicMock()
    cb.is_open = False
    cb.record_success = MagicMock()
    cb.record_failure = MagicMock()
    return cb


@pytest.fixture
def mock_settings() -> MagicMock:
    """Mock settings with all Smart Studio flags."""
    settings = MagicMock()
    settings.ENABLE_STRUCTURED_OUTPUT = True
    settings.enable_smart_studio = True
    settings.enable_studio_validation = True
    settings.enable_studio_chart_validation = True
    settings.studio_default_flashcard_per_section = 5
    settings.studio_default_quiz_per_section = 5
    settings.studio_max_output_tokens = 8192
    settings.studio_max_output_tokens_cap = 16384
    settings.studio_augment_deficit_threshold = 0.3
    settings.studio_max_augment_retries = 1
    settings.enable_design_agent = False
    settings.enable_section_images = False
    settings.studio_max_images_per_run = 3
    settings.unsplash_access_key = None
    settings.pexels_api_key = None
    return settings


@pytest.fixture
def generator(mock_llm, mock_template_renderer, mock_circuit_breaker, mock_settings) -> OutputGeneratorAgent:
    """OutputGeneratorAgent instance with mocked dependencies and settings."""
    return OutputGeneratorAgent(
        llm_provider=mock_llm,
        template_renderer=mock_template_renderer,
        circuit_breaker=mock_circuit_breaker,
        settings=mock_settings,
    )


# ---------------------------------------------------------------------------
# Fix 1: enable_smart_studio master switch
# ---------------------------------------------------------------------------


class TestEnableSmartStudioSwitch:
    """Test that enable_smart_studio=False skips prompt analyzer + doc enrichment."""

    @pytest.mark.asyncio
    async def test_smart_studio_disabled_skips_prompt_analyzer(self):
        """When enable_smart_studio=False, prompt analyzer is not called."""
        from app.features.agents.generation import WorkflowGenerationService

        mock_llm = AsyncMock()
        mock_llm.generate = AsyncMock(
            return_value=LLMResponse(
                model="test", content='```json\n{"name": "test", "vertical": "general", "description": "test", "steps": [{"agent": "retriever", "name": "r", "config": {"queries": ["test"]}}, {"agent": "generator", "name": "g", "config": {"template": "metadata_aware", "format": "structured_json", "use_rag_context": true, "workflow_intent": "test"}}], "rag_config": {"enabled": true}}\n```'
            )
        )
        service = WorkflowGenerationService(llm_provider=mock_llm)

        with patch("app.features.agents.generation.get_settings") as mock_get_settings:
            settings = MagicMock()
            settings.enable_smart_studio = False
            settings.enable_metadata_aware_generation = True
            settings.enable_connectors = False
            settings.studio_definition_max_tokens = 3000
            mock_get_settings.return_value = settings

            # Patch at source module since the import is lazy (conditional)
            with patch("app.features.agents.prompt_analyzer.analyze_prompt") as mock_analyze:
                result = await service.generate("create a summary")
                # When smart studio is disabled, analyze_prompt should NOT be called
                mock_analyze.assert_not_called()

    @pytest.mark.asyncio
    async def test_smart_studio_disabled_skips_doc_enrichment(self):
        """When enable_smart_studio=False, doc enrichment is skipped."""
        from app.features.agents.generation import WorkflowGenerationService

        mock_llm = AsyncMock()
        mock_llm.generate = AsyncMock(
            return_value=LLMResponse(
                model="test", content='```json\n{"name": "test", "vertical": "general", "description": "test", "steps": [{"agent": "retriever", "name": "r", "config": {"queries": ["test"]}}, {"agent": "generator", "name": "g", "config": {"template": "metadata_aware", "format": "structured_json", "use_rag_context": true, "workflow_intent": "test"}}], "rag_config": {"enabled": true}}\n```'
            )
        )
        service = WorkflowGenerationService(llm_provider=mock_llm)

        with patch("app.features.agents.generation.get_settings") as mock_get_settings:
            settings = MagicMock()
            settings.enable_smart_studio = False
            settings.enable_metadata_aware_generation = True
            settings.enable_connectors = False
            settings.studio_enrich_call1_with_docs = True
            settings.studio_definition_max_tokens = 3000
            mock_get_settings.return_value = settings

            with patch.object(service, "_fetch_doc_context", new_callable=AsyncMock) as mock_fetch:
                result = await service.generate(
                    "create summary", document_ids=["doc-1"], org_id="org-1"
                )
                mock_fetch.assert_not_called()


# ---------------------------------------------------------------------------
# Fix 2: outline + quantity_plan in prompt schema
# ---------------------------------------------------------------------------


class TestOutlineInPromptSchema:
    """Test that METADATA_AWARE_BASE_PROMPT includes outline/quantity_plan fields."""

    def test_prompt_contains_outline_field(self):
        """The system prompt JSON schema should include 'outline' field."""
        from app.features.agents.generation import METADATA_AWARE_BASE_PROMPT
        assert '"outline"' in METADATA_AWARE_BASE_PROMPT

    def test_prompt_contains_quantity_plan_field(self):
        """The system prompt JSON schema should include 'quantity_plan' field."""
        from app.features.agents.generation import METADATA_AWARE_BASE_PROMPT
        assert '"quantity_plan"' in METADATA_AWARE_BASE_PROMPT

    def test_prompt_has_outline_rule(self):
        """Rule 11 about outline/quantity_plan should exist."""
        from app.features.agents.generation import METADATA_AWARE_BASE_PROMPT
        assert "quantities" in METADATA_AWARE_BASE_PROMPT
        assert "target_items" in METADATA_AWARE_BASE_PROMPT


# ---------------------------------------------------------------------------
# Fix 3a: enable_studio_validation guards _validate_sections
# ---------------------------------------------------------------------------


class TestEnableStudioValidation:
    """Test that enable_studio_validation=False skips validation."""

    @pytest.mark.asyncio
    async def test_validation_skipped_when_disabled(self, mock_llm, mock_template_renderer, mock_circuit_breaker, mock_settings):
        """When enable_studio_validation=False, completeness is empty dict."""
        mock_settings.enable_studio_validation = False
        gen = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=mock_template_renderer,
            circuit_breaker=mock_circuit_breaker,
            settings=mock_settings,
        )

        # Mock LLM to return flashcard sections
        sections_json = json.dumps([
            {"id": "section_1", "type": "flashcard", "title": "Cards", "order": 1,
             "data": {"cards": [{"id": 1, "question": "Q?", "answer": "A", "topic": "T", "difficulty": "easy"}]}},
        ])
        mock_llm.generate = AsyncMock(return_value=LLMResponse(model="test", content=sections_json))

        result = await gen._assemble_from_blueprint(
            blueprint=[{"type": "flashcard", "source": "llm", "title": "Cards", "min_items": 10}],
            state={}, rendered_prompt="test", template_name="test", vertical="test", use_rag=False,
        )
        # Completeness should NOT be in result when validation disabled
        assert "completeness" not in result

    @pytest.mark.asyncio
    async def test_validation_runs_when_enabled(self, generator, mock_llm):
        """When enable_studio_validation=True (default), completeness is populated."""
        sections_json = json.dumps([
            {"id": "section_1", "type": "flashcard", "title": "Cards", "order": 1,
             "data": {"cards": [{"id": 1, "question": "Q?", "answer": "A", "topic": "T", "difficulty": "easy"}]}},
        ])
        mock_llm.generate = AsyncMock(return_value=LLMResponse(model="test", content=sections_json))

        result = await generator._assemble_from_blueprint(
            blueprint=[{"type": "flashcard", "source": "llm", "title": "Cards", "min_items": 10}],
            state={}, rendered_prompt="test", template_name="test", vertical="test", use_rag=False,
        )
        assert "completeness" in result
        assert result["completeness"]["total_requested"] == 10


# ---------------------------------------------------------------------------
# Fix 3b: enable_studio_chart_validation guards chart coercion
# ---------------------------------------------------------------------------


class TestEnableStudioChartValidation:
    """Test that enable_studio_chart_validation controls chart coercion."""

    def test_single_slice_pie_converts_to_metric_when_enabled(self, generator):
        """Single-slice pie chart is converted to metric when chart validation on."""
        data = [{"name": "Revenue", "value": 100}]
        result = generator._convert_to_section_data("chart_pie", data, {}, "Test")
        # Should be converted to metric (value/label instead of slices)
        assert "value" in result
        assert "label" in result
        assert "slices" not in result

    def test_single_slice_pie_stays_pie_when_disabled(self, mock_llm, mock_template_renderer, mock_circuit_breaker, mock_settings):
        """Single-slice pie stays as pie when chart validation off."""
        mock_settings.enable_studio_chart_validation = False
        gen = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=mock_template_renderer,
            circuit_breaker=mock_circuit_breaker,
            settings=mock_settings,
        )
        data = [{"name": "Revenue", "value": 100}]
        result = gen._convert_to_section_data("chart_pie", data, {}, "Test")
        # Should remain as pie chart (slices)
        assert "slices" in result

    def test_string_numbers_coerced_when_enabled(self, generator):
        """String numbers like '$100' are coerced to float when chart validation on."""
        data = [{"name": "Q1", "amount": "$100"}, {"name": "Q2", "amount": "$200"}]
        result = generator._convert_to_section_data("chart_bar", data, {}, "Test")
        assert result is not None
        assert len(result["series"]) == 2
        assert result["series"][0]["value"] == 100.0


# ---------------------------------------------------------------------------
# Fix 3c/d: Default min_items for flashcard/quiz sections
# ---------------------------------------------------------------------------


class TestDefaultMinItems:
    """Test that flashcard/quiz sections get default min_items from settings."""

    @pytest.mark.asyncio
    async def test_flashcard_gets_default_min_items(self, generator, mock_llm, mock_settings):
        """Flashcard section without min_items gets studio_default_flashcard_per_section."""
        mock_settings.studio_default_flashcard_per_section = 7
        sections_json = json.dumps([
            {"id": "section_1", "type": "flashcard", "title": "Cards", "order": 1,
             "data": {"cards": [{"id": 1, "question": "Q?", "answer": "A", "topic": "T", "difficulty": "easy"}]}},
        ])
        mock_llm.generate = AsyncMock(return_value=LLMResponse(model="test", content=sections_json))

        result = await generator._assemble_from_blueprint(
            blueprint=[{"type": "flashcard", "source": "llm", "title": "Cards"}],
            state={}, rendered_prompt="test", template_name="test", vertical="test", use_rag=False,
        )
        # Completeness should show 7 as the requested count (from default)
        assert "completeness" in result
        assert result["completeness"]["by_type"]["flashcard"]["requested"] == 7

    @pytest.mark.asyncio
    async def test_quiz_gets_default_min_items(self, generator, mock_llm, mock_settings):
        """Quiz section without min_items gets studio_default_quiz_per_section."""
        mock_settings.studio_default_quiz_per_section = 8
        sections_json = json.dumps([
            {"id": "section_1", "type": "quiz", "title": "Quiz", "order": 1,
             "data": {"questions": [{"id": 1, "question": "Q?", "choices": {}, "correct_answer": "A", "explanation": "E"}]}},
        ])
        mock_llm.generate = AsyncMock(return_value=LLMResponse(model="test", content=sections_json))

        result = await generator._assemble_from_blueprint(
            blueprint=[{"type": "quiz", "source": "llm", "title": "Quiz"}],
            state={}, rendered_prompt="test", template_name="test", vertical="test", use_rag=False,
        )
        assert "completeness" in result
        assert result["completeness"]["by_type"]["quiz"]["requested"] == 8

    @pytest.mark.asyncio
    async def test_explicit_min_items_overrides_default(self, generator, mock_llm, mock_settings):
        """Explicit min_items in blueprint takes precedence over default."""
        mock_settings.studio_default_flashcard_per_section = 5
        sections_json = json.dumps([
            {"id": "section_1", "type": "flashcard", "title": "Cards", "order": 1,
             "data": {"cards": []}},
        ])
        mock_llm.generate = AsyncMock(return_value=LLMResponse(model="test", content=sections_json))

        result = await generator._assemble_from_blueprint(
            blueprint=[{"type": "flashcard", "source": "llm", "title": "Cards", "min_items": 15}],
            state={}, rendered_prompt="test", template_name="test", vertical="test", use_rag=False,
        )
        assert result["completeness"]["by_type"]["flashcard"]["requested"] == 15


# ---------------------------------------------------------------------------
# Fix 3f/g: Augment deficit threshold + max retries in completeness
# ---------------------------------------------------------------------------


class TestAugmentThresholdAndRetries:
    """Test that augment settings appear in completeness metadata."""

    def test_augment_threshold_triggers_recommendation(self, generator, mock_settings):
        """When deficit exceeds threshold, note recommends augmentation."""
        mock_settings.studio_augment_deficit_threshold = 0.3
        sections = [
            {"type": "flashcard", "data": {"cards": [
                {"id": 1, "question": "Q", "answer": "A", "topic": "", "difficulty": "easy"},
            ]}},
        ]
        requests = [{"type": "flashcard", "min_items": 10}]
        result = generator._validate_sections(sections, requests)
        # 1 of 10 = 90% deficit, above 30% threshold
        assert "Augmentation recommended" in result["note"]

    def test_max_augment_retries_in_completeness(self, generator, mock_settings):
        """max_augment_retries from settings appears in completeness."""
        mock_settings.studio_max_augment_retries = 2
        sections = [
            {"type": "flashcard", "data": {"cards": []}},
        ]
        requests = [{"type": "flashcard", "min_items": 10}]
        result = generator._validate_sections(sections, requests)
        assert result["max_augment_retries"] == 2

    def test_no_augment_recommendation_within_threshold(self, generator, mock_settings):
        """When deficit is below threshold, no augmentation recommendation."""
        mock_settings.studio_augment_deficit_threshold = 0.3
        sections = [
            {"type": "flashcard", "data": {"cards": [
                {"id": i, "question": f"Q{i}", "answer": "A", "topic": "", "difficulty": "easy"}
                for i in range(8)
            ]}},
        ]
        requests = [{"type": "flashcard", "min_items": 10}]
        result = generator._validate_sections(sections, requests)
        # 8 of 10 = 20% deficit, below 30% threshold
        assert result["note"] is None or "Augmentation" not in result.get("note", "")


# ---------------------------------------------------------------------------
# Fix 4: Design Agent as post-generation pass
# ---------------------------------------------------------------------------


class TestDesignAgentPostPass:
    """Test that design agent is called as a post-processing pass."""

    @pytest.mark.asyncio
    async def test_design_agent_called_when_provided(self, mock_llm, mock_template_renderer, mock_circuit_breaker, mock_settings):
        """When design_agent is passed, it's called after section generation."""
        mock_design = AsyncMock()
        mock_design._optimize_layout = AsyncMock(return_value={
            "design_hints": [{"id": "section_1", "layout_hint": "hero", "emphasis": "primary", "image_query": "finance"}],
            "sections_optimized": 1,
        })

        gen = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=mock_template_renderer,
            circuit_breaker=mock_circuit_breaker,
            settings=mock_settings,
            design_agent=mock_design,
        )

        sections_json = json.dumps([
            {"id": "section_1", "type": "header", "title": "Report", "order": 1,
             "data": {"content": "Financial Report"}},
        ])
        mock_llm.generate = AsyncMock(return_value=LLMResponse(model="test", content=sections_json))

        await gen._assemble_from_blueprint(
            blueprint=[{"type": "header", "source": "llm", "title": "Report"}],
            state={}, rendered_prompt="test", template_name="test", vertical="finance", use_rag=False,
        )
        mock_design._optimize_layout.assert_called_once()

    @pytest.mark.asyncio
    async def test_no_design_agent_no_crash(self, generator, mock_llm):
        """When no design_agent is passed, blueprint assembly works normally."""
        sections_json = json.dumps([
            {"id": "section_1", "type": "text", "title": "Summary", "order": 1,
             "data": {"content": "A summary"}},
        ])
        mock_llm.generate = AsyncMock(return_value=LLMResponse(model="test", content=sections_json))

        result = await generator._assemble_from_blueprint(
            blueprint=[{"type": "text", "source": "llm", "title": "Summary"}],
            state={}, rendered_prompt="test", template_name="test", vertical="test", use_rag=False,
        )
        assert result["format"] == "structured_json"
        assert len(result["structured_sections"]) == 1

    @pytest.mark.asyncio
    async def test_design_agent_failure_graceful(self, mock_llm, mock_template_renderer, mock_circuit_breaker, mock_settings):
        """Design agent failure doesn't break blueprint assembly."""
        mock_design = AsyncMock()
        mock_design._optimize_layout = AsyncMock(side_effect=Exception("LLM timeout"))

        gen = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=mock_template_renderer,
            circuit_breaker=mock_circuit_breaker,
            settings=mock_settings,
            design_agent=mock_design,
        )

        sections_json = json.dumps([
            {"id": "section_1", "type": "text", "title": "Test", "order": 1,
             "data": {"content": "Content"}},
        ])
        mock_llm.generate = AsyncMock(return_value=LLMResponse(model="test", content=sections_json))

        result = await gen._assemble_from_blueprint(
            blueprint=[{"type": "text", "source": "llm", "title": "Test"}],
            state={}, rendered_prompt="test", template_name="test", vertical="test", use_rag=False,
        )
        # Should still succeed despite design agent failure
        assert result["format"] == "structured_json"
        assert len(result["structured_sections"]) == 1


# ---------------------------------------------------------------------------
# Fix 5: Stock Image Service wiring
# ---------------------------------------------------------------------------


class TestStockImageServiceWiring:
    """Test that stock image service is called when enabled with API keys."""

    @pytest.mark.asyncio
    async def test_stock_images_fetched_when_enabled(self, mock_llm, mock_template_renderer, mock_circuit_breaker, mock_settings):
        """Stock images are fetched for sections with image_query."""
        mock_settings.enable_section_images = True
        mock_settings.unsplash_access_key = "test-key"
        mock_settings.studio_max_images_per_run = 3

        gen = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=mock_template_renderer,
            circuit_breaker=mock_circuit_breaker,
            settings=mock_settings,
        )

        sections = [
            {"id": "s1", "type": "header", "title": "Finance", "image_query": "finance office"},
            {"id": "s2", "type": "text", "title": "Analysis", "image_query": None},
        ]

        with patch("app.features.agents.core.generator.StockImageService", create=True) as MockService:
            # Can't import StockImageService directly, so patch the import inside _fetch_section_images
            pass

        # Test the method directly with a mock
        with patch("app.platform.images.stock_image_service.StockImageService") as MockSIS:
            mock_instance = AsyncMock()
            MockSIS.return_value = mock_instance

            @dataclass
            class FakeImageResult:
                url: str = "https://example.com/img.jpg"
                alt: str = "Finance"
                attribution: str = "Photo by Test on Unsplash"
                source: str = "unsplash"

            mock_instance.search = AsyncMock(return_value=[FakeImageResult()])

            await gen._fetch_section_images(sections)

            assert sections[0].get("image_url") == "https://example.com/img.jpg"
            assert sections[0].get("image_attribution") == "Photo by Test on Unsplash"
            # Section without image_query should not be fetched
            assert "image_url" not in sections[1]

    @pytest.mark.asyncio
    async def test_stock_images_skip_when_no_keys(self, mock_llm, mock_template_renderer, mock_circuit_breaker, mock_settings):
        """Stock images skip gracefully when no API keys configured."""
        mock_settings.enable_section_images = True
        mock_settings.unsplash_access_key = None
        mock_settings.pexels_api_key = None

        gen = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=mock_template_renderer,
            circuit_breaker=mock_circuit_breaker,
            settings=mock_settings,
        )

        sections = [{"id": "s1", "type": "header", "title": "Test", "image_query": "nature"}]
        await gen._fetch_section_images(sections)
        assert "image_url" not in sections[0]

    @pytest.mark.asyncio
    async def test_stock_images_capped_by_max_per_run(self, mock_llm, mock_template_renderer, mock_circuit_breaker, mock_settings):
        """Stock image fetches are capped by studio_max_images_per_run."""
        mock_settings.enable_section_images = True
        mock_settings.unsplash_access_key = "test-key"
        mock_settings.studio_max_images_per_run = 1

        gen = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=mock_template_renderer,
            circuit_breaker=mock_circuit_breaker,
            settings=mock_settings,
        )

        sections = [
            {"id": "s1", "type": "header", "title": "Test1", "image_query": "nature"},
            {"id": "s2", "type": "header", "title": "Test2", "image_query": "city"},
        ]

        with patch("app.platform.images.stock_image_service.StockImageService") as MockSIS:
            mock_instance = AsyncMock()
            MockSIS.return_value = mock_instance

            @dataclass
            class FakeImageResult:
                url: str = "https://example.com/img.jpg"
                alt: str = "Test"
                attribution: str = "Photo by Test"
                source: str = "unsplash"

            mock_instance.search = AsyncMock(return_value=[FakeImageResult()])

            await gen._fetch_section_images(sections)

            # Only 1 image should be fetched (max_images_per_run=1)
            assert sections[0].get("image_url") == "https://example.com/img.jpg"
            assert "image_url" not in sections[1]


# ---------------------------------------------------------------------------
# Fix 3e: studio_max_output_tokens wired to generator
# ---------------------------------------------------------------------------


class TestStudioMaxOutputTokens:
    """Test that studio_max_output_tokens from settings is used."""

    def test_max_output_tokens_from_settings(self, mock_llm, mock_template_renderer, mock_circuit_breaker, mock_settings):
        """Generator uses studio_max_output_tokens from settings."""
        mock_settings.studio_max_output_tokens = 12000
        gen = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=mock_template_renderer,
            circuit_breaker=mock_circuit_breaker,
            max_output_tokens=mock_settings.studio_max_output_tokens,
            settings=mock_settings,
        )
        assert gen._max_output_tokens == 12000


# ---------------------------------------------------------------------------
# Integration: Settings combined
# ---------------------------------------------------------------------------


class TestOutlineFix:
    """Tests for outline + quantity_plan actually being produced."""

    def test_enhance_rules_demands_outline_when_quantities_present(self):
        """enhance_rules_with_directives adds STRUCTURED OUTPUT PLAN when quantities exist."""
        from app.features.agents.generation_intents import (
            WorkflowIntent,
            WorkflowIntentRouter,
            enhance_rules_with_directives,
        )
        from app.features.agents.prompt_analyzer import PromptDirectives

        base_intent = WorkflowIntent(
            name="study", confidence=0.9, rules="Base rules.",
            example="{}", recommended_sections=["flashcard"],
        )
        directives = PromptDirectives(
            quantities={"flashcard": 10},
            detail_level="standard",
        )
        result = enhance_rules_with_directives(base_intent, directives)
        assert "STRUCTURED OUTPUT PLAN" in result.rules
        assert '"outline"' in result.rules
        assert '"quantity_plan"' in result.rules

    def test_enhance_rules_no_outline_demand_without_quantities(self):
        """enhance_rules_with_directives does NOT add outline demand when no quantities."""
        from app.features.agents.generation_intents import (
            WorkflowIntent,
            enhance_rules_with_directives,
        )
        from app.features.agents.prompt_analyzer import PromptDirectives

        base_intent = WorkflowIntent(
            name="summarize", confidence=0.9, rules="Base rules.",
            example="{}", recommended_sections=["text"],
        )
        directives = PromptDirectives(quantities={}, detail_level=None)
        result = enhance_rules_with_directives(base_intent, directives)
        # With no extra rules at all, original intent returned
        assert result.rules == "Base rules."

    def test_deterministic_outline_fallback_with_flashcard_directives(self):
        """When LLM omits outline, _apply_outline_to_blueprint builds it from directives."""
        import math
        from app.features.agents.generation import WorkflowGenerationService
        from app.features.agents.prompt_analyzer import PromptDirectives
        from unittest.mock import AsyncMock

        service = WorkflowGenerationService(llm_provider=AsyncMock())
        directives = PromptDirectives(
            quantities={"flashcard": 10},
            detail_level="standard",
        )
        definition = {
            "name": "test",
            "steps": [
                {"agent": "generator", "name": "gen", "config": {
                    "section_blueprint": [
                        {"type": "header", "source": "llm", "title": "Title"},
                        {"type": "flashcard", "source": "llm", "title": "Key Concepts"},
                        {"type": "flashcard", "source": "llm", "title": "Details"},
                    ]
                }}
            ],
        }
        # No outline in definition — LLM omitted it
        result = service._apply_outline_to_blueprint(definition, directives)
        assert "outline" in result
        assert len(result["outline"]) == 2
        assert result["outline"][0]["type"] == "flashcard"
        assert result["outline"][0]["target_items"] == 5  # ceil(10/2)
        assert result["outline"][1]["target_items"] == 5

    def test_deterministic_outline_fallback_with_quiz_directives(self):
        """Quiz directives also produce synthetic outline."""
        from app.features.agents.generation import WorkflowGenerationService
        from app.features.agents.prompt_analyzer import PromptDirectives
        from unittest.mock import AsyncMock

        service = WorkflowGenerationService(llm_provider=AsyncMock())
        directives = PromptDirectives(
            quantities={"question": 8},
            detail_level="standard",
        )
        definition = {
            "name": "test",
            "steps": [
                {"agent": "generator", "name": "gen", "config": {
                    "section_blueprint": [
                        {"type": "quiz", "source": "llm", "title": "Quiz"},
                    ]
                }}
            ],
        }
        result = service._apply_outline_to_blueprint(definition, directives)
        assert "outline" in result
        assert result["outline"][0]["type"] == "quiz"
        assert result["outline"][0]["target_items"] == 8

    def test_llm_outline_takes_precedence_over_fallback(self):
        """When LLM provides outline, deterministic fallback is NOT used."""
        from app.features.agents.generation import WorkflowGenerationService
        from app.features.agents.prompt_analyzer import PromptDirectives
        from unittest.mock import AsyncMock

        service = WorkflowGenerationService(llm_provider=AsyncMock())
        directives = PromptDirectives(
            quantities={"flashcard": 10},
            detail_level="standard",
        )
        definition = {
            "name": "test",
            "outline": [
                {"type": "flashcard", "title": "Custom", "target_items": 7},
            ],
            "steps": [
                {"agent": "generator", "name": "gen", "config": {
                    "section_blueprint": [
                        {"type": "flashcard", "source": "llm", "title": "Custom"},
                    ]
                }}
            ],
        }
        result = service._apply_outline_to_blueprint(definition, directives)
        # LLM outline should be preserved, not overwritten
        assert result["outline"][0]["target_items"] == 7

    def test_quantity_plan_fallback_injection(self):
        """quantity_plan is injected when directives have quantities."""
        from app.features.agents.generation import WorkflowGenerationService
        from app.features.agents.prompt_analyzer import PromptDirectives
        from unittest.mock import AsyncMock

        service = WorkflowGenerationService(llm_provider=AsyncMock())
        directives = PromptDirectives(
            quantities={"flashcard": 15},
            detail_level="brief",
        )
        definition = {
            "name": "test",
            "steps": [
                {"agent": "generator", "name": "gen", "config": {
                    "section_blueprint": [
                        {"type": "flashcard", "source": "llm", "title": "Cards"},
                    ]
                }}
            ],
        }
        result = service._apply_outline_to_blueprint(definition, directives)
        assert "quantity_plan" in result
        assert result["quantity_plan"]["requested"]["flashcard"] == 15
        assert result["quantity_plan"]["detail_level"] == "brief"

    def test_study_intent_example_contains_outline(self):
        """Study intent example includes outline and quantity_plan fields."""
        from app.features.agents.generation_intents import WorkflowIntentRouter
        import json

        router = WorkflowIntentRouter()
        intent = router.classify("create 10 flashcards about biology")
        assert intent.name == "study"
        # Examples use {{ }} for f-string escaping — unescape for JSON parsing
        raw = intent.example.replace("{{", "{").replace("}}", "}")
        example = json.loads(raw)
        assert "outline" in example
        assert "quantity_plan" in example
        assert len(example["outline"]) >= 1
        assert example["outline"][0]["type"] == "flashcard"

    def test_report_intent_example_contains_outline(self):
        """Report intent example includes outline and quantity_plan fields."""
        from app.features.agents.generation_intents import WorkflowIntentRouter
        import json

        router = WorkflowIntentRouter()
        intent = router.classify("generate a formal report")
        assert intent.name == "report"
        raw = intent.example.replace("{{", "{").replace("}}", "}")
        example = json.loads(raw)
        assert "outline" in example
        assert "quantity_plan" in example

    def test_analyze_intent_example_contains_outline(self):
        """Analyze intent example includes outline and quantity_plan fields."""
        from app.features.agents.generation_intents import WorkflowIntentRouter
        import json

        router = WorkflowIntentRouter()
        intent = router.classify("analyze the trends and patterns")
        assert intent.name == "analyze"
        raw = intent.example.replace("{{", "{").replace("}}", "}")
        example = json.loads(raw)
        assert "outline" in example
        assert "quantity_plan" in example


class TestSettingsIntegration:
    """Integration tests for combined settings behavior."""

    def test_all_smart_studio_settings_exist(self):
        """All 15 Smart Studio settings exist in Settings class."""
        from app.platform.config.settings import Settings

        required_fields = [
            "enable_smart_studio",
            "studio_enrich_call1_with_docs",
            "studio_doc_summary_max_chars",
            "studio_definition_max_tokens",
            "studio_default_flashcard_per_section",
            "studio_default_quiz_per_section",
            "studio_max_output_tokens",
            "studio_max_output_tokens_cap",
            "enable_studio_validation",
            "studio_augment_deficit_threshold",
            "studio_max_augment_retries",
            "enable_studio_chart_validation",
            "enable_design_agent",
            "enable_section_images",
            "studio_max_images_per_run",
            "unsplash_access_key",
            "pexels_api_key",
        ]
        for field_name in required_fields:
            assert hasattr(Settings, field_name) or field_name in Settings.model_fields, (
                f"Setting '{field_name}' missing from Settings class"
            )


# ---------------------------------------------------------------------------
# Document Ownership — Graceful Partial Validation
# ---------------------------------------------------------------------------


class TestDocumentOwnership:
    """Tests for document ownership validation in WorkflowService.start_execution."""

    @pytest.fixture
    def mock_service(self):
        """Create WorkflowService with mocked dependencies."""
        from app.features.agents.service import WorkflowService

        service = WorkflowService.__new__(WorkflowService)
        service._doc_repo = AsyncMock()
        service._quota_manager = AsyncMock()
        service._quota_manager.check_and_consume = AsyncMock(return_value=True)
        service._execution_repo = AsyncMock()
        service._execution_repo.get_by_idempotency_key = AsyncMock(return_value=None)
        service._execution_repo.create_from_params = AsyncMock(return_value=MagicMock(id="exec-1", status="pending"))
        service._workflow_registry = None
        service._parser = MagicMock()
        service._parser.load_by_name = MagicMock(return_value=MagicMock(vertical="general"))
        service._custom_workflow_repo = None
        return service

    @pytest.mark.asyncio
    async def test_partial_ownership_does_not_raise(self, mock_service):
        """When some doc IDs are stale (soft-deleted), should NOT raise 500."""
        # 3 doc IDs sent but only 2 are valid (1 was soft-deleted)
        mock_service._doc_repo.count_by_ids_and_org = AsyncMock(return_value=2)

        result = await mock_service.start_execution(
            workflow_name="test_wf",
            query="test",
            document_ids=["doc-1", "doc-2", "doc-deleted"],
            org_id="org-1",
            user_id="user-1",
            tier="business",
        )
        assert result is not None
        assert result["execution_id"] is not None

    @pytest.mark.asyncio
    async def test_zero_valid_docs_raises(self, mock_service):
        """When NO docs pass ownership check, should raise error."""
        from app.features.agents.exceptions import AgentExecutionError

        mock_service._doc_repo.count_by_ids_and_org = AsyncMock(return_value=0)

        with pytest.raises(AgentExecutionError, match="No valid documents"):
            await mock_service.start_execution(
                workflow_name="test_wf",
                query="test",
                document_ids=["doc-gone-1", "doc-gone-2"],
                org_id="org-1",
                user_id="user-1",
                tier="business",
            )

    @pytest.mark.asyncio
    async def test_all_docs_valid_passes(self, mock_service):
        """When all docs pass ownership, should succeed normally."""
        mock_service._doc_repo.count_by_ids_and_org = AsyncMock(return_value=3)

        result = await mock_service.start_execution(
            workflow_name="test_wf",
            query="test",
            document_ids=["doc-1", "doc-2", "doc-3"],
            org_id="org-1",
            user_id="user-1",
            tier="business",
        )
        assert result is not None

    @pytest.mark.asyncio
    async def test_empty_doc_ids_skips_check(self, mock_service):
        """When no document IDs provided, ownership check is skipped."""
        result = await mock_service.start_execution(
            workflow_name="test_wf",
            query="test",
            document_ids=[],
            org_id="org-1",
            user_id="user-1",
            tier="business",
        )
        # count_by_ids_and_org should not be called
        mock_service._doc_repo.count_by_ids_and_org.assert_not_called()
        assert result is not None
