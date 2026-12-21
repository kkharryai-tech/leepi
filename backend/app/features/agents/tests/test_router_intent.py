"""Tests for WorkflowRouter — single-stage LLM intent classifier.

Classifies user query + available workflows in one LLM call.
Returns {vertical, workflow_name, confidence} or None if below threshold.
"""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock

from app.features.agents.orchestrator.router import WorkflowRouter
from app.features.agents.exceptions import WorkflowNotFoundError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_llm():
    provider = AsyncMock()
    response = MagicMock()
    response.content = '{"vertical": "healthcare", "workflow": "diagnosis_coder", "confidence": 0.92}'
    provider.generate = AsyncMock(return_value=response)
    return provider


@pytest.fixture
def mock_parser():
    parser = MagicMock()
    parser.list_workflows = MagicMock(return_value={
        "healthcare": [
            {"name": "patient_summary", "description": "Summarize patient records"},
            {"name": "diagnosis_coder", "description": "Extract symptoms, match ICD-10"},
            {"name": "drug_interaction", "description": "Check drug interactions"},
            {"name": "clinical_letter", "description": "Generate clinical letters"},
            {"name": "documentation_compliance", "description": "E&M compliance check"},
        ],
        "real_estate": [
            {"name": "cma_report", "description": "Comparative market analysis"},
            {"name": "contract_review", "description": "Extract terms, check disclosures"},
            {"name": "listing_description", "description": "Generate listing copy"},
            {"name": "disclosure_check", "description": "State disclosure compliance"},
            {"name": "client_qa", "description": "Answer client questions from docs"},
        ],
        "student": [
            {"name": "study_guide", "description": "Extract key concepts"},
            {"name": "flashcard_generator", "description": "Generate Q&A flashcards"},
            {"name": "quiz_generator", "description": "Generate quiz from material"},
            {"name": "research_paper", "description": "Research paper extraction"},
            {"name": "concept_explainer", "description": "Explain concepts"},
        ],
        "personal": [
            {"name": "document_triage", "description": "Auto-classify and extract"},
            {"name": "tax_prep", "description": "Extract W-2/1099 fields"},
            {"name": "health_tracker", "description": "Track health data"},
            {"name": "contract_comparison", "description": "Compare contract terms"},
            {"name": "financial_summary", "description": "Summarize financials"},
        ],
        "research": [
            {"name": "literature_review", "description": "Synthesize research papers"},
            {"name": "data_extraction_table", "description": "Extract structured data"},
            {"name": "gap_analysis", "description": "Identify research gaps"},
            {"name": "citation_network", "description": "Map citations"},
            {"name": "grant_writer", "description": "Generate grant content"},
        ],
    })
    return parser


@pytest.fixture
def router(mock_llm, mock_parser):
    return WorkflowRouter(
        llm_provider=mock_llm,
        parser=mock_parser,
        confidence_threshold=0.7,
    )


# ---------------------------------------------------------------------------
# Single-stage classification
# ---------------------------------------------------------------------------

class TestSingleStageClassification:
    """Core LLM classification tests."""

    @pytest.mark.asyncio
    async def test_classify_returns_vertical_workflow_and_confidence(
        self, router
    ):
        result = await router.classify("Code the diagnosis", [], "org-1")
        assert result is not None
        assert "vertical" in result
        assert "workflow" in result
        assert "confidence" in result

    @pytest.mark.asyncio
    async def test_classify_sends_all_workflows_in_single_prompt(
        self, router, mock_llm
    ):
        await router.classify("Code the diagnosis", [], "org-1")
        mock_llm.generate.assert_awaited_once()
        messages = mock_llm.generate.call_args.args[0]
        prompt = messages[0].content
        # All verticals' workflows should appear in the prompt
        assert "patient_summary" in prompt
        assert "cma_report" in prompt

    @pytest.mark.asyncio
    async def test_classify_medical_query_routes_to_healthcare(
        self, router
    ):
        result = await router.classify("Code the diagnosis from these lab results", [], "org-1")
        assert result["vertical"] == "healthcare"

    @pytest.mark.asyncio
    async def test_classify_study_query_routes_to_student(
        self, router, mock_llm
    ):
        mock_llm.generate.return_value = MagicMock(content='{"vertical": "student", "workflow": "study_guide", "confidence": 0.88}')
        result = await router.classify("Make flashcards from chapter 5", [], "org-1")
        assert result["vertical"] == "student"

    @pytest.mark.asyncio
    async def test_classify_personal_finance_routes_to_personal(
        self, router, mock_llm
    ):
        mock_llm.generate.return_value = MagicMock(content='{"vertical": "personal", "workflow": "tax_prep", "confidence": 0.91}')
        result = await router.classify("Extract my W-2 data", [], "org-1")
        assert result["vertical"] == "personal"


# ---------------------------------------------------------------------------
# Confidence threshold
# ---------------------------------------------------------------------------

class TestConfidence:
    """Confidence threshold behavior."""

    @pytest.mark.asyncio
    async def test_classify_high_confidence_returns_result(
        self, router, mock_llm
    ):
        mock_llm.generate.return_value = MagicMock(content='{"vertical": "healthcare", "workflow": "diagnosis_coder", "confidence": 0.92}')
        result = await router.classify("Code the diagnosis", [], "org-1")
        assert result is not None

    @pytest.mark.asyncio
    async def test_classify_low_confidence_returns_none(
        self, router, mock_llm
    ):
        mock_llm.generate.return_value = MagicMock(content='{"vertical": "healthcare", "workflow": "diagnosis_coder", "confidence": 0.3}')
        result = await router.classify("What's the weather?", [], "org-1")
        assert result is None

    @pytest.mark.asyncio
    async def test_classify_confidence_threshold_is_configurable(
        self, mock_llm, mock_parser
    ):
        strict_router = WorkflowRouter(
            llm_provider=mock_llm,
            parser=mock_parser,
            confidence_threshold=0.95,
        )
        mock_llm.generate.return_value = MagicMock(content='{"vertical": "healthcare", "workflow": "diagnosis_coder", "confidence": 0.92}')
        result = await strict_router.classify("Code the diagnosis", [], "org-1")
        assert result is None  # 0.92 < 0.95


# ---------------------------------------------------------------------------
# Hints
# ---------------------------------------------------------------------------

class TestHints:
    """vertical_hint parameter behavior."""

    @pytest.mark.asyncio
    async def test_classify_vertical_hint_filters_prompt_to_single_vertical(
        self, router, mock_llm
    ):
        await router.classify("Code the diagnosis", [], "org-1", vertical_hint="healthcare")
        messages = mock_llm.generate.call_args.args[0]
        prompt = messages[0].content
        assert "patient_summary" in prompt

    @pytest.mark.asyncio
    async def test_classify_hint_improves_accuracy_by_reducing_options(
        self, router, mock_llm
    ):
        await router.classify("Code the diagnosis", [], "org-1", vertical_hint="healthcare")
        messages = mock_llm.generate.call_args.args[0]
        prompt = messages[0].content
        # Other verticals should NOT appear in the prompt
        assert "cma_report" not in prompt
        assert "study_guide" not in prompt


# ---------------------------------------------------------------------------
# Short-circuit for named workflows
# ---------------------------------------------------------------------------

class TestShortCircuit:
    """Skip LLM when workflow_name is directly provided."""

    @pytest.mark.asyncio
    async def test_classify_skips_llm_when_workflow_name_provided(
        self, router, mock_llm, mock_parser
    ):
        mock_parser.load_by_name = MagicMock(
            return_value=MagicMock(vertical="healthcare", name="patient_summary")
        )
        result = await router.classify(
            "Summarize", [], "org-1", workflow_name="patient_summary"
        )
        mock_llm.generate.assert_not_awaited()
        assert result["workflow"] == "patient_summary"
        assert result["confidence"] == 1.0

    @pytest.mark.asyncio
    async def test_classify_short_circuit_validates_workflow_exists(
        self, router, mock_llm, mock_parser
    ):
        mock_parser.load_by_name = MagicMock(
            side_effect=WorkflowNotFoundError("Not found")
        )
        with pytest.raises(WorkflowNotFoundError):
            await router.classify(
                "Summarize", [], "org-1", workflow_name="nonexistent"
            )


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:
    """LLM failure modes."""

    @pytest.mark.asyncio
    async def test_classify_handles_llm_timeout(
        self, router, mock_llm
    ):
        mock_llm.generate.side_effect = asyncio.TimeoutError()
        result = await router.classify("Code the diagnosis", [], "org-1")
        assert result is None

    @pytest.mark.asyncio
    async def test_classify_handles_malformed_llm_response(
        self, router, mock_llm
    ):
        mock_llm.generate.return_value = MagicMock(content="This is not valid JSON at all")
        result = await router.classify("Code the diagnosis", [], "org-1")
        assert result is None
