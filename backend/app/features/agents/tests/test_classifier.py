"""Tests for A1 Document Classifier Agent.

A1 wraps IntelligenceService.classify_document() — does NOT call LLM directly.
Only new logic: category → vertical mapping + short-lived classification cache.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

from app.features.intelligence.models import DocumentCategory
from app.features.intelligence.schemas import (
    ClassificationRequest,
    ClassificationResponse,
    CategoryScore,
)
from app.features.agents.core.classifier import DocumentClassifierAgent
from app.features.agents.exceptions import AgentExecutionError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_intelligence_service():
    """Mock IntelligenceService — A1 wraps classify_document(), NOT rebuild it."""
    service = AsyncMock()
    service.classify_document = AsyncMock(return_value=ClassificationResponse(
        document_id="doc-1",
        primary_category=DocumentCategory.MEDICAL,
        confidence=0.94,
        all_categories=[CategoryScore(category=DocumentCategory.MEDICAL, confidence=0.94)],
        reasoning="Contains patient data, diagnoses, medications",
        classifier_used="llm",
    ))
    return service


@pytest.fixture
def classifier(mock_intelligence_service, mock_circuit_breaker, mock_llm_provider):
    """A1 wraps IntelligenceService.classify_document() + adds vertical mapping."""
    return DocumentClassifierAgent(
        intelligence_service=mock_intelligence_service,
        llm_provider=mock_llm_provider,
        circuit_breaker=mock_circuit_breaker,
        max_chars=2000,
    )


@pytest.fixture
def medical_text():
    return (
        "PATIENT: Jane Doe  DOB: 03/15/1985  DISCHARGE DATE: 01/20/2026\n"
        "DIAGNOSIS: Acute bronchitis (J20.9)\n"
        "MEDICATIONS: Amoxicillin 500mg TID x 7 days..."
    )


@pytest.fixture
def real_estate_text():
    return (
        "PURCHASE AND SALE AGREEMENT\n"
        "Property: 123 Oak Street, Portland OR 97201\n"
        "Buyer: John Smith  Seller: Acme Properties LLC\n"
        "Purchase Price: $450,000..."
    )


@pytest.fixture
def org_id():
    return "org-test-123"


@pytest.fixture
def user_id():
    return "user-test-456"


# ---------------------------------------------------------------------------
# Classification (delegates to IntelligenceService)
# ---------------------------------------------------------------------------

class TestClassifyDelegation:
    """Verify A1 delegates to IntelligenceService.classify_document()."""

    @pytest.mark.asyncio
    async def test_classify_calls_intelligence_service_classify_document(
        self, classifier, mock_intelligence_service, org_id, user_id
    ):
        """A1 must call IntelligenceService.classify_document(), not LLM directly."""
        config = {"document_id": "doc-1"}
        state = {"query": "Classify this document", "user_id": user_id}

        await classifier.execute(config, state, org_id)

        mock_intelligence_service.classify_document.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_classify_returns_type_confidence_vertical(
        self, classifier, org_id, user_id
    ):
        """Result must include type, confidence, and vertical fields."""
        config = {"document_id": "doc-1"}
        state = {"query": "Classify this document", "user_id": user_id}

        result = await classifier.execute(config, state, org_id)

        assert "type" in result
        assert "confidence" in result
        assert "vertical" in result

    @pytest.mark.asyncio
    async def test_classify_uses_detected_vertical_from_state(
        self, classifier, mock_intelligence_service, org_id, user_id
    ):
        """Classifier uses detected_vertical from state (populated during upload)."""
        config = {"document_id": "doc-1"}
        state = {"query": "Classify", "user_id": user_id, "detected_vertical": "healthcare"}

        result = await classifier.execute(config, state, org_id)

        assert result["vertical"] == "healthcare"

    @pytest.mark.asyncio
    async def test_classify_defaults_to_general_when_no_detected_vertical(
        self, classifier, mock_intelligence_service, org_id, user_id
    ):
        """Without detected_vertical in state, falls back to 'general'."""
        config = {"document_id": "doc-1"}
        state = {"query": "Classify", "user_id": user_id}

        result = await classifier.execute(config, state, org_id)

        assert result["vertical"] == "general"

    @pytest.mark.asyncio
    async def test_classify_uses_arbitrary_vertical_from_state(
        self, classifier, mock_intelligence_service, org_id, user_id
    ):
        """Any free-text vertical from state is passed through."""
        config = {"document_id": "doc-1"}
        state = {"query": "Classify", "user_id": user_id, "detected_vertical": "culinary"}

        result = await classifier.execute(config, state, org_id)

        assert result["vertical"] == "culinary"

    @pytest.mark.asyncio
    async def test_classify_passes_org_id_and_user_id_to_service(
        self, classifier, mock_intelligence_service, org_id, user_id
    ):
        """Must pass org_id and user_id for multi-tenancy and audit."""
        config = {"document_id": "doc-1"}
        state = {"query": "Classify", "user_id": user_id}

        await classifier.execute(config, state, org_id)

        call_kwargs = mock_intelligence_service.classify_document.call_args
        assert call_kwargs.kwargs["org_id"] == org_id
        assert call_kwargs.kwargs["user_id"] == user_id


# ---------------------------------------------------------------------------
# Vertical from state (vertical-agnostic — uses detected_vertical from upload)
# ---------------------------------------------------------------------------

class TestVerticalFromState:
    """Verify classifier reads vertical from state, not category mapping."""

    @pytest.mark.asyncio
    async def test_classify_medical_with_detected_vertical(
        self, classifier, mock_intelligence_service, org_id, user_id
    ):
        """MEDICAL category + detected_vertical='healthcare' → healthcare."""
        mock_intelligence_service.classify_document.return_value = ClassificationResponse(
            document_id="doc-1",
            primary_category=DocumentCategory.MEDICAL,
            confidence=0.92,
            all_categories=[],
            reasoning="Medical record",
            classifier_used="llm",
        )
        config = {"document_id": "doc-1"}
        state = {"query": "Classify", "user_id": user_id, "detected_vertical": "healthcare"}

        result = await classifier.execute(config, state, org_id)

        assert result["vertical"] == "healthcare"
        assert result["type"] == "medical"

    @pytest.mark.asyncio
    async def test_classify_contract_without_detected_vertical_defaults_general(
        self, classifier, mock_intelligence_service, org_id, user_id
    ):
        """CONTRACT category without detected_vertical → general."""
        mock_intelligence_service.classify_document.return_value = ClassificationResponse(
            document_id="doc-1",
            primary_category=DocumentCategory.CONTRACT,
            confidence=0.90,
            all_categories=[],
            reasoning="Contract document",
            classifier_used="llm",
        )
        config = {"document_id": "doc-1"}
        state = {"query": "Classify", "user_id": user_id}

        result = await classifier.execute(config, state, org_id)

        assert result["vertical"] == "general"
        assert result["type"] == "contract"

    @pytest.mark.asyncio
    async def test_classify_with_novel_vertical(
        self, classifier, mock_intelligence_service, org_id, user_id
    ):
        """Any free-text vertical from upload pipeline is used."""
        mock_intelligence_service.classify_document.return_value = ClassificationResponse(
            document_id="doc-1",
            primary_category=DocumentCategory.TECHNICAL,
            confidence=0.87,
            all_categories=[],
            reasoning="Technical doc",
            classifier_used="llm",
        )
        config = {"document_id": "doc-1"}
        state = {"query": "Classify", "user_id": user_id, "detected_vertical": "architecture"}

        result = await classifier.execute(config, state, org_id)

        assert result["vertical"] == "architecture"

    @pytest.mark.asyncio
    async def test_classify_financial_with_detected_vertical(
        self, classifier, mock_intelligence_service, org_id, user_id
    ):
        """FINANCIAL + detected_vertical='finance' → finance."""
        mock_intelligence_service.classify_document.return_value = ClassificationResponse(
            document_id="doc-1",
            primary_category=DocumentCategory.FINANCIAL,
            confidence=0.91,
            all_categories=[],
            reasoning="Bank statement",
            classifier_used="llm",
        )
        config = {"document_id": "doc-1"}
        state = {"query": "Classify", "user_id": user_id, "detected_vertical": "finance"}

        result = await classifier.execute(config, state, org_id)

        assert result["vertical"] == "finance"

    @pytest.mark.asyncio
    async def test_classify_report_with_detected_vertical(
        self, classifier, mock_intelligence_service, org_id, user_id
    ):
        """REPORT + detected_vertical='research' → research."""
        mock_intelligence_service.classify_document.return_value = ClassificationResponse(
            document_id="doc-1",
            primary_category=DocumentCategory.REPORT,
            confidence=0.88,
            all_categories=[],
            reasoning="Research paper",
            classifier_used="llm",
        )
        config = {"document_id": "doc-1"}
        state = {"query": "Classify", "user_id": user_id, "detected_vertical": "research"}

        result = await classifier.execute(config, state, org_id)

        assert result["vertical"] == "research"
        assert result["type"] == "report"


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:
    """Verify graceful degradation when IntelligenceService fails."""

    @pytest.mark.asyncio
    async def test_classify_handles_intelligence_service_error_gracefully(
        self, classifier, mock_intelligence_service, org_id, user_id
    ):
        """When IntelligenceService errors, return fallback: unknown/0.0/general."""
        mock_intelligence_service.classify_document.side_effect = Exception(
            "LLM provider unavailable"
        )
        config = {"document_id": "doc-1"}
        state = {"query": "Classify", "user_id": user_id}

        result = await classifier.execute(config, state, org_id)

        assert result["type"] == "unknown"
        assert result["confidence"] == 0.0
        assert result["vertical"] == "general"

    @pytest.mark.asyncio
    async def test_classify_handles_empty_document_gracefully(
        self, classifier, org_id, user_id
    ):
        """Empty document_id in config should still work (fallback)."""
        config = {"document_id": ""}
        state = {"query": "Classify", "user_id": user_id}

        result = await classifier.execute(config, state, org_id)

        assert "type" in result
        assert "vertical" in result


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class TestConfig:
    """Verify configurable parameters."""

    def test_classify_max_chars_is_configurable(
        self, mock_intelligence_service, mock_circuit_breaker, mock_llm_provider
    ):
        """max_chars should be settable at construction time."""
        agent = DocumentClassifierAgent(
            intelligence_service=mock_intelligence_service,
            llm_provider=mock_llm_provider,
            circuit_breaker=mock_circuit_breaker,
            max_chars=5000,
        )
        assert agent._max_chars == 5000


# ---------------------------------------------------------------------------
# Classification cache
# ---------------------------------------------------------------------------

class TestClassificationCache:
    """Verify short-lived TTL cache keyed by (doc_id, org_id)."""

    @pytest.mark.asyncio
    async def test_classify_caches_result_by_doc_id(
        self, classifier, mock_intelligence_service, org_id, user_id
    ):
        """Second call with same doc_id + org_id should return cached result."""
        config = {"document_id": "doc-1"}
        state = {"query": "Classify", "user_id": user_id}

        result1 = await classifier.execute(config, state, org_id)
        result2 = await classifier.execute(config, state, org_id)

        assert result1 == result2

    @pytest.mark.asyncio
    async def test_classify_cache_hit_skips_service_call(
        self, classifier, mock_intelligence_service, org_id, user_id
    ):
        """Cached result must skip IntelligenceService call on second invocation."""
        config = {"document_id": "doc-1"}
        state = {"query": "Classify", "user_id": user_id}

        await classifier.execute(config, state, org_id)
        await classifier.execute(config, state, org_id)

        # Should be called only once — second call uses cache
        assert mock_intelligence_service.classify_document.await_count == 1
