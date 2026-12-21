"""Tests for vertical-agnostic classifier behavior.

TDD RED phase: verifies CATEGORY_TO_VERTICAL is gone and classifier
uses detected_vertical from workflow state instead.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

from app.platform.config.verticals import DEFAULT_VERTICAL


class TestClassifierVerticalAgnostic:
    """Verify classifier no longer maps categories to hardcoded verticals."""

    def test_classifier_no_category_to_vertical_mapping(self):
        """CATEGORY_TO_VERTICAL dict should no longer exist."""
        import app.features.agents.core.classifier as mod
        assert not hasattr(mod, "CATEGORY_TO_VERTICAL"), (
            "CATEGORY_TO_VERTICAL should be deleted — verticals are now free-text"
        )

    @pytest.mark.asyncio
    async def test_classifier_uses_detected_vertical_from_state(self):
        """Classifier should read detected_vertical from state."""
        from app.features.agents.core.classifier import DocumentClassifierAgent

        mock_intel_svc = AsyncMock()
        mock_response = MagicMock()
        mock_response.primary_category = "recipe"
        mock_response.confidence = 0.92
        mock_response.reasoning = "Detected as recipe"
        mock_intel_svc.classify_document = AsyncMock(return_value=mock_response)

        agent = DocumentClassifierAgent(
            intelligence_service=mock_intel_svc,
            llm_provider=AsyncMock(),
            circuit_breaker=MagicMock(),
        )

        result = await agent._execute_impl(
            config={"document_id": "doc-1"},
            state={"user_id": "user-1", "detected_vertical": "culinary"},
            org_id="org-1",
        )

        assert result["vertical"] == "culinary"

    @pytest.mark.asyncio
    async def test_classifier_missing_vertical_falls_back_to_general(self):
        """Without detected_vertical in state, should fall back to DEFAULT_VERTICAL."""
        from app.features.agents.core.classifier import DocumentClassifierAgent

        mock_intel_svc = AsyncMock()
        mock_response = MagicMock()
        mock_response.primary_category = "other"
        mock_response.confidence = 0.5
        mock_response.reasoning = "Unknown type"
        mock_intel_svc.classify_document = AsyncMock(return_value=mock_response)

        agent = DocumentClassifierAgent(
            intelligence_service=mock_intel_svc,
            llm_provider=AsyncMock(),
            circuit_breaker=MagicMock(),
        )

        result = await agent._execute_impl(
            config={"document_id": "doc-2"},
            state={"user_id": "user-1"},
            org_id="org-1",
        )

        assert result["vertical"] == DEFAULT_VERTICAL
        assert result["vertical"] == "general"
