"""Tests for unconstrained DocumentCategory in schemas.

TDD RED phase: verifies that schemas accept any string for category
fields, not just the 15 hardcoded DocumentCategory enum values.
"""

import pytest

from app.features.intelligence.schemas import (
    CategoryScore,
    ClassificationResponse,
    ClassificationHistoryItem,
    ManualClassificationRequest,
)


class TestUnconstrainedCategory:
    """Category fields should accept any string, not just DocumentCategory enum."""

    def test_category_score_accepts_any_string(self):
        score = CategoryScore(category="recipe", confidence=0.95)
        assert score.category == "recipe"

    def test_category_score_accepts_old_enum_values(self):
        score = CategoryScore(category="medical", confidence=0.9)
        assert score.category == "medical"

    def test_classification_response_accepts_any_string(self):
        resp = ClassificationResponse(
            document_id="doc-1",
            primary_category="culinary_recipe",
            confidence=0.88,
            classifier_used="setfit",
        )
        assert resp.primary_category == "culinary_recipe"

    def test_classification_history_accepts_any_string(self):
        from datetime import datetime
        item = ClassificationHistoryItem(
            id="cls-1",
            category="architectural_blueprint",
            confidence=0.85,
            is_manual_override=False,
            classifier_type="enrichment",
            created_at=datetime.utcnow(),
        )
        assert item.category == "architectural_blueprint"

    def test_manual_classification_accepts_any_string(self):
        req = ManualClassificationRequest(
            category="music_score",
            reasoning="This is sheet music",
        )
        assert req.category == "music_score"
