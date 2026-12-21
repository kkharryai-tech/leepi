"""Tests for ConditionParser — safe YAML condition evaluation via simpleeval.

Validates comparison operators, boolean logic, list membership, nested field
access, and security (rejects injection attempts).
"""

import pytest

from app.features.agents.orchestrator.conditions import ConditionParser


@pytest.fixture
def parser():
    return ConditionParser()


@pytest.fixture
def lab_result():
    return {"category": "lab_report", "confidence": 0.85, "entity_count": 5, "status": "active"}


# ---------------------------------------------------------------------------
# Safe expression parser — comparison operators
# ---------------------------------------------------------------------------

class TestComparisonOperators:
    """Verify all comparison operators work correctly."""

    def test_parse_equality_string_condition(self, parser, lab_result):
        assert parser.evaluate('category == "lab_report"', lab_result) is True

    def test_parse_equality_numeric_condition(self, parser, lab_result):
        assert parser.evaluate("confidence == 0.85", lab_result) is True

    def test_parse_greater_than_condition(self, parser, lab_result):
        assert parser.evaluate("confidence > 0.5", lab_result) is True
        assert parser.evaluate("confidence > 0.9", lab_result) is False

    def test_parse_greater_equal_condition(self, parser, lab_result):
        assert parser.evaluate("confidence >= 0.85", lab_result) is True
        assert parser.evaluate("confidence >= 0.86", lab_result) is False

    def test_parse_less_than_condition(self, parser, lab_result):
        assert parser.evaluate("confidence < 0.9", lab_result) is True
        assert parser.evaluate("confidence < 0.5", lab_result) is False

    def test_parse_less_equal_condition(self, parser, lab_result):
        assert parser.evaluate("confidence <= 0.85", lab_result) is True
        assert parser.evaluate("confidence <= 0.84", lab_result) is False

    def test_parse_not_equal_condition(self, parser, lab_result):
        assert parser.evaluate('category != "clinical_note"', lab_result) is True
        assert parser.evaluate('category != "lab_report"', lab_result) is False

    def test_parse_in_list_condition(self, parser, lab_result):
        assert parser.evaluate('category in ["lab_report", "radiology"]', lab_result) is True
        assert parser.evaluate('category in ["clinical_note"]', lab_result) is False

    def test_parse_not_in_list_condition(self, parser, lab_result):
        assert parser.evaluate('category not in ["clinical_note", "discharge"]', lab_result) is True


# ---------------------------------------------------------------------------
# Evaluation against result dicts
# ---------------------------------------------------------------------------

class TestEvaluation:
    """Verify evaluation against step result dicts."""

    def test_evaluate_condition_against_result_dict(self, parser, lab_result):
        assert parser.evaluate('category == "lab_report" and confidence >= 0.8', lab_result) is True

    def test_evaluate_nested_field_access(self, parser):
        result = {"classification": {"category": "lab_report", "confidence": 0.9}}
        assert parser.evaluate('classification["category"] == "lab_report"', result) is True

    def test_evaluate_returns_false_for_missing_field(self, parser):
        result = {"category": "lab_report"}
        assert parser.evaluate("confidence > 0.5", result) is False


# ---------------------------------------------------------------------------
# Security — injection prevention
# ---------------------------------------------------------------------------

class TestSecurity:
    """Verify rejection of injection attempts."""

    def test_rejects_eval_injection_attempt(self, parser, lab_result):
        with pytest.raises(Exception):
            parser.evaluate("eval('malicious_code')", lab_result)

    def test_rejects_import_injection_attempt(self, parser, lab_result):
        with pytest.raises(Exception):
            parser.evaluate('__import__("os").system("ls")', lab_result)

    def test_rejects_dunder_access_attempt(self, parser, lab_result):
        with pytest.raises(Exception):
            parser.evaluate('category.__class__.__bases__', lab_result)

    def test_rejects_function_call_in_condition(self, parser, lab_result):
        with pytest.raises(Exception):
            parser.evaluate('len(category) > 5', lab_result)
