"""Tests for BranchEngine — hybrid YAML conditions + Python branch functions.

BranchEngine evaluates transitions: tries YAML conditions first, then Python
branch functions, then default fallback. Logs every decision for debugging.
"""

import logging
import pytest
from unittest.mock import MagicMock

from app.features.agents.orchestrator.conditions import ConditionParser
from app.features.agents.orchestrator.branching import BranchEngine
from app.features.agents.branches.registry import BranchRegistry
from app.features.agents.exceptions import BranchResolutionError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def condition_parser():
    return ConditionParser()


@pytest.fixture
def branch_registry():
    return BranchRegistry()


@pytest.fixture
def branch_engine(condition_parser, branch_registry):
    return BranchEngine(
        condition_parser=condition_parser,
        branch_registry=branch_registry,
    )


@pytest.fixture
def sample_transitions():
    return [
        {"when": 'category == "lab_report"', "goto": "extract_lab"},
        {"when": 'category == "clinical_note"', "goto": "extract_clinical"},
        {"default": "extract_generic"},
    ]


@pytest.fixture
def branch_transitions():
    return [
        {"branch": "medical_document_router"},
    ]


@pytest.fixture
def lab_result():
    return {"category": "lab_report", "confidence": 0.94}


@pytest.fixture
def clinical_result():
    return {"category": "clinical_note", "confidence": 0.88}


@pytest.fixture
def unknown_result():
    return {"category": "unknown", "confidence": 0.3}


# ---------------------------------------------------------------------------
# BranchRegistry
# ---------------------------------------------------------------------------

class TestBranchRegistry:
    """Verify branch function registration and lookup."""

    def test_register_branch_stores_function_by_name(self, branch_registry):
        def my_branch(step_result, state):
            return "next_step"

        branch_registry.register("my_branch", my_branch)
        assert branch_registry.get("my_branch") is my_branch

    def test_register_branch_decorator_syntax(self, branch_registry):
        @branch_registry.decorator("decorated_branch")
        def my_branch(step_result, state):
            return "next_step"

        assert branch_registry.get("decorated_branch") is my_branch

    def test_get_branch_returns_registered_function(self, branch_registry):
        fn = lambda sr, s: "target"
        branch_registry.register("test_fn", fn)
        assert branch_registry.get("test_fn") is fn

    def test_get_branch_raises_for_unknown(self, branch_registry):
        with pytest.raises(KeyError):
            branch_registry.get("nonexistent_branch")

    def test_list_branches_returns_all_names(self, branch_registry):
        branch_registry.register("a", lambda sr, s: "x")
        branch_registry.register("b", lambda sr, s: "y")
        names = branch_registry.list_names()
        assert "a" in names
        assert "b" in names


# ---------------------------------------------------------------------------
# BranchEngine: YAML conditions
# ---------------------------------------------------------------------------

class TestYAMLConditions:
    """Verify YAML condition evaluation."""

    def test_evaluate_matches_first_true_condition(
        self, branch_engine, sample_transitions, lab_result
    ):
        target = branch_engine.evaluate(sample_transitions, lab_result, {})
        assert target == "extract_lab"

    def test_evaluate_skips_false_conditions(
        self, branch_engine, sample_transitions, clinical_result
    ):
        target = branch_engine.evaluate(sample_transitions, clinical_result, {})
        assert target == "extract_clinical"

    def test_evaluate_returns_default_when_no_match(
        self, branch_engine, sample_transitions, unknown_result
    ):
        target = branch_engine.evaluate(sample_transitions, unknown_result, {})
        assert target == "extract_generic"

    def test_evaluate_returns_none_when_no_transitions(self, branch_engine, lab_result):
        target = branch_engine.evaluate([], lab_result, {})
        assert target is None

    def test_evaluate_empty_transitions_returns_none(self, branch_engine, lab_result):
        target = branch_engine.evaluate([], lab_result, {})
        assert target is None


# ---------------------------------------------------------------------------
# BranchEngine: Python branches
# ---------------------------------------------------------------------------

class TestPythonBranches:
    """Verify Python branch function dispatch."""

    def test_evaluate_calls_branch_function_when_specified(
        self, branch_engine, branch_registry, lab_result
    ):
        branch_registry.register(
            "medical_document_router",
            lambda sr, s: "extract_lab_values"
        )
        transitions = [{"branch": "medical_document_router"}]

        target = branch_engine.evaluate(transitions, lab_result, {})
        assert target == "extract_lab_values"

    def test_evaluate_branch_function_receives_result_and_state(
        self, branch_engine, branch_registry, lab_result
    ):
        received = {}

        def capture_branch(step_result, state):
            received["step_result"] = step_result
            received["state"] = state
            return "next"

        branch_registry.register("capture", capture_branch)
        branch_engine.evaluate([{"branch": "capture"}], lab_result, {"key": "val"})

        assert received["step_result"] == lab_result
        assert received["state"] == {"key": "val"}

    def test_evaluate_branch_function_return_value_is_goto_target(
        self, branch_engine, branch_registry
    ):
        branch_registry.register("router", lambda sr, s: "specific_step")
        target = branch_engine.evaluate([{"branch": "router"}], {}, {})
        assert target == "specific_step"

    def test_evaluate_branch_function_error_falls_to_default(
        self, branch_engine, branch_registry
    ):
        def broken_branch(sr, s):
            raise ValueError("branch error")

        branch_registry.register("broken", broken_branch)
        transitions = [
            {"branch": "broken"},
            {"default": "fallback_step"},
        ]

        target = branch_engine.evaluate(transitions, {}, {})
        assert target == "fallback_step"


# ---------------------------------------------------------------------------
# BranchEngine: Hybrid (YAML first, then Python)
# ---------------------------------------------------------------------------

class TestHybridBranching:
    """Verify YAML conditions are checked before Python branches."""

    def test_evaluate_yaml_condition_checked_before_branch_function(
        self, branch_engine, branch_registry, lab_result
    ):
        branch_registry.register("router", lambda sr, s: "python_target")
        transitions = [
            {"when": 'category == "lab_report"', "goto": "yaml_target"},
            {"branch": "router"},
        ]

        target = branch_engine.evaluate(transitions, lab_result, {})
        assert target == "yaml_target"

    def test_evaluate_branch_function_used_when_no_yaml_conditions_match(
        self, branch_engine, branch_registry, unknown_result
    ):
        branch_registry.register("router", lambda sr, s: "python_target")
        transitions = [
            {"when": 'category == "lab_report"', "goto": "yaml_target"},
            {"branch": "router"},
        ]

        target = branch_engine.evaluate(transitions, unknown_result, {})
        assert target == "python_target"


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

class TestLogging:
    """Verify every branch decision is logged for debugging."""

    def test_evaluate_logs_matched_yaml_condition_with_goto_target(
        self, branch_engine, sample_transitions, lab_result, caplog
    ):
        with caplog.at_level(logging.INFO):
            branch_engine.evaluate(sample_transitions, lab_result, {})

        assert any("branch_taken" in r.message and "extract_lab" in r.message for r in caplog.records)

    def test_evaluate_logs_branch_function_name_and_returned_target(
        self, branch_engine, branch_registry, lab_result, caplog
    ):
        branch_registry.register("test_router", lambda sr, s: "target_step")

        with caplog.at_level(logging.INFO):
            branch_engine.evaluate([{"branch": "test_router"}], lab_result, {})

        assert any("branch_taken" in r.message and "test_router" in r.message for r in caplog.records)

    def test_evaluate_logs_default_fallback_used(
        self, branch_engine, unknown_result, caplog
    ):
        transitions = [
            {"when": 'category == "lab_report"', "goto": "extract_lab"},
            {"default": "fallback_step"},
        ]

        with caplog.at_level(logging.INFO):
            branch_engine.evaluate(transitions, unknown_result, {})

        assert any("branch_taken" in r.message and "default" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:
    """Verify error handling for missing targets and unresolvable branches."""

    def test_evaluate_branch_function_returns_nonexistent_step_raises_branch_resolution_error(
        self, branch_engine, branch_registry
    ):
        """When valid_steps is provided and target isn't in it, raise."""
        branch_registry.register("bad_router", lambda sr, s: "nonexistent_step")

        with pytest.raises(BranchResolutionError):
            branch_engine.evaluate(
                [{"branch": "bad_router"}], {}, {},
                valid_steps=["step_a", "step_b"],
            )

    def test_evaluate_no_match_and_no_default_returns_none(self, branch_engine):
        transitions = [
            {"when": 'category == "lab_report"', "goto": "extract_lab"},
        ]
        target = branch_engine.evaluate(transitions, {"category": "unknown"}, {})
        assert target is None
