"""TDD tests for LangGraph workflow state module.

Tests written FIRST — RED until state.py is implemented.
Verifies: TypedDict shape, merge_results reducer, state_to_legacy_dict conversion.
"""

import json
from typing import Any

import pytest


class TestLangGraphWorkflowState:
    """Test LangGraphWorkflowState TypedDict creation and shape."""

    def test_state_has_required_fields(self):
        """State TypedDict can be created with all required fields."""
        from app.features.agents.orchestrator.langgraph.state import (
            LangGraphWorkflowState,
        )

        state: LangGraphWorkflowState = {
            "query": "Summarize this document",
            "document_ids": ["doc-1", "doc-2"],
            "user_id": "user-123",
            "org_id": "org-456",
            "execution_id": "exec-789",
            "tier": "pro",
            "results": {},
            "rag_context": None,
            "steps_completed": 0,
            "step_names": [],
            "status": "running",
            "error": None,
        }

        assert state["query"] == "Summarize this document"
        assert state["document_ids"] == ["doc-1", "doc-2"]
        assert state["user_id"] == "user-123"
        assert state["org_id"] == "org-456"
        assert state["execution_id"] == "exec-789"
        assert state["tier"] == "pro"
        assert state["results"] == {}
        assert state["rag_context"] is None
        assert state["steps_completed"] == 0
        assert state["step_names"] == []
        assert state["status"] == "running"
        assert state["error"] is None

    def test_state_is_json_serializable(self):
        """State can be serialized to JSON for checkpointing."""
        from app.features.agents.orchestrator.langgraph.state import (
            LangGraphWorkflowState,
        )

        state: LangGraphWorkflowState = {
            "query": "Test query",
            "document_ids": ["doc-1"],
            "user_id": "user-1",
            "org_id": "org-1",
            "execution_id": "exec-1",
            "tier": "free",
            "results": {"classify": {"category": "lab_report"}},
            "rag_context": {"text": "context", "token_count": 100},
            "steps_completed": 1,
            "step_names": ["classify"],
            "status": "running",
            "error": None,
        }

        serialized = json.dumps(state)
        deserialized = json.loads(serialized)
        assert deserialized == state


class TestMergeResults:
    """Test merge_results reducer function."""

    def test_merge_empty_with_new(self):
        """Merging into empty dict adds the new key."""
        from app.features.agents.orchestrator.langgraph.state import merge_results

        existing: dict[str, Any] = {}
        new = {"classify": {"category": "lab_report"}}
        merged = merge_results(existing, new)
        assert merged == {"classify": {"category": "lab_report"}}

    def test_merge_preserves_existing(self):
        """Merging does not overwrite existing keys."""
        from app.features.agents.orchestrator.langgraph.state import merge_results

        existing = {"classify": {"category": "lab_report"}}
        new = {"extract": {"entities": ["aspirin"]}}
        merged = merge_results(existing, new)
        assert merged == {
            "classify": {"category": "lab_report"},
            "extract": {"entities": ["aspirin"]},
        }

    def test_merge_does_not_overwrite_existing_key(self):
        """If a key already exists, it is NOT overwritten."""
        from app.features.agents.orchestrator.langgraph.state import merge_results

        existing = {"classify": {"category": "old_value"}}
        new = {"classify": {"category": "new_value"}}
        merged = merge_results(existing, new)
        assert merged["classify"]["category"] == "old_value"

    def test_merge_multiple_new_keys(self):
        """Multiple new keys are all added."""
        from app.features.agents.orchestrator.langgraph.state import merge_results

        existing = {"a": 1}
        new = {"b": 2, "c": 3}
        merged = merge_results(existing, new)
        assert merged == {"a": 1, "b": 2, "c": 3}

    def test_merge_does_not_mutate_existing(self):
        """Merge creates a new dict, does not mutate existing."""
        from app.features.agents.orchestrator.langgraph.state import merge_results

        existing = {"a": 1}
        new = {"b": 2}
        merged = merge_results(existing, new)
        assert "b" not in existing
        assert merged == {"a": 1, "b": 2}


class TestStateToBridgeDict:
    """Test state_to_legacy_dict conversion for agent execute() calls."""

    def test_converts_to_legacy_format(self):
        """Converts LangGraph state to the dict format agents expect."""
        from app.features.agents.orchestrator.langgraph.state import (
            state_to_legacy_dict,
        )

        state = {
            "query": "Test query",
            "document_ids": ["doc-1"],
            "user_id": "user-1",
            "org_id": "org-1",
            "execution_id": "exec-1",
            "tier": "free",
            "results": {"classify": {"category": "lab_report"}},
            "rag_context": None,
            "steps_completed": 1,
            "step_names": ["classify"],
            "status": "running",
            "error": None,
        }

        legacy = state_to_legacy_dict(state)

        # Should include query, document_ids, user_id, and flattened results
        assert legacy["query"] == "Test query"
        assert legacy["document_ids"] == ["doc-1"]
        assert legacy["user_id"] == "user-1"
        assert legacy["classify"] == {"category": "lab_report"}

    def test_includes_rag_context_when_present(self):
        """RAG context is included as _rag_context key."""
        from app.features.agents.orchestrator.langgraph.state import (
            state_to_legacy_dict,
        )

        state = {
            "query": "Test",
            "document_ids": [],
            "user_id": "u1",
            "org_id": "o1",
            "execution_id": "e1",
            "tier": "free",
            "results": {},
            "rag_context": {"text": "retrieved text", "token_count": 50},
            "steps_completed": 0,
            "step_names": [],
            "status": "running",
            "error": None,
        }

        legacy = state_to_legacy_dict(state)
        assert legacy["_rag_context"] == {"text": "retrieved text", "token_count": 50}

    def test_excludes_rag_context_when_none(self):
        """When rag_context is None, _rag_context key is absent."""
        from app.features.agents.orchestrator.langgraph.state import (
            state_to_legacy_dict,
        )

        state = {
            "query": "Test",
            "document_ids": [],
            "user_id": "u1",
            "org_id": "o1",
            "execution_id": "e1",
            "tier": "free",
            "results": {},
            "rag_context": None,
            "steps_completed": 0,
            "step_names": [],
            "status": "running",
            "error": None,
        }

        legacy = state_to_legacy_dict(state)
        assert "_rag_context" not in legacy


class TestCreateInitialState:
    """Test create_initial_state factory function."""

    def test_creates_valid_initial_state(self):
        """Creates a properly initialized state dict."""
        from app.features.agents.orchestrator.langgraph.state import (
            create_initial_state,
        )

        state = create_initial_state(
            query="Summarize the document",
            document_ids=["doc-1"],
            user_id="user-1",
            org_id="org-1",
            execution_id="exec-1",
            tier="pro",
        )

        assert state["query"] == "Summarize the document"
        assert state["document_ids"] == ["doc-1"]
        assert state["user_id"] == "user-1"
        assert state["org_id"] == "org-1"
        assert state["execution_id"] == "exec-1"
        assert state["tier"] == "pro"
        assert state["results"] == {}
        assert state["rag_context"] is None
        assert state["steps_completed"] == 0
        assert state["step_names"] == []
        assert state["status"] == "running"
        assert state["error"] is None
