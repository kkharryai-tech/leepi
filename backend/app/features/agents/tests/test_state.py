"""Tests for WorkflowState — step result tracking, chunk cache, checkpointing.

RED phase: All tests written first, all should FAIL until implementation.
"""

import pytest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def empty_state():
    from app.features.agents.orchestrator.state import WorkflowState
    return WorkflowState(query="Code this record", document_ids=["doc-1"])


# ---------------------------------------------------------------------------
# State management tests
# ---------------------------------------------------------------------------

class TestStateManagement:
    """Tests for step result storage and retrieval."""

    def test_state_creation_with_query_and_doc_ids(self):
        from app.features.agents.orchestrator.state import WorkflowState
        state = WorkflowState(query="test query", document_ids=["doc-1", "doc-2"])
        assert state.query == "test query"
        assert state.document_ids == ["doc-1", "doc-2"]

    def test_state_set_step_result_stores_by_step_name(self, empty_state):
        empty_state.set_step_result("classify", {"type": "medical", "confidence": 0.9})
        assert "classify" in empty_state._results

    def test_state_get_step_result_returns_stored_value(self, empty_state):
        data = {"type": "medical", "confidence": 0.9}
        empty_state.set_step_result("classify", data)
        result = empty_state.get_step_result("classify")
        assert result == data

    def test_state_get_step_result_returns_none_for_missing(self, empty_state):
        result = empty_state.get_step_result("nonexistent")
        assert result is None

    def test_state_to_dict_returns_all_accumulated_results(self, empty_state):
        empty_state.set_step_result("classify", {"type": "medical"})
        empty_state.set_step_result("extract", {"medications": []})
        result = empty_state.to_dict()
        assert "classify" in result
        assert "extract" in result
        assert result["query"] == "Code this record"

    def test_state_input_accessible_as_query_and_doc_ids(self, empty_state):
        assert empty_state.query == "Code this record"
        assert empty_state.document_ids == ["doc-1"]

    def test_state_tracks_current_step_index(self, empty_state):
        assert empty_state.current_step_index == 0
        empty_state.set_step_result("classify", {"type": "medical"})
        empty_state.increment_step()
        assert empty_state.current_step_index == 1

    def test_state_is_immutable_for_completed_steps(self, empty_state):
        empty_state.set_step_result("classify", {"type": "medical"})
        # Overwriting a completed step should raise
        with pytest.raises(ValueError, match="already completed"):
            empty_state.set_step_result("classify", {"type": "legal"})


# ---------------------------------------------------------------------------
# Chunk cache tests
# ---------------------------------------------------------------------------

class TestChunkCache:
    """Tests for document chunk caching within workflow state."""

    def test_state_get_cached_chunks_returns_none_when_empty(self, empty_state):
        result = empty_state.get_cached_chunks("doc-1")
        assert result is None

    def test_state_set_cached_chunks_stores_by_doc_id(self, empty_state):
        chunks = [{"content": "chunk 1"}, {"content": "chunk 2"}]
        empty_state.set_cached_chunks("doc-1", chunks)
        assert empty_state.get_cached_chunks("doc-1") is not None

    def test_state_get_cached_chunks_returns_stored_chunks(self, empty_state):
        chunks = [{"content": "chunk 1"}, {"content": "chunk 2"}]
        empty_state.set_cached_chunks("doc-1", chunks)
        result = empty_state.get_cached_chunks("doc-1")
        assert result == chunks


# ---------------------------------------------------------------------------
# Checkpoint serialization tests
# ---------------------------------------------------------------------------

class TestCheckpoint:
    """Tests for checkpoint serialization."""

    def test_state_to_checkpoint_serializes_all_completed_steps(self, empty_state):
        empty_state.set_step_result("classify", {"type": "medical"})
        empty_state.set_step_result("extract", {"medications": []})
        checkpoint = empty_state.to_checkpoint()
        assert "classify" in checkpoint
        assert "extract" in checkpoint

    def test_state_to_checkpoint_excludes_chunk_cache(self, empty_state):
        empty_state.set_step_result("classify", {"type": "medical"})
        empty_state.set_cached_chunks("doc-1", [{"content": "chunk"}])
        checkpoint = empty_state.to_checkpoint()
        assert "_chunk_cache" not in checkpoint
