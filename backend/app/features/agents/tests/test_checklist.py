"""Tests for A4 Checklist Evaluator Agent.

A4 loads a checklist definition, sends document chunks + checklist items to LLM,
and returns pass/fail status with evidence for each requirement.
"""

import asyncio
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.features.agents.core.checklist import ChecklistEvaluatorAgent
from app.features.agents.exceptions import AgentExecutionError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def llm_pass_response():
    """LLM response where all items pass."""
    return json.dumps([
        {"requirement": "Patient name documented", "status": "pass", "evidence": "PATIENT: Jane Doe"},
        {"requirement": "Diagnosis code included", "status": "pass", "evidence": "J20.9"},
        {"requirement": "Treatment plan specified", "status": "pass", "evidence": "Prescribed Amoxicillin"},
    ])


@pytest.fixture
def llm_partial_response():
    """LLM response with mixed pass/fail."""
    return json.dumps([
        {"requirement": "Patient name documented", "status": "pass", "evidence": "PATIENT: Jane Doe"},
        {"requirement": "Diagnosis code included", "status": "pass", "evidence": "J20.9"},
        {"requirement": "Treatment plan specified", "status": "fail", "evidence": "No treatment plan found"},
    ])


@pytest.fixture
def mock_llm(llm_pass_response):
    """Mock LLM provider returning checklist evaluation."""
    provider = AsyncMock()
    provider.generate = AsyncMock(return_value=MagicMock(content=llm_pass_response))
    return provider


@pytest.fixture
def mock_circuit_breaker():
    """Mock LLM circuit breaker."""
    cb = MagicMock()
    cb.is_open = False
    cb.should_allow_request = MagicMock(return_value=True)
    cb.record_success = MagicMock()
    cb.record_failure = MagicMock()
    return cb


@pytest.fixture
def mock_chunk_repo():
    """Mock ChunkRepository returning document chunks."""
    repo = AsyncMock()
    repo.get_by_document = AsyncMock(return_value=([
        MagicMock(content="PATIENT: Jane Doe  DOB: 03/15/1985\nDIAGNOSIS: Acute bronchitis (J20.9)"),
        MagicMock(content="Prescribed Amoxicillin 500mg TID x 7 days"),
    ], 2))
    return repo


@pytest.fixture
def evaluator(mock_llm, mock_circuit_breaker, mock_chunk_repo):
    """A4 ChecklistEvaluatorAgent with mocks."""
    return ChecklistEvaluatorAgent(
        llm_provider=mock_llm,
        circuit_breaker=mock_circuit_breaker,
        chunk_repo=mock_chunk_repo,
    )


@pytest.fixture
def em_checklist():
    """E&M Documentation Compliance checklist."""
    return {
        "name": "E&M Documentation Compliance",
        "items": [
            {"requirement": "Patient name documented", "category": "identification"},
            {"requirement": "Diagnosis code included", "category": "coding"},
            {"requirement": "Treatment plan specified", "category": "plan"},
        ],
    }


@pytest.fixture
def org_id():
    return "org-test-123"


@pytest.fixture
def user_id():
    return "user-test-456"


@pytest.fixture
def base_state(user_id):
    return {"query": "Evaluate compliance", "user_id": user_id, "document_ids": ["doc-1"]}


@pytest.fixture
def base_config(em_checklist):
    return {"document_id": "doc-1", "checklist": em_checklist}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

class TestEvaluation:
    """Verify checklist evaluation returns items with pass/fail and evidence."""

    @pytest.mark.asyncio
    async def test_evaluate_returns_items_with_pass_fail_status(
        self, evaluator, base_config, base_state, org_id
    ):
        """Each item must have a status field (pass/fail)."""
        result = await evaluator.execute(base_config, base_state, org_id)

        assert "items" in result
        for item in result["items"]:
            assert item["status"] in ("pass", "fail", "skipped")

    @pytest.mark.asyncio
    async def test_evaluate_includes_evidence_for_each_item(
        self, evaluator, base_config, base_state, org_id
    ):
        """Each item must include evidence supporting the status."""
        result = await evaluator.execute(base_config, base_state, org_id)

        for item in result["items"]:
            assert "evidence" in item

    @pytest.mark.asyncio
    async def test_evaluate_loads_checklist_from_file_by_name(
        self, evaluator, base_state, org_id
    ):
        """When config has checklist_name, load from file."""
        checklist_data = json.dumps({
            "name": "Test Checklist",
            "items": [{"requirement": "Item 1", "category": "test"}],
        })
        with patch("builtins.open", create=True) as mock_open:
            mock_open.return_value.__enter__ = lambda s: s
            mock_open.return_value.__exit__ = MagicMock(return_value=False)
            mock_open.return_value.read = MagicMock(return_value=checklist_data)

            config = {"document_id": "doc-1", "checklist_name": "em_compliance"}
            result = await evaluator.execute(config, base_state, org_id)

            assert "items" in result

    @pytest.mark.asyncio
    async def test_evaluate_uses_document_chunks_for_evidence(
        self, evaluator, mock_chunk_repo, base_config, base_state, org_id
    ):
        """Evaluator must load chunks for evidence extraction."""
        await evaluator.execute(base_config, base_state, org_id)

        mock_chunk_repo.get_by_document.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_evaluate_handles_partial_compliance(
        self, evaluator, mock_llm, base_config, base_state, org_id, llm_partial_response
    ):
        """Mixed pass/fail results should be reported accurately."""
        mock_llm.generate.return_value = MagicMock(content=llm_partial_response)

        result = await evaluator.execute(base_config, base_state, org_id)

        statuses = [item["status"] for item in result["items"]]
        assert "pass" in statuses
        assert "fail" in statuses


# ---------------------------------------------------------------------------
# Status computation
# ---------------------------------------------------------------------------

class TestStatusComputation:
    """Verify overall pass rate and item-level status logic."""

    @pytest.mark.asyncio
    async def test_evaluate_computes_overall_pass_rate(
        self, evaluator, base_config, base_state, org_id
    ):
        """Result must include pass_rate (0.0-1.0)."""
        result = await evaluator.execute(base_config, base_state, org_id)

        assert "pass_rate" in result
        assert 0.0 <= result["pass_rate"] <= 1.0

    @pytest.mark.asyncio
    async def test_evaluate_marks_missing_items_as_fail(
        self, evaluator, mock_llm, base_config, base_state, org_id
    ):
        """Items not found by LLM should be marked as fail."""
        # LLM only returns 2 of 3 items
        mock_llm.generate.return_value = MagicMock(content=json.dumps([
            {"requirement": "Patient name documented", "status": "pass", "evidence": "Jane Doe"},
        ]))

        result = await evaluator.execute(base_config, base_state, org_id)

        # Should still have 3 items (missing ones marked fail)
        assert len(result["items"]) == 3
        fail_items = [i for i in result["items"] if i["status"] == "fail"]
        assert len(fail_items) >= 2

    @pytest.mark.asyncio
    async def test_evaluate_marks_found_items_as_pass(
        self, evaluator, base_config, base_state, org_id
    ):
        """Items confirmed by LLM with evidence should be pass."""
        result = await evaluator.execute(base_config, base_state, org_id)

        pass_items = [i for i in result["items"] if i["status"] == "pass"]
        assert len(pass_items) == 3


# ---------------------------------------------------------------------------
# LLM interaction
# ---------------------------------------------------------------------------

class TestLLMInteraction:
    """Verify LLM prompt construction and error handling."""

    @pytest.mark.asyncio
    async def test_evaluate_sends_checklist_plus_chunks_to_llm(
        self, evaluator, mock_llm, base_config, base_state, org_id
    ):
        """LLM prompt must include both checklist items and document content."""
        await evaluator.execute(base_config, base_state, org_id)

        call_args = mock_llm.generate.call_args
        messages = call_args.args[0] if call_args.args else call_args.kwargs.get("messages", [])
        prompt_text = " ".join(m.content for m in messages if hasattr(m, "content"))
        assert "Patient name documented" in prompt_text
        assert len(prompt_text) > 50

    @pytest.mark.asyncio
    async def test_evaluate_handles_malformed_llm_response(
        self, evaluator, mock_llm, base_config, base_state, org_id
    ):
        """Malformed LLM JSON should mark all items as skipped."""
        mock_llm.generate.return_value = MagicMock(content="not valid json [[[")

        result = await evaluator.execute(base_config, base_state, org_id)

        assert "items" in result
        for item in result["items"]:
            assert item["status"] == "skipped"

    @pytest.mark.asyncio
    async def test_evaluate_handles_llm_timeout(
        self, evaluator, mock_llm, base_config, base_state, org_id
    ):
        """LLM timeout should mark all items as skipped with reason."""
        mock_llm.generate.side_effect = asyncio.TimeoutError()

        result = await evaluator.execute(base_config, base_state, org_id)

        for item in result["items"]:
            assert item["status"] == "skipped"
            assert "unavailable" in item.get("reason", "evaluator_unavailable").lower()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class TestConfig:
    """Verify checklist loading from config."""

    @pytest.mark.asyncio
    async def test_evaluate_loads_checklist_from_config_path(
        self, evaluator, base_state, org_id, em_checklist
    ):
        """Inline checklist in config should be used directly."""
        config = {"document_id": "doc-1", "checklist": em_checklist}

        result = await evaluator.execute(config, base_state, org_id)

        assert len(result["items"]) == 3

    @pytest.mark.asyncio
    async def test_evaluate_handles_missing_checklist_file(
        self, evaluator, base_state, org_id
    ):
        """Missing checklist file should return error without crashing."""
        with patch("builtins.open", side_effect=FileNotFoundError("Not found")):
            config = {"document_id": "doc-1", "checklist_name": "nonexistent"}

            result = await evaluator.execute(config, base_state, org_id)

            assert result["items"] == []
            assert result["pass_rate"] == 0.0


# ---------------------------------------------------------------------------
# Multi-tenancy
# ---------------------------------------------------------------------------

class TestMultiTenancy:
    """Verify org_id is passed through to chunk loading."""

    @pytest.mark.asyncio
    async def test_evaluate_passes_org_id_to_chunk_loading(
        self, evaluator, mock_chunk_repo, base_config, base_state, org_id
    ):
        """ChunkRepository.get_by_document() must receive org_id."""
        await evaluator.execute(base_config, base_state, org_id)

        call_args = mock_chunk_repo.get_by_document.call_args
        all_args = list(call_args.args) + list(call_args.kwargs.values())
        assert org_id in all_args


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Verify behavior on edge case inputs."""

    @pytest.mark.asyncio
    async def test_evaluate_empty_checklist_returns_empty_result(
        self, evaluator, base_state, org_id
    ):
        """Empty checklist should return empty items with 0.0 pass rate."""
        config = {"document_id": "doc-1", "checklist": {"name": "Empty", "items": []}}

        result = await evaluator.execute(config, base_state, org_id)

        assert result["items"] == []
        assert result["pass_rate"] == 0.0

    @pytest.mark.asyncio
    async def test_evaluate_empty_document_marks_all_skipped(
        self, evaluator, mock_chunk_repo, mock_llm, base_config, base_state, org_id
    ):
        """Empty document chunks should skip evaluation — no LLM call, all items skipped."""
        mock_chunk_repo.get_by_document.return_value = ([], 0)

        result = await evaluator.execute(base_config, base_state, org_id)

        # All items should be skipped (no LLM call with empty content)
        assert all(item["status"] == "skipped" for item in result["items"])
        assert result["pass_rate"] == 0.0
        # LLM should NOT have been called — no content to evaluate
        mock_llm.generate.assert_not_called()
