"""Unit tests for POST /workflows/generate-and-run endpoint.

Phase 20b — Generate-and-Run Workflow UX.
TDD RED phase: Tests written before implementation.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi import HTTPException


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

VALID_DEFINITION = {
    "name": "budget_analysis",
    "vertical": "personal",
    "description": "Analyze budget from document",
    "steps": [
        {"agent": "retriever", "name": "retrieve_context", "config": {}},
        {"agent": "generator", "name": "generate_report", "config": {"format": "structured_json"}},
    ],
    "rag_config": {"enabled": True, "top_k": 10},
}


@pytest.fixture
def mock_current_user():
    """Mock authenticated user with pro tier."""
    user = MagicMock()
    user.id = "user-123"
    user.org_id = "org-456"
    user.subscription_tier = "pro"
    return user


@pytest.fixture
def mock_generation_result():
    """Mock successful generation result."""
    from app.features.agents.generation import GenerateWorkflowResult
    return GenerateWorkflowResult(
        definition=VALID_DEFINITION,
        reasoning="Created a 2-step budget workflow",
        validation={"valid": True, "errors": [], "warnings": []},
        error=None,
    )


@pytest.fixture
def mock_generation_result_failed():
    """Mock failed generation result."""
    from app.features.agents.generation import GenerateWorkflowResult
    return GenerateWorkflowResult(
        definition=None,
        reasoning="",
        validation={"valid": False, "errors": ["Parse failure"], "warnings": []},
        error="Failed to parse LLM output",
    )


@pytest.fixture
def mock_guard():
    """Mock concurrency guard that allows acquisition."""
    guard = AsyncMock()
    guard.try_acquire = AsyncMock(return_value=True)
    guard.release = MagicMock()
    return guard


@pytest.fixture
def mock_guard_full():
    """Mock concurrency guard that denies acquisition."""
    guard = AsyncMock()
    guard.try_acquire = AsyncMock(return_value=False)
    guard.release = MagicMock()
    return guard


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestGenerateAndRunEndpoint:
    """Tests for POST /workflows/generate-and-run."""

    @pytest.mark.asyncio
    async def test_returns_202_with_valid_prompt(
        self, mock_current_user, mock_generation_result, mock_guard,
    ):
        """Valid prompt → 202 ACCEPTED with definition + execution_id."""
        from app.features.agents.router import generate_and_run
        from app.features.agents.schemas import GenerateAndRunRequest

        mock_service = AsyncMock()
        mock_service.create_custom_workflow = AsyncMock(return_value={
            "id": "cw-001",
            "name": "budget_analysis_1708200000",
        })
        mock_service.start_execution = AsyncMock(return_value={
            "execution_id": "exec-001",
            "status": "pending",
        })

        mock_bg_tasks = MagicMock()

        with patch("app.features.agents.router._create_generation_service") as mock_factory:
            mock_gen = AsyncMock()
            mock_gen.generate = AsyncMock(return_value=mock_generation_result)
            mock_factory.return_value = mock_gen

            request = GenerateAndRunRequest(
                prompt="Create a budget analysis from my document",
                document_ids=["doc-1", "doc-2"],
            )
            result = await generate_and_run(
                request=request,
                background_tasks=mock_bg_tasks,
                current_user=mock_current_user,
                service=mock_service,
                guard=mock_guard,
            )

        assert result["execution_id"] == "exec-001"
        assert result["definition"]["name"] == "budget_analysis"
        assert result["custom_workflow_id"] == "cw-001"
        assert result["workflow_name"] is not None
        assert result["reasoning"] == "Created a 2-step budget workflow"
        mock_bg_tasks.add_task.assert_called_once()

    @pytest.mark.asyncio
    async def test_returns_404_when_generation_disabled(
        self, mock_current_user, mock_guard,
    ):
        """Feature flag disabled → 404."""
        from app.features.agents.router import generate_and_run
        from app.features.agents.schemas import GenerateAndRunRequest

        mock_service = AsyncMock()
        mock_bg_tasks = MagicMock()

        with patch("app.platform.config.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(enable_workflow_generation=False)

            request = GenerateAndRunRequest(prompt="Analyze patient records")
            with pytest.raises(HTTPException) as exc_info:
                await generate_and_run(
                    request=request,
                    background_tasks=mock_bg_tasks,
                    current_user=mock_current_user,
                    service=mock_service,
                    guard=mock_guard,
                )
            assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_returns_429_when_concurrency_full(
        self, mock_current_user, mock_guard_full,
    ):
        """Concurrency guard full → 429."""
        from app.features.agents.router import generate_and_run
        from app.features.agents.schemas import GenerateAndRunRequest

        mock_service = AsyncMock()
        mock_bg_tasks = MagicMock()

        request = GenerateAndRunRequest(prompt="Create a budget analysis")
        with pytest.raises(HTTPException) as exc_info:
            await generate_and_run(
                request=request,
                background_tasks=mock_bg_tasks,
                current_user=mock_current_user,
                service=mock_service,
                guard=mock_guard_full,
            )
        assert exc_info.value.status_code == 429
        assert "concurrent" in exc_info.value.detail.lower()

    @pytest.mark.asyncio
    async def test_returns_500_on_generation_failure_and_releases_guard(
        self, mock_current_user, mock_generation_result_failed, mock_guard,
    ):
        """LLM generation fails → 500 + guard released."""
        from app.features.agents.router import generate_and_run
        from app.features.agents.schemas import GenerateAndRunRequest

        mock_service = AsyncMock()
        mock_bg_tasks = MagicMock()

        with patch("app.features.agents.router._create_generation_service") as mock_factory:
            mock_gen = AsyncMock()
            mock_gen.generate = AsyncMock(return_value=mock_generation_result_failed)
            mock_factory.return_value = mock_gen

            request = GenerateAndRunRequest(prompt="Analyze patient records")
            with pytest.raises(HTTPException) as exc_info:
                await generate_and_run(
                    request=request,
                    background_tasks=mock_bg_tasks,
                    current_user=mock_current_user,
                    service=mock_service,
                    guard=mock_guard,
                )
            assert exc_info.value.status_code == 500

        # Guard MUST be released on failure
        mock_guard.release.assert_called_once_with("org-456")

    @pytest.mark.asyncio
    async def test_releases_guard_on_save_failure(
        self, mock_current_user, mock_generation_result, mock_guard,
    ):
        """Custom workflow save fails → guard released, returns 500."""
        from app.features.agents.router import generate_and_run
        from app.features.agents.schemas import GenerateAndRunRequest

        mock_service = AsyncMock()
        mock_service.create_custom_workflow = AsyncMock(
            side_effect=ValueError("Workflow name already exists")
        )
        mock_bg_tasks = MagicMock()

        with patch("app.features.agents.router._create_generation_service") as mock_factory:
            mock_gen = AsyncMock()
            mock_gen.generate = AsyncMock(return_value=mock_generation_result)
            mock_factory.return_value = mock_gen

            request = GenerateAndRunRequest(prompt="Analyze patient records")
            with pytest.raises(HTTPException) as exc_info:
                await generate_and_run(
                    request=request,
                    background_tasks=mock_bg_tasks,
                    current_user=mock_current_user,
                    service=mock_service,
                    guard=mock_guard,
                )
            assert exc_info.value.status_code == 500

        mock_guard.release.assert_called_with("org-456")

    @pytest.mark.asyncio
    async def test_uses_prompt_as_execution_query(
        self, mock_current_user, mock_generation_result, mock_guard,
    ):
        """The NL prompt should be used as the execution query."""
        from app.features.agents.router import generate_and_run
        from app.features.agents.schemas import GenerateAndRunRequest

        mock_service = AsyncMock()
        mock_service.create_custom_workflow = AsyncMock(return_value={
            "id": "cw-001",
            "name": "budget_analysis",
        })
        mock_service.start_execution = AsyncMock(return_value={
            "execution_id": "exec-001",
            "status": "pending",
        })
        mock_bg_tasks = MagicMock()

        with patch("app.features.agents.router._create_generation_service") as mock_factory:
            mock_gen = AsyncMock()
            mock_gen.generate = AsyncMock(return_value=mock_generation_result)
            mock_factory.return_value = mock_gen

            prompt = "Create a detailed budget analysis"
            request = GenerateAndRunRequest(prompt=prompt)
            await generate_and_run(
                request=request,
                background_tasks=mock_bg_tasks,
                current_user=mock_current_user,
                service=mock_service,
                guard=mock_guard,
            )

        # Verify prompt was passed as query
        call_kwargs = mock_service.start_execution.call_args
        assert call_kwargs.kwargs.get("query") == prompt or call_kwargs[1].get("query") == prompt

    @pytest.mark.asyncio
    async def test_returns_429_on_quota_exceeded(
        self, mock_current_user, mock_generation_result, mock_guard,
    ):
        """Quota exceeded during execution start → 429 + guard released."""
        from app.features.agents.router import generate_and_run
        from app.features.agents.schemas import GenerateAndRunRequest
        from app.features.agents.exceptions import WorkflowQuotaExceededError

        mock_service = AsyncMock()
        mock_service.create_custom_workflow = AsyncMock(return_value={
            "id": "cw-001",
            "name": "budget_analysis",
        })
        mock_service.start_execution = AsyncMock(
            side_effect=WorkflowQuotaExceededError("Monthly quota exceeded")
        )
        mock_bg_tasks = MagicMock()

        with patch("app.features.agents.router._create_generation_service") as mock_factory:
            mock_gen = AsyncMock()
            mock_gen.generate = AsyncMock(return_value=mock_generation_result)
            mock_factory.return_value = mock_gen

            request = GenerateAndRunRequest(prompt="Analyze patient records")
            with pytest.raises(HTTPException) as exc_info:
                await generate_and_run(
                    request=request,
                    background_tasks=mock_bg_tasks,
                    current_user=mock_current_user,
                    service=mock_service,
                    guard=mock_guard,
                )
            assert exc_info.value.status_code == 429

        mock_guard.release.assert_called_with("org-456")

    @pytest.mark.asyncio
    async def test_schema_validation_rejects_short_prompt(self):
        """Prompt < 5 chars → Pydantic ValidationError."""
        from app.features.agents.schemas import GenerateAndRunRequest
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            GenerateAndRunRequest(prompt="Hi")

    @pytest.mark.asyncio
    async def test_schema_accepts_empty_document_ids(self):
        """Empty document_ids list is valid."""
        from app.features.agents.schemas import GenerateAndRunRequest

        req = GenerateAndRunRequest(prompt="Create a budget analysis")
        assert req.document_ids == []
