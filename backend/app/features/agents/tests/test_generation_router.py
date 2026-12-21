"""Unit tests for the /workflows/generate router endpoint.

TDD RED phase: Tests written before implementation.
"""

import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

VALID_DEFINITION = {
    "name": "test_workflow",
    "vertical": "healthcare",
    "description": "Test",
    "steps": [
        {"agent": "classifier", "name": "classify", "config": {}},
        {"agent": "generator", "name": "generate", "config": {"template": "report", "format": "markdown"}},
    ],
    "rag_config": {"enabled": False},
}


@pytest.fixture
def mock_current_user():
    """Mock authenticated user."""
    user = MagicMock()
    user.id = "user-123"
    user.org_id = "org-456"
    user.subscription_tier = "pro"
    return user


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestGenerateWorkflowEndpoint:
    """Tests for POST /workflows/generate."""

    @pytest.mark.asyncio
    async def test_generate_returns_200_with_valid_definition(self, mock_current_user):
        """Valid prompt → 200 with definition, reasoning, validation."""
        from app.features.agents.generation import GenerateWorkflowResult
        from app.features.agents.router import generate_workflow
        from app.features.agents.schemas import GenerateWorkflowRequest

        mock_result = GenerateWorkflowResult(
            definition=VALID_DEFINITION,
            reasoning="Created a 2-step healthcare workflow",
            validation={"valid": True, "errors": [], "warnings": []},
            error=None,
        )

        mock_service = AsyncMock()

        with patch(
            "app.features.agents.router._create_generation_service"
        ) as mock_factory:
            mock_gen_service = AsyncMock()
            mock_gen_service.generate = AsyncMock(return_value=mock_result)
            mock_factory.return_value = mock_gen_service

            request = GenerateWorkflowRequest(prompt="Analyze patient records")
            result = await generate_workflow(
                request=request,
                current_user=mock_current_user,
                service=mock_service,
            )

        assert result["definition"]["name"] == "test_workflow"
        assert result["reasoning"] == "Created a 2-step healthcare workflow"
        assert result["validation"]["valid"] is True

    @pytest.mark.asyncio
    async def test_generate_returns_422_on_short_prompt(self):
        """Prompt < 5 chars → Pydantic validation error (422)."""
        from app.features.agents.schemas import GenerateWorkflowRequest
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            GenerateWorkflowRequest(prompt="Hi")

    @pytest.mark.asyncio
    async def test_generate_returns_500_on_llm_failure(self, mock_current_user):
        """LLM fails completely → 500 with error detail."""
        from app.features.agents.generation import GenerateWorkflowResult
        from app.features.agents.router import generate_workflow
        from app.features.agents.schemas import GenerateWorkflowRequest
        from fastapi import HTTPException

        mock_result = GenerateWorkflowResult(
            definition=None,
            reasoning="",
            validation={"valid": False, "errors": ["Failed to parse LLM output"], "warnings": []},
            error="Failed to parse LLM output after 2 attempts",
        )

        mock_service = AsyncMock()

        with patch(
            "app.features.agents.router._create_generation_service"
        ) as mock_factory:
            mock_gen_service = AsyncMock()
            mock_gen_service.generate = AsyncMock(return_value=mock_result)
            mock_factory.return_value = mock_gen_service

            request = GenerateWorkflowRequest(prompt="Analyze patient records")
            with pytest.raises(HTTPException) as exc_info:
                await generate_workflow(
                    request=request,
                    current_user=mock_current_user,
                    service=mock_service,
                )
            assert exc_info.value.status_code == 500

    @pytest.mark.asyncio
    async def test_generate_disabled_returns_404(self, mock_current_user):
        """Feature flag disabled → 404 response."""
        from app.features.agents.router import generate_workflow
        from app.features.agents.schemas import GenerateWorkflowRequest
        from fastapi import HTTPException

        mock_service = AsyncMock()

        with patch("app.platform.config.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(enable_workflow_generation=False)

            request = GenerateWorkflowRequest(prompt="Analyze patient records")
            with pytest.raises(HTTPException) as exc_info:
                await generate_workflow(
                    request=request,
                    current_user=mock_current_user,
                    service=mock_service,
                )
            assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_generate_passes_vertical_hint(self, mock_current_user):
        """vertical_hint from request is forwarded to generation service."""
        from app.features.agents.generation import GenerateWorkflowResult
        from app.features.agents.router import generate_workflow
        from app.features.agents.schemas import GenerateWorkflowRequest

        mock_result = GenerateWorkflowResult(
            definition=VALID_DEFINITION,
            reasoning="Healthcare workflow",
            validation={"valid": True, "errors": [], "warnings": []},
            error=None,
        )

        mock_service = AsyncMock()

        with patch(
            "app.features.agents.router._create_generation_service"
        ) as mock_factory:
            mock_gen_service = AsyncMock()
            mock_gen_service.generate = AsyncMock(return_value=mock_result)
            mock_factory.return_value = mock_gen_service

            request = GenerateWorkflowRequest(
                prompt="Analyze patient records",
                vertical_hint="healthcare",
            )
            await generate_workflow(
                request=request,
                current_user=mock_current_user,
                service=mock_service,
            )

            mock_gen_service.generate.assert_awaited_once_with(
                prompt="Analyze patient records",
                vertical_hint="healthcare",
            )
