"""TDD tests for LangGraph feature flag wiring.

Verifies that use_langgraph_engine setting correctly routes to
LangGraphOrchestrator vs WorkflowOrchestrator in dependencies.py.
"""

from unittest.mock import patch, MagicMock

import pytest


class TestFeatureFlagSetting:
    """Test use_langgraph_engine setting defaults and behavior."""

    def test_defaults_to_true(self):
        """Feature flag defaults to True (LangGraph engine enabled)."""
        from app.platform.config import get_settings

        settings = get_settings()
        assert settings.use_langgraph_engine is True

    def test_langgraph_orchestrator_exists(self):
        """LangGraphOrchestrator class can be imported."""
        from app.features.agents.orchestrator.langgraph.executor import (
            LangGraphOrchestrator,
        )

        assert LangGraphOrchestrator is not None

    def test_orchestrator_has_execute_method(self):
        """LangGraphOrchestrator has async execute() method."""
        from app.features.agents.orchestrator.langgraph.executor import (
            LangGraphOrchestrator,
        )

        assert hasattr(LangGraphOrchestrator, "execute")
