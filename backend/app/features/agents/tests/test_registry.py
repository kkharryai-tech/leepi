"""Tests for AgentRegistry — name-to-agent mapping.

RED phase: All tests written first, all should FAIL until implementation.
"""

import pytest
from unittest.mock import AsyncMock


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def registry():
    from app.features.agents.core.registry import AgentRegistry
    return AgentRegistry()


@pytest.fixture
def mock_classifier():
    from app.features.agents.protocols import IAgent
    agent = AsyncMock(spec=IAgent)
    agent.name = "classifier"
    return agent


@pytest.fixture
def mock_extractor():
    from app.features.agents.protocols import IAgent
    agent = AsyncMock(spec=IAgent)
    agent.name = "extractor"
    return agent


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestAgentRegistry:
    """Tests for AgentRegistry register/get/list operations."""

    def test_registry_register_agent_stores_by_name(self, registry, mock_classifier):
        registry.register(mock_classifier)
        assert "classifier" in registry._agents

    def test_registry_get_agent_returns_registered_agent(self, registry, mock_classifier):
        registry.register(mock_classifier)
        agent = registry.get("classifier")
        assert agent is mock_classifier

    def test_registry_get_agent_raises_key_error_for_unknown(self, registry):
        with pytest.raises(KeyError, match="unknown_agent"):
            registry.get("unknown_agent")

    def test_registry_list_agents_returns_all_names(
        self, registry, mock_classifier, mock_extractor
    ):
        registry.register(mock_classifier)
        registry.register(mock_extractor)
        names = registry.list_agents()
        assert set(names) == {"classifier", "extractor"}
