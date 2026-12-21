"""AgentRegistry — name-to-agent mapping for workflow dispatch.

The orchestrator looks up agents by name (from YAML step definitions)
via this registry. All agents must be registered at startup.
"""

from typing import Any

from app.features.agents.protocols import IAgent


class AgentRegistry:
    """Registry mapping agent names to IAgent instances.

    Used by the orchestrator to dispatch steps to the correct agent.
    Agents are registered at application startup via dependencies.py.

    Attributes:
        _agents: Internal dict mapping name to agent instance.
    """

    def __init__(self) -> None:
        self._agents: dict[str, IAgent] = {}

    def register(self, agent: Any) -> None:
        """Register an agent by its name property.

        Args:
            agent: Agent instance implementing IAgent protocol.
        """
        self._agents[agent.name] = agent

    def get(self, name: str) -> IAgent:
        """Get a registered agent by name.

        Args:
            name: Agent name (e.g., "classifier", "extractor").

        Returns:
            The registered IAgent instance.

        Raises:
            KeyError: If no agent is registered with the given name.
        """
        if name not in self._agents:
            raise KeyError(f"Agent not found: {name}. Registered: {list(self._agents.keys())}")
        return self._agents[name]

    def list_agents(self) -> list[str]:
        """List all registered agent names.

        Returns:
            List of registered agent name strings.
        """
        return list(self._agents.keys())
