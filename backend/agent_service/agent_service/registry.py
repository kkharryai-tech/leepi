"""Agent registry — discovers and provides access to all registered agents."""

from __future__ import annotations

from agent_service.base import BaseAgent
from agent_service.schemas import AgentInfo


class AgentRegistry:
    """Registry of all available user-facing agents."""

    def __init__(self) -> None:
        self._agents: dict[str, BaseAgent] = {}

    def register(self, agent: BaseAgent) -> None:
        self._agents[agent.slug] = agent

    def get(self, slug: str) -> BaseAgent | None:
        return self._agents.get(slug)

    def list_agents(self) -> list[AgentInfo]:
        return [agent.info for agent in self._agents.values()]

    def slugs(self) -> list[str]:
        return list(self._agents.keys())


# Module-level singleton — populated during app startup
registry = AgentRegistry()
