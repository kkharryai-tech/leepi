"""Base agent ABC — all user-facing agents inherit from this."""

from __future__ import annotations

from abc import ABC, abstractmethod

from agent_service.schemas import (
    AgentInfo,
    AgentRunResponse,
    InputField,
    Source,
    SourceType,
)


class BaseAgent(ABC):
    """Abstract base class for user-facing agents.

    Each agent declares its metadata (slug, name, accepted sources, input fields)
    and implements a `run()` method that processes sources and returns sections.
    """

    @property
    @abstractmethod
    def slug(self) -> str:
        ...

    @property
    @abstractmethod
    def display_name(self) -> str:
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        ...

    @property
    @abstractmethod
    def icon(self) -> str:
        ...

    @property
    @abstractmethod
    def category(self) -> str:
        ...

    @property
    @abstractmethod
    def accepted_sources(self) -> list[SourceType]:
        ...

    @property
    @abstractmethod
    def input_fields(self) -> list[InputField]:
        ...

    @property
    def max_sources(self) -> int:
        return 10

    @property
    def info(self) -> AgentInfo:
        return AgentInfo(
            slug=self.slug,
            display_name=self.display_name,
            description=self.description,
            icon=self.icon,
            category=self.category,
            accepted_sources=self.accepted_sources,
            input_fields=self.input_fields,
            max_sources=self.max_sources,
        )

    @abstractmethod
    async def run(
        self,
        sources: list[Source],
        prompt: str,
        options: dict,
    ) -> AgentRunResponse:
        """Execute the agent pipeline.

        Args:
            sources: One or more input sources (URLs, files, text).
            prompt: User's free-form instructions.
            options: Agent-specific form field values.

        Returns:
            AgentRunResponse with NanoApp sections and metadata.
        """
        ...
