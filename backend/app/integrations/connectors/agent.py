"""A8 ConnectorAgent — imports from or sends to connected third-party apps.

Extends BaseAgent (inherits tenacity retry, prompt guard, circuit breaker).
Two actions:
  - import: Fetch content from connected app → add to workflow state
  - send: Render Jinja2 template with state → post to connected app (e.g., Slack)

All API calls go through NangoClient (self-hosted) which injects OAuth tokens
automatically. This agent never sees or handles tokens directly.
"""

import logging
from typing import Any, Optional

from jinja2.sandbox import SandboxedEnvironment

from app.features.agents.core.base import BaseAgent
from app.features.agents.exceptions import AgentExecutionError
from app.integrations.connectors.nango_client import NangoClient
from app.integrations.connectors.tool_registry import ConnectorToolRegistry
from app.integrations.connectors.schemas import FetchResult

logger = logging.getLogger(__name__)


class ConnectorAgent(BaseAgent):
    """A8 — imports from or sends to connected third-party apps via Nango proxy.

    Actions:
        import: Fetch content from connected app → add to workflow state
        send: Render Jinja2 template with state → post to connected app

    Config:
        connector: Provider name ("google_drive", "notion", "slack")
        action: "import" or "send"
        query: Search query for import (optional)
        max_items: Max items to fetch (default 5)
        channel: Target channel for send (Slack)
        message_template: Jinja2 template string for send

    State outputs:
        import → state["connector_content"] = concatenated text
        send → state["send_result"] = SendResult
    """

    REQUIRED_CONFIG_KEYS = ["connector", "action"]

    def __init__(
        self,
        nango: NangoClient,
        tool_registry: ConnectorToolRegistry,
        llm_provider: Any,
        circuit_breaker: Any,
        prompt_guard: Optional[Any] = None,
        llm_timeout: int = 30,
        step_timeout: Optional[int] = None,
        session_factory: Optional[Any] = None,
        connector_repo: Optional[Any] = None,
    ):
        """Initialize ConnectorAgent.

        Args:
            nango: NangoClient for Nango API proxy calls.
            tool_registry: ConnectorToolRegistry with registered providers.
            llm_provider: LLM provider (required by BaseAgent, not used directly).
            circuit_breaker: Shared LLM circuit breaker.
            prompt_guard: Optional prompt injection detector.
            llm_timeout: Timeout for LLM calls.
            step_timeout: Timeout for entire step.
            session_factory: Async session factory for short-lived DB sessions.
            connector_repo: Direct repo instance (for tests). If provided,
                session_factory is ignored.
        """
        super().__init__(
            llm_provider=llm_provider,
            circuit_breaker=circuit_breaker,
            prompt_guard=prompt_guard,
            llm_timeout=llm_timeout,
            step_timeout=step_timeout,
        )
        self._nango = nango
        self._tool_registry = tool_registry
        self._session_factory = session_factory
        self._connector_repo = connector_repo

    @property
    def name(self) -> str:
        return "connector"

    async def _get_active_account(self, org_id: str, provider_name: str) -> Any:
        """Look up active ConnectedAccount for org + provider.

        Uses direct repo if provided (tests), otherwise creates a short-lived
        session via session_factory (production, same pattern as A2 extractor).

        Args:
            org_id: Organization ID.
            provider_name: Provider name string.

        Returns:
            ConnectedAccount or None.
        """
        if self._connector_repo:
            return await self._connector_repo.get_active_by_org_and_provider(
                org_id, provider_name
            )

        if self._session_factory:
            from app.integrations.connectors.repository import ConnectorRepository
            async with self._session_factory() as session:
                repo = ConnectorRepository(session)
                return await repo.get_active_by_org_and_provider(org_id, provider_name)

        raise AgentExecutionError("ConnectorAgent: no session_factory or repo configured")

    async def _execute_impl(
        self,
        config: dict[str, Any],
        state: dict[str, Any],
        org_id: str,
    ) -> dict[str, Any]:
        """Execute connector action (import or send).

        Args:
            config: Step config with connector, action, and action-specific fields.
            state: Accumulated workflow state.
            org_id: Organization ID for multi-tenant isolation.

        Returns:
            Result dict to merge into workflow state.

        Raises:
            AgentExecutionError: On missing connection or unknown action.
            ValueError: On unknown provider.
        """
        provider = self._tool_registry.get(config["connector"])

        # Look up active connection — use direct repo or create via session_factory
        account = await self._get_active_account(org_id, provider.name)
        if not account:
            raise AgentExecutionError(
                f"No active {provider.display_name} connection for this organization"
            )

        action = config["action"]

        if action == "import":
            return await self._handle_import(config, state, provider, account)
        elif action == "send":
            return await self._handle_send(config, state, provider, account)
        else:
            raise AgentExecutionError(f"Unknown action: {action}")

    async def _handle_import(
        self,
        config: dict[str, Any],
        state: dict[str, Any],
        provider: Any,
        account: Any,
    ) -> dict[str, Any]:
        """Fetch content from connected app and add to state.

        Args:
            config: Step config with optional query, max_items.
            state: Workflow state.
            provider: BaseConnectorProvider instance.
            account: ConnectedAccount with nango_connection_id.

        Returns:
            Dict with connector_content key.
        """
        connection_id = account.nango_connection_id
        max_items = config.get("max_items", 5)
        query = config.get("query")

        # Browse/search items
        browse_result = await provider.list_items(
            self._nango, connection_id, query=query
        )

        # Fetch content for each item (up to max_items)
        texts: list[str] = []
        for item in browse_result.items[:max_items]:
            try:
                content: FetchResult = await provider.fetch_content(
                    self._nango, connection_id, item.id
                )
                if content.text:
                    texts.append(content.text)
            except Exception as e:
                logger.warning(
                    f"connector_import_item_failed provider={provider.name} "
                    f"item_id={item.id} error={e}"
                )

        connector_content = "\n\n".join(texts)
        state["connector_content"] = connector_content

        logger.info(
            f"connector_import_completed provider={provider.name} "
            f"items={len(texts)} chars={len(connector_content)}"
        )

        return {"connector_content": connector_content}

    async def _handle_send(
        self,
        config: dict[str, Any],
        state: dict[str, Any],
        provider: Any,
        account: Any,
    ) -> dict[str, Any]:
        """Render template and send message via connected app.

        Args:
            config: Step config with channel, message_template.
            state: Workflow state (used for template rendering).
            provider: BaseConnectorProvider instance.
            account: ConnectedAccount with nango_connection_id.

        Returns:
            Dict with send_result key.
        """
        connection_id = account.nango_connection_id
        channel = config.get("channel", "")
        template_str = config.get("message_template", "")

        # Render Jinja2 template in sandbox (blocks __class__, __subclasses__, etc.)
        env = SandboxedEnvironment(autoescape=True)
        template = env.from_string(template_str)
        message = template.render(**state)

        result = await provider.send_message(
            self._nango, connection_id, channel, message
        )

        logger.info(
            f"connector_send_completed provider={provider.name} "
            f"channel={channel} success={result.success}"
        )

        return {"send_result": result}
