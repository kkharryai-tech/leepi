"""Tests for ConnectorAgent (A8)."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.integrations.connectors.agent import ConnectorAgent
from app.integrations.connectors.schemas import (
    BrowseItem,
    BrowseResult,
    FetchResult,
    SendResult,
)
from app.features.agents.exceptions import AgentConfigError, AgentExecutionError


@pytest.fixture
def mock_nango():
    return AsyncMock()


@pytest.fixture
def mock_registry():
    registry = MagicMock()
    return registry


@pytest.fixture
def mock_repo():
    repo = AsyncMock()
    return repo


@pytest.fixture
def mock_llm():
    return AsyncMock()


@pytest.fixture
def mock_circuit_breaker():
    cb = MagicMock()
    cb.record_success = MagicMock()
    cb.record_failure = MagicMock()
    return cb


@pytest.fixture
def agent(mock_nango, mock_registry, mock_repo, mock_llm, mock_circuit_breaker):
    return ConnectorAgent(
        nango=mock_nango,
        tool_registry=mock_registry,
        llm_provider=mock_llm,
        circuit_breaker=mock_circuit_breaker,
        connector_repo=mock_repo,
    )


ORG_ID = "test-org-123"


class TestConnectorAgentMetadata:
    """Agent metadata and required config keys."""

    def test_name_is_connector(self, agent):
        assert agent.name == "connector"

    def test_required_config_keys(self, agent):
        assert "connector" in agent.REQUIRED_CONFIG_KEYS
        assert "action" in agent.REQUIRED_CONFIG_KEYS

    @pytest.mark.asyncio
    async def test_validate_config_missing_keys(self, agent):
        with pytest.raises(AgentConfigError):
            await agent.validate_config({"connector": "google_drive"})

    @pytest.mark.asyncio
    async def test_validate_config_success(self, agent):
        await agent.validate_config({"connector": "google_drive", "action": "import"})


class TestImportAction:
    """A8 import action — fetch content from 3P apps."""

    @pytest.mark.asyncio
    async def test_import_fetches_and_returns_content(self, agent, mock_registry, mock_repo, mock_nango):
        """Import action fetches items and puts text in state."""
        # Setup mock provider
        mock_provider = AsyncMock()
        mock_provider.name = "google_drive"
        mock_provider.list_items.return_value = BrowseResult(
            items=[
                BrowseItem(id="file_1", name="Report.pdf"),
                BrowseItem(id="file_2", name="Notes.docx"),
            ]
        )
        mock_provider.fetch_content.side_effect = [
            FetchResult(item_id="file_1", name="Report.pdf", text="Q4 revenue was $10M"),
            FetchResult(item_id="file_2", name="Notes.docx", text="Meeting notes from Monday"),
        ]
        mock_registry.get.return_value = mock_provider

        # Setup mock connected account
        mock_account = MagicMock()
        mock_account.nango_connection_id = "org-test-org-123"
        mock_repo.get_active_by_org_and_provider.return_value = mock_account

        config = {"connector": "google_drive", "action": "import", "query": "Q4"}
        state = {"query": "summarize Q4 report"}

        result = await agent._execute_impl(config, state, ORG_ID)

        assert "connector_content" in result
        assert "Q4 revenue was $10M" in result["connector_content"]
        assert "Meeting notes" in result["connector_content"]

    @pytest.mark.asyncio
    async def test_import_respects_max_items(self, agent, mock_registry, mock_repo, mock_nango):
        """Import limits items to max_items config value."""
        mock_provider = AsyncMock()
        mock_provider.name = "google_drive"
        items = [BrowseItem(id=f"file_{i}", name=f"File {i}") for i in range(10)]
        mock_provider.list_items.return_value = BrowseResult(items=items)
        mock_provider.fetch_content.return_value = FetchResult(
            item_id="any", name="Any", text="content"
        )
        mock_registry.get.return_value = mock_provider

        mock_account = MagicMock()
        mock_account.nango_connection_id = "org-123"
        mock_repo.get_active_by_org_and_provider.return_value = mock_account

        config = {"connector": "google_drive", "action": "import", "max_items": 2}
        state = {}

        await agent._execute_impl(config, state, ORG_ID)

        # Should only fetch 2 items despite 10 being listed
        assert mock_provider.fetch_content.call_count == 2

    @pytest.mark.asyncio
    async def test_import_no_connection_raises(self, agent, mock_registry, mock_repo):
        """Import raises when org has no active connection."""
        mock_provider = MagicMock()
        mock_provider.name = "google_drive"
        mock_provider.display_name = "Google Drive"
        mock_registry.get.return_value = mock_provider
        mock_repo.get_active_by_org_and_provider.return_value = None

        config = {"connector": "google_drive", "action": "import"}
        state = {}

        with pytest.raises(AgentExecutionError, match="No active"):
            await agent._execute_impl(config, state, ORG_ID)

    @pytest.mark.asyncio
    async def test_import_unknown_provider_raises(self, agent, mock_registry):
        """Import raises for unknown provider."""
        mock_registry.get.side_effect = ValueError("Unknown connector")

        config = {"connector": "nonexistent", "action": "import"}
        state = {}

        with pytest.raises(ValueError, match="Unknown connector"):
            await agent._execute_impl(config, state, ORG_ID)


class TestSendAction:
    """A8 send action — post messages to 3P apps."""

    @pytest.mark.asyncio
    async def test_send_renders_template_and_posts(self, agent, mock_registry, mock_repo, mock_nango):
        """Send action renders Jinja2 template with state and sends."""
        mock_provider = AsyncMock()
        mock_provider.name = "slack"
        mock_provider.send_message.return_value = SendResult(
            success=True, message_id="1234.5678"
        )
        mock_registry.get.return_value = mock_provider

        mock_account = MagicMock()
        mock_account.nango_connection_id = "org-test-org-123"
        mock_repo.get_active_by_org_and_provider.return_value = mock_account

        config = {
            "connector": "slack",
            "action": "send",
            "channel": "C001",
            "message_template": "Summary: {{ summary }}",
        }
        state = {"summary": "Q4 revenue increased 15%"}

        result = await agent._execute_impl(config, state, ORG_ID)

        assert result["send_result"].success is True
        # Verify the rendered message was sent
        call_args = mock_provider.send_message.call_args
        sent_message = call_args[1].get("message") or call_args[0][3]
        assert "Q4 revenue increased 15%" in sent_message

    @pytest.mark.asyncio
    async def test_send_no_connection_raises(self, agent, mock_registry, mock_repo):
        """Send raises when org has no active connection."""
        mock_provider = MagicMock()
        mock_provider.name = "slack"
        mock_provider.display_name = "Slack"
        mock_registry.get.return_value = mock_provider
        mock_repo.get_active_by_org_and_provider.return_value = None

        config = {
            "connector": "slack",
            "action": "send",
            "channel": "C001",
            "message_template": "hello",
        }
        state = {}

        with pytest.raises(AgentExecutionError, match="No active"):
            await agent._execute_impl(config, state, ORG_ID)

    @pytest.mark.asyncio
    async def test_send_failed_returns_error(self, agent, mock_registry, mock_repo, mock_nango):
        """Send failure returns result with error."""
        mock_provider = AsyncMock()
        mock_provider.name = "slack"
        mock_provider.send_message.return_value = SendResult(
            success=False, error="channel_not_found"
        )
        mock_registry.get.return_value = mock_provider

        mock_account = MagicMock()
        mock_account.nango_connection_id = "org-123"
        mock_repo.get_active_by_org_and_provider.return_value = mock_account

        config = {
            "connector": "slack",
            "action": "send",
            "channel": "C999",
            "message_template": "hello",
        }
        state = {}

        result = await agent._execute_impl(config, state, ORG_ID)

        assert result["send_result"].success is False
        assert result["send_result"].error == "channel_not_found"


class TestInvalidAction:
    """Unknown action raises error."""

    @pytest.mark.asyncio
    async def test_unknown_action_raises(self, agent, mock_registry, mock_repo):
        """Unknown action raises AgentExecutionError."""
        mock_provider = MagicMock()
        mock_provider.name = "google_drive"
        mock_registry.get.return_value = mock_provider

        mock_account = MagicMock()
        mock_account.nango_connection_id = "org-123"
        mock_repo.get_active_by_org_and_provider.return_value = mock_account

        config = {"connector": "google_drive", "action": "delete"}
        state = {}

        with pytest.raises(AgentExecutionError, match="Unknown action"):
            await agent._execute_impl(config, state, ORG_ID)
