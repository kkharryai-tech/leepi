"""Connector service — orchestrates connect/disconnect/browse/import operations.

This service coordinates between:
- NangoClient (OAuth proxy)
- ConnectorRepository (DB persistence)
- ConnectorToolRegistry (provider dispatch)
- ConnectorQuotaManager (import quotas)
"""

import logging
from typing import Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.integrations.connectors.models import ConnectedAccount
from app.integrations.connectors.nango_client import NangoClient, NangoAPIError
from app.integrations.connectors.quota import ConnectorQuotaManager
from app.integrations.connectors.repository import ConnectorRepository
from app.integrations.connectors.schemas import (
    BrowseResult,
    ConnectedAccountResponse,
    ConnectorQuotaInfo,
    FetchResult,
    ImportResult,
    ProviderInfo,
    SendResult,
)
from app.integrations.connectors.tool_registry import ConnectorToolRegistry

logger = logging.getLogger(__name__)


class ConnectorServiceError(Exception):
    """Raised when a connector service operation fails."""
    pass


class ConnectorService:
    """Orchestrates connector operations (connect, disconnect, browse, import, send).

    Args:
        nango: NangoClient for OAuth proxy API calls.
        registry: ConnectorToolRegistry with registered providers.
        quota_manager: ConnectorQuotaManager for import quotas.
    """

    def __init__(
        self,
        nango: NangoClient,
        registry: ConnectorToolRegistry,
        quota_manager: ConnectorQuotaManager,
    ):
        self._nango = nango
        self._registry = registry
        self._quota = quota_manager

    def _repo(self, session: AsyncSession) -> ConnectorRepository:
        """Create a repository bound to the given session."""
        return ConnectorRepository(session)

    async def list_providers(
        self,
        session: AsyncSession,
        org_id: str,
    ) -> list[ProviderInfo]:
        """List available providers with connection status for the org.

        Args:
            session: DB session.
            org_id: Organization ID.

        Returns:
            List of ProviderInfo with connected status filled in.
        """
        repo = self._repo(session)
        accounts = await repo.list_by_org(org_id, include_inactive=False)
        connected_map = {a.provider: a for a in accounts}

        providers = []
        for p_info in self._registry.list_available():
            provider_name = p_info["name"]
            account = connected_map.get(provider_name)
            providers.append(
                ProviderInfo(
                    name=provider_name,
                    display_name=p_info["display_name"],
                    icon=p_info["icon"],
                    description=p_info["description"],
                    supports_send=p_info.get("supports_send", False),
                    connected=account is not None,
                    account=(
                        ConnectedAccountResponse.model_validate(account)
                        if account
                        else None
                    ),
                )
            )
        return providers

    async def connect_account(
        self,
        session: AsyncSession,
        org_id: str,
        provider: str,
        nango_connection_id: str,
        nango_integration_id: str,
        provider_account_name: str,
        user_id: str,
        tier: str,
    ) -> ConnectedAccount:
        """Save a new connected account after Nango OAuth completes.

        Args:
            session: DB session.
            org_id: Organization ID.
            provider: Provider name (e.g., "google_drive").
            nango_connection_id: Nango connection ID.
            nango_integration_id: Nango integration config key.
            provider_account_name: Display name (e.g., email).
            user_id: ID of the admin who connected.
            tier: Subscription tier for account limit check.

        Returns:
            Created ConnectedAccount.

        Raises:
            ConnectorServiceError: If account limit reached or provider unknown.
        """
        if not self._registry.has(provider):
            raise ConnectorServiceError(f"Unknown provider: {provider}")

        repo = self._repo(session)
        current_count = await repo.count_active_by_org(org_id)
        if not ConnectorQuotaManager.check_account_limit(current_count, tier):
            raise ConnectorServiceError(
                "Connected account limit reached for your plan"
            )

        # Check if already connected (reactivate if soft-deleted)
        existing = await repo.get_active_by_org_and_provider(org_id, provider)
        if existing:
            raise ConnectorServiceError(
                f"{provider} is already connected for this organization"
            )

        account = await repo.create(
            org_id=org_id,
            provider=provider,
            nango_connection_id=nango_connection_id,
            nango_integration_id=nango_integration_id,
            provider_account_name=provider_account_name,
            created_by_id=user_id,
        )

        logger.info(
            f"connector_account_connected org_id={org_id} provider={provider} "
            f"account_name={provider_account_name}"
        )
        return account

    async def disconnect_account(
        self,
        session: AsyncSession,
        org_id: str,
        provider: str,
        user_id: str,
    ) -> bool:
        """Disconnect an account — soft-delete in our DB and delete from Nango.

        Args:
            session: DB session.
            org_id: Organization ID.
            provider: Provider name.
            user_id: ID of the admin disconnecting.

        Returns:
            True if the account was found and disconnected.
        """
        repo = self._repo(session)
        account = await repo.get_active_by_org_and_provider(org_id, provider)
        if not account:
            return False

        # Delete from Nango (revoke tokens)
        try:
            await self._nango.delete_connection(
                account.nango_integration_id, account.nango_connection_id
            )
        except NangoAPIError as e:
            logger.warning(
                f"connector_nango_delete_failed org_id={org_id} provider={provider} "
                f"error={e} — proceeding with local disconnect"
            )

        deleted = await repo.soft_delete(org_id, provider, user_id)
        if deleted:
            logger.info(
                f"connector_account_disconnected org_id={org_id} provider={provider}"
            )
        return deleted

    async def list_accounts(
        self,
        session: AsyncSession,
        org_id: str,
    ) -> list[ConnectedAccountResponse]:
        """List connected accounts for an org.

        Args:
            session: DB session.
            org_id: Organization ID.

        Returns:
            List of account responses.
        """
        repo = self._repo(session)
        accounts = await repo.list_by_org(org_id, include_inactive=False)
        return [ConnectedAccountResponse.model_validate(a) for a in accounts]

    async def browse(
        self,
        session: AsyncSession,
        org_id: str,
        provider: str,
        query: Optional[str] = None,
        folder_id: Optional[str] = None,
        page_token: Optional[str] = None,
        page_size: int = 20,
    ) -> BrowseResult:
        """Browse files/pages/channels from a connected provider.

        Args:
            session: DB session.
            org_id: Organization ID.
            provider: Provider name.
            query: Optional search query.
            folder_id: Optional folder to browse into.
            page_token: Pagination token.
            page_size: Items per page.

        Returns:
            BrowseResult with items.

        Raises:
            ConnectorServiceError: If provider not connected or unknown.
        """
        repo = self._repo(session)
        account = await repo.get_active_by_org_and_provider(org_id, provider)
        if not account:
            raise ConnectorServiceError(f"No active {provider} connection")

        provider_impl = self._registry.get(provider)
        return await provider_impl.list_items(
            self._nango,
            account.nango_connection_id,
            query=query,
            folder_id=folder_id,
            page_token=page_token,
            page_size=page_size,
        )

    async def import_items(
        self,
        session: AsyncSession,
        org_id: str,
        provider: str,
        item_ids: list[str],
        tier: str,
    ) -> ImportResult:
        """Import items from a connected provider into the document pipeline.

        Args:
            session: DB session.
            org_id: Organization ID.
            provider: Provider name.
            item_ids: IDs of items to import.
            tier: Subscription tier for quota check.

        Returns:
            ImportResult with imported document IDs.

        Raises:
            ConnectorServiceError: If quota exceeded or provider not connected.
        """
        # Check import quota
        allowed = await self._quota.check_and_consume(org_id, tier)
        if not allowed:
            raise ConnectorServiceError(
                "Monthly connector import limit reached. Upgrade your plan for more."
            )

        repo = self._repo(session)
        account = await repo.get_active_by_org_and_provider(org_id, provider)
        if not account:
            raise ConnectorServiceError(f"No active {provider} connection")

        provider_impl = self._registry.get(provider)
        imported_ids: list[str] = []
        errors: list[str] = []

        for item_id in item_ids:
            try:
                result = await provider_impl.fetch_content(
                    self._nango, account.nango_connection_id, item_id
                )
                # TODO: Create document via IDocumentIngestor Protocol
                # For now, store the fetch result — document creation will be
                # wired in Phase 2 when import boundary adapter is built
                imported_ids.append(item_id)
                logger.info(
                    f"connector_item_imported org_id={org_id} provider={provider} "
                    f"item_id={item_id} name={result.name}"
                )
            except Exception as e:
                logger.error(
                    f"connector_item_import_failed org_id={org_id} provider={provider} "
                    f"item_id={item_id} error={e}"
                )
                errors.append(f"Failed to import {item_id}")

        # Update last import timestamp
        if imported_ids:
            await repo.update_last_import(org_id, provider)

        return ImportResult(
            imported_count=len(imported_ids),
            document_ids=imported_ids,
            errors=errors,
        )

    async def send_message(
        self,
        session: AsyncSession,
        org_id: str,
        provider: str,
        channel: str,
        message: str,
    ) -> SendResult:
        """Send a message via a connected provider (e.g., Slack).

        Args:
            session: DB session.
            org_id: Organization ID.
            provider: Provider name.
            channel: Target channel ID.
            message: Message text.

        Returns:
            SendResult with success status.

        Raises:
            ConnectorServiceError: If provider doesn't support sending or not connected.
        """
        repo = self._repo(session)
        account = await repo.get_active_by_org_and_provider(org_id, provider)
        if not account:
            raise ConnectorServiceError(f"No active {provider} connection")

        provider_impl = self._registry.get(provider)
        return await provider_impl.send_message(
            self._nango, account.nango_connection_id, channel, message
        )

    async def get_quota_info(
        self,
        session: AsyncSession,
        org_id: str,
        tier: str,
    ) -> ConnectorQuotaInfo:
        """Get connector quota info for an org.

        Args:
            session: DB session.
            org_id: Organization ID.
            tier: Subscription tier.

        Returns:
            ConnectorQuotaInfo with usage and limits.
        """
        repo = self._repo(session)
        import_usage = await self._quota.get_usage(org_id, tier)
        accounts_count = await repo.count_active_by_org(org_id)

        from app.integrations.connectors.quota import CONNECTOR_ACCOUNT_LIMITS
        account_limit = CONNECTOR_ACCOUNT_LIMITS.get(tier, 0)
        effective_account_limit = account_limit if account_limit != -1 else 999999

        return ConnectorQuotaInfo(
            imports_used=import_usage["used"],
            imports_limit=import_usage["limit"],
            imports_remaining=import_usage["remaining"],
            accounts_used=accounts_count,
            accounts_limit=account_limit,
            accounts_remaining=(
                max(0, effective_account_limit - accounts_count)
                if account_limit != -1
                else -1
            ),
        )
