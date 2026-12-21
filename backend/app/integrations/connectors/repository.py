"""Data access layer for ConnectedAccount with org_id isolation.

All queries filter by org_id for multi-tenant isolation.
Soft-deleted records are excluded by default.
"""

import logging
from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.integrations.connectors.models import ConnectedAccount

logger = logging.getLogger(__name__)


class ConnectorRepository:
    """CRUD operations for ConnectedAccount with tenant isolation.

    Args:
        session: Async SQLAlchemy session.
    """

    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(
        self,
        org_id: str,
        provider: str,
        nango_connection_id: str,
        nango_integration_id: str,
        provider_account_name: str,
        created_by_id: Optional[str] = None,
    ) -> ConnectedAccount:
        """Create a new connected account.

        Args:
            org_id: Organization ID for tenant isolation.
            provider: Provider name (e.g., "google_drive").
            nango_connection_id: Nango connection ID (format: org-{org_id}).
            nango_integration_id: Nango integration config key.
            provider_account_name: Display name for the account.
            created_by_id: ID of the user who connected the account.

        Returns:
            The created ConnectedAccount.
        """
        account = ConnectedAccount(
            id=str(uuid4()),
            org_id=org_id,
            provider=provider,
            nango_connection_id=nango_connection_id,
            nango_integration_id=nango_integration_id,
            provider_account_name=provider_account_name,
            status="active",
            metadata_json="{}",
            is_deleted=False,
            created_by_id=created_by_id,
        )
        self._session.add(account)
        await self._session.flush()
        await self._session.refresh(account)
        return account

    async def get_by_id(
        self, account_id: str, org_id: str
    ) -> Optional[ConnectedAccount]:
        """Get a connected account by ID, scoped to org.

        Args:
            account_id: Account ID.
            org_id: Organization ID for tenant isolation.

        Returns:
            ConnectedAccount or None if not found.
        """
        result = await self._session.execute(
            select(ConnectedAccount).where(
                ConnectedAccount.id == account_id,
                ConnectedAccount.org_id == org_id,
                ConnectedAccount.is_deleted == False,
            )
        )
        return result.scalar_one_or_none()

    async def get_active_by_org_and_provider(
        self, org_id: str, provider: str
    ) -> Optional[ConnectedAccount]:
        """Get the active connection for a provider in an org.

        Args:
            org_id: Organization ID.
            provider: Provider name.

        Returns:
            Active ConnectedAccount or None.
        """
        result = await self._session.execute(
            select(ConnectedAccount).where(
                ConnectedAccount.org_id == org_id,
                ConnectedAccount.provider == provider,
                ConnectedAccount.status == "active",
                ConnectedAccount.is_deleted == False,
            )
        )
        return result.scalar_one_or_none()

    async def list_by_org(
        self, org_id: str, include_inactive: bool = False
    ) -> list[ConnectedAccount]:
        """List all connected accounts for an org.

        Args:
            org_id: Organization ID.
            include_inactive: If True, include disconnected/error accounts.

        Returns:
            List of ConnectedAccount records.
        """
        query = select(ConnectedAccount).where(
            ConnectedAccount.org_id == org_id,
            ConnectedAccount.is_deleted == False,
        )
        if not include_inactive:
            query = query.where(ConnectedAccount.status == "active")
        query = query.order_by(ConnectedAccount.created_at.desc())

        result = await self._session.execute(query)
        return list(result.scalars().all())

    async def count_active_by_org(self, org_id: str) -> int:
        """Count active connections for an org.

        Args:
            org_id: Organization ID.

        Returns:
            Number of active connections.
        """
        from sqlalchemy import func

        result = await self._session.execute(
            select(func.count(ConnectedAccount.id)).where(
                ConnectedAccount.org_id == org_id,
                ConnectedAccount.status == "active",
                ConnectedAccount.is_deleted == False,
            )
        )
        return result.scalar_one()

    async def soft_delete(
        self, org_id: str, provider: str, user_id: Optional[str] = None
    ) -> bool:
        """Soft-delete a connected account.

        Args:
            org_id: Organization ID.
            provider: Provider name.
            user_id: ID of the user performing the disconnect.

        Returns:
            True if a record was found and deleted.
        """
        result = await self._session.execute(
            select(ConnectedAccount).where(
                ConnectedAccount.org_id == org_id,
                ConnectedAccount.provider == provider,
                ConnectedAccount.is_deleted == False,
            )
        )
        account = result.scalar_one_or_none()
        if not account:
            return False

        account.soft_delete(user_id=user_id)
        account.status = "disconnected"
        await self._session.flush()
        return True

    async def update_last_import(self, org_id: str, provider: str) -> None:
        """Update the last_import_at timestamp for a connection.

        Args:
            org_id: Organization ID.
            provider: Provider name.
        """
        await self._session.execute(
            update(ConnectedAccount)
            .where(
                ConnectedAccount.org_id == org_id,
                ConnectedAccount.provider == provider,
                ConnectedAccount.is_deleted == False,
            )
            .values(last_import_at=datetime.now(timezone.utc))
        )
        await self._session.flush()
