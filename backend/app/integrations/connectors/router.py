"""REST API endpoints for third-party app connectors.

RBAC: connect/disconnect require admin role. browse/import available to any user.
All endpoints require authentication and feature flag check.
"""

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.identity.auth.dependencies import get_current_user
from app.identity.billing.dependencies import get_tier_context_async
from app.platform.config import get_settings
from app.platform.database.connection import get_db
from app.security.permissions.decorators import RequireRole

from app.integrations.connectors.schemas import (
    BrowseResult,
    ConnectAccountRequest,
    ConnectedAccountResponse,
    ConnectorQuotaInfo,
    ImportItemsRequest,
    ImportResult,
    ProviderInfo,
    SendMessageRequest,
    SendResult,
)
from app.integrations.connectors.service import ConnectorService, ConnectorServiceError

logger = logging.getLogger(__name__)

router = APIRouter()

# Singleton service — initialized at startup via init_connector_service()
_connector_service: Optional[ConnectorService] = None


def init_connector_service(service: ConnectorService) -> None:
    """Initialize the module-level service singleton. Called from main.py."""
    global _connector_service
    _connector_service = service


def _get_service() -> ConnectorService:
    """Get the connector service singleton."""
    if _connector_service is None:
        raise HTTPException(status_code=503, detail="Connector service not initialized")
    return _connector_service


def _require_connectors_enabled() -> None:
    """Raise 404 if connectors feature is disabled."""
    settings = get_settings()
    if not settings.enable_connectors:
        raise HTTPException(status_code=404, detail="Connectors feature is not enabled")


def _get_tier(tier_ctx) -> str:
    """Extract tier string from tier context."""
    return tier_ctx.tier.value if hasattr(tier_ctx.tier, "value") else str(tier_ctx.tier)


@router.get(
    "/providers",
    response_model=list[ProviderInfo],
    summary="List available connector providers",
)
async def list_providers(
    current_user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[ProviderInfo]:
    """List all available providers with connection status for the org."""
    _require_connectors_enabled()
    service = _get_service()
    return await service.list_providers(db, current_user.org_id)


@router.get(
    "/accounts",
    response_model=list[ConnectedAccountResponse],
    summary="List connected accounts for the org",
)
async def list_accounts(
    current_user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[ConnectedAccountResponse]:
    """List all active connected accounts for the user's organization."""
    _require_connectors_enabled()
    service = _get_service()
    return await service.list_accounts(db, current_user.org_id)


@router.post(
    "/{provider}/connected",
    response_model=ConnectedAccountResponse,
    summary="Save connected account after OAuth (admin only)",
)
async def mark_connected(
    provider: str,
    body: ConnectAccountRequest,
    current_user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    _role_check=Depends(RequireRole(["owner", "admin"])),
) -> ConnectedAccountResponse:
    """Save the org↔Nango connection mapping after frontend OAuth completes.

    Requires admin or owner role.
    """
    _require_connectors_enabled()
    service = _get_service()
    tier_ctx = await get_tier_context_async(current_user.org_id, db)
    tier = _get_tier(tier_ctx)

    try:
        account = await service.connect_account(
            session=db,
            org_id=current_user.org_id,
            provider=provider,
            nango_connection_id=body.nango_connection_id,
            nango_integration_id=body.nango_integration_id,
            provider_account_name=body.provider_account_name,
            user_id=current_user.id,
            tier=tier,
        )
        await db.commit()
        return ConnectedAccountResponse.model_validate(account)
    except ConnectorServiceError as e:
        logger.warning(f"connector_connect_rejected org_id={current_user.org_id} error={e}")
        raise HTTPException(status_code=400, detail="Failed to connect account")
    except Exception:
        logger.error(
            f"connector_connect_failed org_id={current_user.org_id} provider={provider}"
        )
        raise HTTPException(status_code=500, detail="Failed to connect account")


@router.delete(
    "/accounts/{provider}",
    summary="Disconnect an account (admin only)",
)
async def disconnect_account(
    provider: str,
    current_user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    _role_check=Depends(RequireRole(["owner", "admin"])),
) -> dict:
    """Soft-delete the connected account and revoke Nango tokens.

    Requires admin or owner role.
    """
    _require_connectors_enabled()
    service = _get_service()

    try:
        deleted = await service.disconnect_account(
            session=db,
            org_id=current_user.org_id,
            provider=provider,
            user_id=current_user.id,
        )
        if not deleted:
            raise HTTPException(status_code=404, detail="No active connection found")
        await db.commit()
        return {"status": "disconnected", "provider": provider}
    except HTTPException:
        raise
    except Exception:
        logger.error(
            f"connector_disconnect_failed org_id={current_user.org_id} provider={provider}"
        )
        raise HTTPException(status_code=500, detail="Failed to disconnect account")


@router.get(
    "/{provider}/browse",
    response_model=BrowseResult,
    summary="Browse files/pages/channels from a connected provider",
)
async def browse_provider(
    provider: str,
    query: Optional[str] = Query(default=None, max_length=500),
    folder_id: Optional[str] = Query(default=None, max_length=255),
    page_token: Optional[str] = Query(default=None, max_length=500),
    page_size: int = Query(default=20, ge=1, le=100),
    current_user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> BrowseResult:
    """Browse files, pages, or channels from a connected provider."""
    _require_connectors_enabled()
    service = _get_service()

    try:
        return await service.browse(
            session=db,
            org_id=current_user.org_id,
            provider=provider,
            query=query,
            folder_id=folder_id,
            page_token=page_token,
            page_size=page_size,
        )
    except ConnectorServiceError as e:
        logger.warning(f"connector_browse_rejected org_id={current_user.org_id} error={e}")
        raise HTTPException(status_code=400, detail="Failed to browse provider")
    except Exception:
        logger.error(
            f"connector_browse_failed org_id={current_user.org_id} provider={provider}"
        )
        raise HTTPException(status_code=500, detail="Failed to browse provider")


@router.post(
    "/{provider}/import",
    response_model=ImportResult,
    summary="Import items from a connected provider",
)
async def import_items(
    provider: str,
    body: ImportItemsRequest,
    current_user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> ImportResult:
    """Import selected items into the document pipeline."""
    _require_connectors_enabled()
    service = _get_service()
    tier_ctx = await get_tier_context_async(current_user.org_id, db)
    tier = _get_tier(tier_ctx)

    try:
        result = await service.import_items(
            session=db,
            org_id=current_user.org_id,
            provider=provider,
            item_ids=body.item_ids,
            tier=tier,
        )
        await db.commit()
        return result
    except ConnectorServiceError as e:
        logger.warning(f"connector_import_rejected org_id={current_user.org_id} error={e}")
        if "limit reached" in str(e):
            raise HTTPException(status_code=429, detail="Import limit reached for this billing period")
        raise HTTPException(status_code=400, detail="Failed to import items")
    except Exception:
        logger.error(
            f"connector_import_failed org_id={current_user.org_id} provider={provider}"
        )
        raise HTTPException(status_code=500, detail="Failed to import items")


@router.post(
    "/{provider}/send",
    response_model=SendResult,
    summary="Send a message via a connected provider",
)
async def send_message(
    provider: str,
    body: SendMessageRequest,
    current_user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> SendResult:
    """Send a message via a connected provider (e.g., Slack)."""
    _require_connectors_enabled()
    service = _get_service()

    try:
        return await service.send_message(
            session=db,
            org_id=current_user.org_id,
            provider=provider,
            channel=body.channel,
            message=body.message,
        )
    except ConnectorServiceError as e:
        logger.warning(f"connector_send_rejected org_id={current_user.org_id} error={e}")
        raise HTTPException(status_code=400, detail="Failed to send message")
    except NotImplementedError:
        raise HTTPException(status_code=400, detail=f"{provider} does not support sending")
    except Exception:
        logger.error(
            f"connector_send_failed org_id={current_user.org_id} provider={provider}"
        )
        raise HTTPException(status_code=500, detail="Failed to send message")


@router.get(
    "/quota",
    response_model=ConnectorQuotaInfo,
    summary="Get connector quota usage",
)
async def get_quota(
    current_user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> ConnectorQuotaInfo:
    """Return current monthly usage and limits for connectors."""
    _require_connectors_enabled()
    service = _get_service()
    tier_ctx = await get_tier_context_async(current_user.org_id, db)
    tier = _get_tier(tier_ctx)

    return await service.get_quota_info(db, current_user.org_id, tier)
