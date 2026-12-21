"""Redis-based monthly quota for connector imports.

Same pattern as ToolsQuotaManager — atomic increment with auto-expiry.
Fail-open: cache failures allow execution (never block users due to Redis issues).
"""

import logging
from datetime import datetime
from typing import Any, Optional

logger = logging.getLogger(__name__)

CONNECTOR_MONTHLY_LIMITS: dict[str, int] = {
    "free": 0,
    "starter": 50,
    "pro": 500,
    "business": -1,  # unlimited
}

CONNECTOR_ACCOUNT_LIMITS: dict[str, int] = {
    "free": 0,
    "starter": 1,
    "pro": 3,
    "business": -1,  # unlimited
}


class ConnectorQuotaManager:
    """Cache-based monthly connector import quota per organization.

    Key format: ``leepi:connector_quota:{org_id}:{YYYY-MM}``
    Auto-expires via 2678400s TTL (31 days) on first use.

    Uses the ICache protocol (same as ToolsQuotaManager):
    - ``increment(key, amount=1)`` for atomic counter
    - ``set(key, value, ttl=N)`` to set TTL on first use
    - ``increment(key, amount=-1)`` for rollback on over-limit

    Args:
        cache: ICache-compatible cache (RedisCache or MemoryCache).
    """

    # 31 days in seconds
    _MONTHLY_TTL = 31 * 24 * 60 * 60

    def __init__(self, cache: Optional[Any] = None) -> None:
        self._cache = cache

    def _make_key(self, org_id: str) -> str:
        """Build cache key for monthly counter."""
        month = datetime.utcnow().strftime("%Y-%m")
        return f"leepi:connector_quota:{org_id}:{month}"

    async def check_and_consume(self, org_id: str, tier: str) -> bool:
        """Atomically check and consume one import quota unit.

        Args:
            org_id: Organization ID.
            tier: Subscription tier name (free, starter, pro, business).

        Returns:
            True if the import is allowed.
        """
        limit = CONNECTOR_MONTHLY_LIMITS.get(tier, CONNECTOR_MONTHLY_LIMITS["free"])

        # Free tier: always blocked
        if limit == 0:
            return False

        # Unlimited tier: always allowed
        if limit == -1:
            return True

        if not self._cache:
            logger.warning(f"connector_quota_no_cache org_id={org_id} — allowing")
            return True

        key = self._make_key(org_id)

        try:
            new_count = await self._cache.increment(key, amount=1)

            # Set TTL on first use
            if new_count == 1:
                await self._cache.set(key, str(new_count), ttl=self._MONTHLY_TTL)

            if new_count > limit:
                await self._cache.increment(key, amount=-1)
                logger.warning(
                    f"connector_quota_exceeded org_id={org_id} tier={tier} "
                    f"count={new_count} limit={limit}"
                )
                return False

            return True
        except Exception as e:
            logger.warning(
                f"connector_quota_check_failed org_id={org_id} error={e} — allowing"
            )
            return True

    async def get_usage(self, org_id: str, tier: str) -> dict[str, Any]:
        """Get current monthly import usage.

        Args:
            org_id: Organization ID.
            tier: Subscription tier name.

        Returns:
            Dict with used, limit, remaining keys.
        """
        limit = CONNECTOR_MONTHLY_LIMITS.get(tier, CONNECTOR_MONTHLY_LIMITS["free"])
        used = 0

        if self._cache:
            key = self._make_key(org_id)
            try:
                val = await self._cache.get(key)
                used = int(val) if val else 0
            except Exception:
                pass

        effective_limit = limit if limit != -1 else 999999
        return {
            "used": used,
            "limit": limit,
            "remaining": max(0, effective_limit - used) if limit != -1 else -1,
        }

    @staticmethod
    def check_account_limit(current_count: int, tier: str) -> bool:
        """Check if the org can add another connected account.

        Args:
            current_count: Current number of active connected accounts.
            tier: Subscription tier name.

        Returns:
            True if adding another account is allowed.
        """
        limit = CONNECTOR_ACCOUNT_LIMITS.get(tier, CONNECTOR_ACCOUNT_LIMITS["free"])
        if limit == -1:
            return True
        if limit == 0:
            return False
        return current_count < limit
