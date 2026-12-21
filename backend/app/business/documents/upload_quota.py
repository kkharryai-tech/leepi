"""Upload quota enforcement — daily upload cap.

Redis-based atomic counters with fail-open semantics. Follows the same
pattern as WorkflowQuotaManager in agents/quota.py.

Daily upload key:  ``leepi:upload_daily:{org_id}:{YYYY-MM-DD}``  TTL 86400s
"""

import logging
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)


class UploadQuotaManager:
    """Redis-based daily upload quota per organization.

    Fail-open: if Redis is down, uploads are allowed.
    """

    def __init__(self, cache: Any) -> None:
        self._cache = cache

    def _make_key(self, org_id: str) -> str:
        today = datetime.utcnow().strftime("%Y-%m-%d")
        return f"leepi:upload_daily:{org_id}:{today}"

    async def check_and_increment(self, org_id: str, limit: int) -> tuple[bool, int]:
        """
        Check if upload is allowed and increment counter.

        Args:
            org_id: Organization ID
            limit: Max uploads per day (-1 = unlimited)

        Returns:
            Tuple of (allowed, current_count)
        """
        if limit == -1:
            return True, 0

        key = self._make_key(org_id)
        try:
            redis = self._cache._redis
            current = await redis.incr(key)
            if current == 1:
                await redis.expire(key, 86400)
            if current > limit:
                return False, current
            return True, current
        except Exception as e:
            logger.warning(f"Upload quota check failed (fail-open): {e}")
            return True, 0

    async def get_usage(self, org_id: str) -> int:
        """Get current daily upload count."""
        key = self._make_key(org_id)
        try:
            redis = self._cache._redis
            val = await redis.get(key)
            return int(val) if val else 0
        except Exception:
            return 0
