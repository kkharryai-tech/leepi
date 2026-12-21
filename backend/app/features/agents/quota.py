"""Workflow quota enforcement and concurrency control.

WorkflowQuotaManager: Redis-based monthly execution quota per org.
WorkflowConcurrencyGuard: asyncio.Semaphore per org for max concurrent workflows.

Both are fail-open — Redis/semaphore failures allow execution rather than
blocking users. This is a deliberate trade-off: occasional over-quota
is preferable to downtime.

Typical usage:
    quota_mgr = WorkflowQuotaManager(cache=redis_cache)
    if not await quota_mgr.check_and_consume("org-1", "free"):
        raise WorkflowQuotaExceededError(...)

    guard = WorkflowConcurrencyGuard()
    async with guard.workflow_slot("org-1", "pro") as acquired:
        if not acquired:
            raise WorkflowConcurrencyExceededError(...)
        await orchestrator.execute(...)
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Optional

from cachetools import TTLCache

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tier limits — mirrors TIER_QUOTAS in limits.py
# Duplicated here to avoid import cycle (agents → identity → tenants → models)
# Single source of truth remains limits.py; these are read at init time.
# ---------------------------------------------------------------------------

WORKFLOW_MONTHLY_LIMITS = {
    "free": 3,
    "starter": 50,
    "pro": 500,
    "business": -1,  # unlimited
}

WORKFLOW_CONCURRENCY_LIMITS = {
    "free": 1,
    "starter": 2,
    "pro": 5,
    "business": 10,
}


class WorkflowQuotaManager:
    """Redis-based monthly workflow execution quota per organization.

    Uses atomic INCR to count executions per month. Key format:
    ``leepi:workflow_quota:{org_id}:{YYYY-MM}``

    The key auto-expires at end of month via TTL, so no cleanup needed.
    Fail-open: if Redis is down, executions are allowed.

    Attributes:
        _cache: ICache implementation (RedisCache in production).
    """

    def __init__(self, cache: Any) -> None:
        """Initialize quota manager.

        Args:
            cache: ICache-compatible cache (RedisCache or mock).
        """
        self._cache = cache
        # In-memory fallback when Redis is unavailable (hourly TTL, max 1000 orgs)
        self._fallback_counts: TTLCache[str, int] = TTLCache(maxsize=1000, ttl=3600)

    def _make_quota_key(self, org_id: str) -> str:
        """Build Redis key for quota counter.

        Args:
            org_id: Organization ID.

        Returns:
            Key like ``leepi:workflow_quota:org-1:2026-02``.
        """
        month = datetime.utcnow().strftime("%Y-%m")
        return f"leepi:workflow_quota:{org_id}:{month}"

    def _get_monthly_limit(self, tier: str) -> int:
        """Get monthly execution limit for a tier.

        Args:
            tier: Subscription tier name (free/starter/pro/business).

        Returns:
            Monthly limit (-1 = unlimited).
        """
        return WORKFLOW_MONTHLY_LIMITS.get(tier, 3)

    def _seconds_until_month_end(self) -> int:
        """Calculate seconds remaining in the current month.

        Returns:
            Seconds until the first day of next month.
        """
        now = datetime.utcnow()
        if now.month == 12:
            next_month = datetime(now.year + 1, 1, 1)
        else:
            next_month = datetime(now.year, now.month + 1, 1)
        delta = next_month - now
        return max(int(delta.total_seconds()), 1)

    async def check_and_consume(self, org_id: str, tier: str) -> bool:
        """Atomically check and consume one quota unit.

        Increments the counter first (atomic), then checks against the
        tier limit. If over limit, decrements back. This ensures no
        race conditions between concurrent requests.

        Args:
            org_id: Organization ID.
            tier: Subscription tier name.

        Returns:
            True if execution is allowed, False if quota exceeded.
        """
        limit = self._get_monthly_limit(tier)

        # Unlimited tier — skip Redis entirely
        if limit == -1:
            return True

        key = self._make_quota_key(org_id)

        try:
            # Atomic increment
            new_count = await self._cache.increment(key, amount=1)

            # Set TTL on first use (count == 1 means key was just created)
            if new_count == 1:
                ttl = self._seconds_until_month_end()
                await self._cache.set(key, str(new_count), ttl=ttl)

            # Check against limit
            if new_count > limit:
                # Over limit — rollback the increment
                await self._cache.increment(key, amount=-1)
                logger.warning(
                    f"workflow_quota_exceeded org_id={org_id} tier={tier} "
                    f"count={new_count} limit={limit}"
                )
                return False

            logger.info(
                f"workflow_quota_consumed org_id={org_id} tier={tier} "
                f"count={new_count}/{limit}"
            )
            return True

        except Exception as e:
            # Redis unavailable — fall back to in-memory rate limiting
            logger.warning(
                f"workflow_quota_redis_fallback org_id={org_id} error={e}"
            )
            return self._check_memory_fallback(org_id, tier)

    def _check_memory_fallback(self, org_id: str, tier: str) -> bool:
        """In-memory rate limiting when Redis is down.

        Uses cachetools TTLCache (1-hour TTL) to prevent unlimited execution.
        Less precise than Redis (per-process, hourly vs monthly) but prevents
        abuse when Redis is unavailable.

        Args:
            org_id: Organization ID.
            tier: Subscription tier name.

        Returns:
            True if execution allowed, False if over limit.
        """
        limit = self._get_monthly_limit(tier)
        if limit == -1:
            return True
        current = self._fallback_counts.get(org_id, 0)
        if current >= limit:
            logger.warning(
                f"workflow_quota_memory_exceeded org_id={org_id} "
                f"tier={tier} count={current} limit={limit}"
            )
            return False
        self._fallback_counts[org_id] = current + 1
        return True

    async def get_remaining(self, org_id: str, tier: str) -> dict[str, Any]:
        """Get remaining quota for an organization.

        Args:
            org_id: Organization ID.
            tier: Subscription tier name.

        Returns:
            Dict with remaining, limit, used, and month keys.
        """
        limit = self._get_monthly_limit(tier)

        if limit == -1:
            return {
                "remaining": -1,
                "limit": -1,
                "used": 0,
                "month": datetime.utcnow().strftime("%Y-%m"),
            }

        try:
            key = self._make_quota_key(org_id)
            raw = await self._cache.get(key)
            used = int(raw) if raw is not None else 0
            remaining = max(limit - used, 0)

            return {
                "remaining": remaining,
                "limit": limit,
                "used": used,
                "month": datetime.utcnow().strftime("%Y-%m"),
            }
        except Exception as e:
            logger.error(
                f"workflow_quota_get_failed org_id={org_id} error={e}"
            )
            return {
                "remaining": -1,
                "limit": limit,
                "used": 0,
                "month": datetime.utcnow().strftime("%Y-%m"),
            }


class WorkflowConcurrencyGuard:
    """Per-org concurrency limiter using asyncio.Semaphore.

    Creates one semaphore per org_id, sized by the org's tier limit.
    Tracks active execution count for monitoring.

    Note: This is per-process. If running multiple replicas, each
    process has independent semaphores. For distributed concurrency
    control, upgrade to Redis distributed locks.

    Attributes:
        _semaphores: Dict mapping org_id to asyncio.Semaphore.
        _active_counts: Dict mapping org_id to active execution count.
    """

    def __init__(self) -> None:
        """Initialize concurrency guard."""
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._active_counts: dict[str, int] = {}

    def _get_limit_for_tier(self, tier: str) -> int:
        """Get concurrency limit for a tier.

        Args:
            tier: Subscription tier name.

        Returns:
            Max concurrent workflows for the tier.
        """
        return WORKFLOW_CONCURRENCY_LIMITS.get(tier, 1)

    def _get_or_create_semaphore(
        self, org_id: str, tier: str
    ) -> asyncio.Semaphore:
        """Get or create a semaphore for an org.

        Args:
            org_id: Organization ID.
            tier: Subscription tier name.

        Returns:
            asyncio.Semaphore sized for the tier.
        """
        if org_id not in self._semaphores:
            limit = self._get_limit_for_tier(tier)
            self._semaphores[org_id] = asyncio.Semaphore(limit)
            self._active_counts[org_id] = 0
        return self._semaphores[org_id]

    async def try_acquire(self, org_id: str, tier: str) -> bool:
        """Try to acquire a workflow execution slot (non-blocking).

        Args:
            org_id: Organization ID.
            tier: Subscription tier name.

        Returns:
            True if slot acquired, False if at concurrency limit.
        """
        sem = self._get_or_create_semaphore(org_id, tier)

        # Non-blocking acquire attempt
        if sem._value <= 0:
            logger.warning(
                f"workflow_concurrency_exceeded org_id={org_id} tier={tier} "
                f"active={self.get_active_count(org_id)}"
            )
            return False

        await sem.acquire()
        self._active_counts[org_id] = self._active_counts.get(org_id, 0) + 1
        logger.info(
            f"workflow_slot_acquired org_id={org_id} "
            f"active={self._active_counts[org_id]}"
        )
        return True

    def release(self, org_id: str) -> None:
        """Release a workflow execution slot.

        Args:
            org_id: Organization ID.
        """
        if org_id not in self._semaphores:
            return

        self._semaphores[org_id].release()
        self._active_counts[org_id] = max(
            self._active_counts.get(org_id, 0) - 1, 0
        )
        logger.info(
            f"workflow_slot_released org_id={org_id} "
            f"active={self._active_counts[org_id]}"
        )

    def get_active_count(self, org_id: str) -> int:
        """Get number of active workflow executions for an org.

        Args:
            org_id: Organization ID.

        Returns:
            Number of currently active workflows.
        """
        return self._active_counts.get(org_id, 0)

    @asynccontextmanager
    async def workflow_slot(self, org_id: str, tier: str):
        """Async context manager for workflow execution slots.

        Acquires a slot on enter, releases on exit (even on exception).
        Yields True if acquired, False if at limit.

        Args:
            org_id: Organization ID.
            tier: Subscription tier name.

        Yields:
            True if slot was acquired, False if at concurrency limit.
        """
        acquired = await self.try_acquire(org_id, tier)
        try:
            yield acquired
        finally:
            if acquired:
                self.release(org_id)
