"""
Quota manager for billing module.

Provides centralized quota management, checking, and enforcement.
"""

import structlog
from datetime import datetime
from typing import Optional, Protocol, Dict, Any, Tuple

from app.identity.tenants.models import SubscriptionTier
from app.identity.billing.models import UsageQuota
from app.identity.billing.schemas import QuotaCheckResponse, QuotaType
from app.identity.billing.events import (
    QuotaWarning,
    QuotaExceeded,
    QuotaReset,
    QuotaIncreased,
    QuotaDecreased,
)
from app.identity.billing.quotas.limits import (
    get_quota_limits,
    get_tier_features,
    QUOTA_WARNING_THRESHOLD,
    QUOTA_CRITICAL_THRESHOLD,
)

logger = structlog.get_logger(__name__)


class IUsageQuotaRepository(Protocol):
    """Protocol for usage quota repository."""

    async def get_by_org_id(self, org_id: str) -> Optional[UsageQuota]:
        """Get quota by organization ID."""
        ...

    async def create(self, quota: UsageQuota) -> UsageQuota:
        """Create a new quota record."""
        ...

    async def update(self, quota: UsageQuota) -> UsageQuota:
        """Update a quota record."""
        ...


class IEventBus(Protocol):
    """Protocol for event bus."""

    async def publish(self, event: Any) -> None:
        """Publish a domain event."""
        ...


class QuotaManager:
    """
    Manages usage quota checks and updates.

    This is the primary interface for other modules to check and consume quotas.
    """

    def __init__(
        self,
        quota_repo: IUsageQuotaRepository,
        event_bus: Optional[IEventBus] = None,
    ):
        """
        Initialize quota manager.

        Args:
            quota_repo: Repository for quota data access
            event_bus: Optional event bus for publishing events
        """
        self.quota_repo = quota_repo
        self.event_bus = event_bus

    async def get_quota(self, org_id: str) -> Optional[UsageQuota]:
        """
        Get quota for an organization.

        Args:
            org_id: Organization ID

        Returns:
            UsageQuota or None if not found
        """
        return await self.quota_repo.get_by_org_id(org_id)

    async def check_quota(
        self,
        org_id: str,
        quota_type: QuotaType,
        amount: int = 1,
    ) -> QuotaCheckResponse:
        """
        Check if quota allows the requested amount.

        Args:
            org_id: Organization ID
            quota_type: Type of quota to check
            amount: Amount to check (default: 1)

        Returns:
            QuotaCheckResponse with check result
        """
        quota = await self.quota_repo.get_by_org_id(org_id)
        if not quota:
            logger.warning("quota_not_found", org_id=org_id)
            return QuotaCheckResponse(
                allowed=False,
                quota_type=quota_type.value,
                current_usage=0,
                limit=0,
                remaining=0,
                percentage_used=100.0,
                message="Quota not found for organization",
            )

        # Get values based on quota type
        if quota_type == QuotaType.TOKENS:
            current = quota.tokens_used_this_period
            limit = quota.monthly_token_limit
            remaining = quota.tokens_remaining
        elif quota_type == QuotaType.DOCUMENTS:
            current = quota.documents_count
            limit = quota.max_documents
            remaining = quota.documents_remaining
        elif quota_type == QuotaType.STORAGE:
            current = quota.storage_used_bytes
            limit = quota.storage_limit_bytes
            remaining = quota.storage_remaining_bytes
        elif quota_type == QuotaType.QUERIES:
            current = quota.queries_today
            limit = quota.daily_query_limit
            remaining = quota.queries_remaining_today
        elif quota_type == QuotaType.MEMBERS:
            current = quota.members_count
            limit = quota.max_members
            remaining = quota.members_remaining
        else:
            return QuotaCheckResponse(
                allowed=False,
                quota_type=quota_type.value,
                current_usage=0,
                limit=0,
                remaining=0,
                percentage_used=0.0,
                message=f"Unknown quota type: {quota_type}",
            )

        allowed = remaining >= amount
        percentage_used = (current / limit * 100) if limit > 0 else 100.0

        message = None
        if not allowed:
            message = f"Insufficient {quota_type.value} quota. Requested: {amount}, Remaining: {remaining}"

        return QuotaCheckResponse(
            allowed=allowed,
            quota_type=quota_type.value,
            current_usage=current,
            limit=limit,
            remaining=remaining,
            percentage_used=round(percentage_used, 2),
            message=message,
        )

    # Maps QuotaType to (usage_field, limit_field) for atomic operations
    _QUOTA_FIELD_MAP: Dict[str, Tuple[str, str]] = {
        "tokens": ("tokens_used_this_period", "monthly_token_limit"),
        "documents": ("documents_count", "max_documents"),
        "storage": ("storage_used_bytes", "storage_limit_bytes"),
        "queries": ("queries_today", "daily_query_limit"),
        "members": ("members_count", "max_members"),
    }

    async def check_and_consume(
        self,
        org_id: str,
        quota_type: QuotaType,
        amount: int = 1,
        user_id: Optional[str] = None,
    ) -> Tuple[bool, Optional[str]]:
        """
        Atomically check and consume quota in a single SQL UPDATE.

        Uses UPDATE ... WHERE usage + amount <= limit to prevent race conditions.
        """
        field_map = self._QUOTA_FIELD_MAP.get(quota_type.value)
        if not field_map:
            return False, f"Unknown quota type: {quota_type}"

        usage_field, limit_field = field_map

        # Single atomic SQL: UPDATE WHERE usage + amount <= limit
        updated = await self.quota_repo.atomic_check_and_increment(
            org_id=org_id,
            field_name=usage_field,
            limit_field_name=limit_field,
            amount=amount,
        )

        if not updated:
            # Either org not found or limit exceeded — check which
            check_result = await self.check_quota(org_id, quota_type, amount)
            await self._publish_event(QuotaExceeded(
                org_id=org_id,
                user_id=user_id,
                quota_type=quota_type.value,
                current_usage=check_result.current_usage,
                limit=check_result.limit,
                requested_amount=amount,
                action_blocked=f"Attempted to use {amount} {quota_type.value}",
            ))
            logger.warning(
                "quota_exceeded",
                org_id=org_id,
                quota_type=quota_type.value,
                current=check_result.current_usage,
                limit=check_result.limit,
                requested=amount,
            )
            return False, check_result.message

        # Check for warning thresholds after consumption
        await self._check_warning_thresholds(org_id, quota_type, user_id)

        return True, None

    async def consume_quota(
        self,
        org_id: str,
        quota_type: QuotaType,
        amount: int = 1,
    ) -> Optional[UsageQuota]:
        """
        Consume quota without checking (use check_and_consume for safe consumption).

        Args:
            org_id: Organization ID
            quota_type: Type of quota to consume
            amount: Amount to consume

        Returns:
            Updated UsageQuota or None
        """
        quota = await self.quota_repo.get_by_org_id(org_id)
        if not quota:
            return None

        if quota_type == QuotaType.TOKENS:
            quota.consume_tokens(amount)
        elif quota_type == QuotaType.DOCUMENTS:
            quota.increment_documents(amount)
        elif quota_type == QuotaType.STORAGE:
            quota.consume_storage(amount)
        elif quota_type == QuotaType.QUERIES:
            quota.increment_queries()
        elif quota_type == QuotaType.MEMBERS:
            quota.members_count += amount

        logger.info(
            "quota_consumed",
            org_id=org_id,
            quota_type=quota_type.value,
            amount=amount,
        )

        return await self.quota_repo.update(quota)

    async def release_quota(
        self,
        org_id: str,
        quota_type: QuotaType,
        amount: int = 1,
    ) -> Optional[UsageQuota]:
        """
        Release quota back (e.g., when document is deleted).

        Args:
            org_id: Organization ID
            quota_type: Type of quota to release
            amount: Amount to release

        Returns:
            Updated UsageQuota or None
        """
        quota = await self.quota_repo.get_by_org_id(org_id)
        if not quota:
            return None

        if quota_type == QuotaType.TOKENS:
            quota.release_tokens(amount)
        elif quota_type == QuotaType.DOCUMENTS:
            quota.decrement_documents(amount)
        elif quota_type == QuotaType.STORAGE:
            quota.release_storage(amount)
        elif quota_type == QuotaType.MEMBERS:
            quota.members_count = max(1, quota.members_count - amount)  # Always keep at least 1

        logger.info(
            "quota_released",
            org_id=org_id,
            quota_type=quota_type.value,
            amount=amount,
        )

        return await self.quota_repo.update(quota)

    async def initialize_quota(
        self,
        org_id: str,
        tier: SubscriptionTier,
    ) -> UsageQuota:
        """
        Initialize quotas for a new organization/subscription.

        Args:
            org_id: Organization ID
            tier: Subscription tier

        Returns:
            Created UsageQuota
        """
        from uuid import uuid4

        limits = get_quota_limits(tier)
        features = get_tier_features(tier)
        now = datetime.utcnow()

        # Set period_end to first day of next month
        if now.month == 12:
            period_end = datetime(now.year + 1, 1, 1)
        else:
            period_end = datetime(now.year, now.month + 1, 1)

        quota = UsageQuota(
            id=str(uuid4()),
            org_id=org_id,
            monthly_token_limit=limits["monthly_token_limit"],
            max_documents=limits["max_documents"],
            storage_limit_bytes=limits["storage_limit_bytes"],
            daily_query_limit=limits["daily_query_limit"],
            max_members=limits["max_members"],
            features=features,
            period_start=now,
            period_end=period_end,
            queries_today_reset_at=now,
        )

        created = await self.quota_repo.create(quota)

        logger.info(
            "quota_initialized",
            org_id=org_id,
            tier=tier.value,
            token_limit=limits["monthly_token_limit"],
            doc_limit=limits["max_documents"],
        )

        return created

    async def update_quota_for_tier(
        self,
        org_id: str,
        new_tier: SubscriptionTier,
        old_tier: Optional[SubscriptionTier] = None,
        user_id: Optional[str] = None,
    ) -> Optional[UsageQuota]:
        """
        Update quota limits when tier changes.

        Args:
            org_id: Organization ID
            new_tier: New subscription tier
            old_tier: Previous tier (for event emission)
            user_id: User making the change

        Returns:
            Updated UsageQuota or None
        """
        quota = await self.quota_repo.get_by_org_id(org_id)
        if not quota:
            # Initialize if doesn't exist
            return await self.initialize_quota(org_id, new_tier)

        old_limits = {
            "monthly_token_limit": quota.monthly_token_limit,
            "max_documents": quota.max_documents,
            "storage_limit_bytes": quota.storage_limit_bytes,
            "daily_query_limit": quota.daily_query_limit,
            "max_members": quota.max_members,
        }

        new_limits = get_quota_limits(new_tier)
        new_features = get_tier_features(new_tier)

        # Update limits
        quota.monthly_token_limit = new_limits["monthly_token_limit"]
        quota.max_documents = new_limits["max_documents"]
        quota.storage_limit_bytes = new_limits["storage_limit_bytes"]
        quota.daily_query_limit = new_limits["daily_query_limit"]
        quota.max_members = new_limits["max_members"]
        quota.features = new_features

        updated = await self.quota_repo.update(quota)

        # Emit events for changed quotas
        for key, old_value in old_limits.items():
            new_value = new_limits[key]
            if new_value > old_value:
                await self._publish_event(QuotaIncreased(
                    org_id=org_id,
                    user_id=user_id,
                    quota_type=key.replace("monthly_", "").replace("max_", "").replace("_limit", ""),
                    old_limit=old_value,
                    new_limit=new_value,
                    reason="tier_upgrade" if new_value > old_value else "tier_change",
                ))
            elif new_value < old_value:
                # Determine current usage for this quota type
                current_usage = self._get_current_usage(quota, key)
                await self._publish_event(QuotaDecreased(
                    org_id=org_id,
                    user_id=user_id,
                    quota_type=key.replace("monthly_", "").replace("max_", "").replace("_limit", ""),
                    old_limit=old_value,
                    new_limit=new_value,
                    current_usage=current_usage,
                    over_limit=current_usage > new_value,
                    reason="tier_downgrade",
                ))

        logger.info(
            "quota_updated_for_tier",
            org_id=org_id,
            old_tier=old_tier.value if old_tier else None,
            new_tier=new_tier.value,
        )

        return updated

    async def reset_daily_queries(self, org_id: str) -> Optional[UsageQuota]:
        """
        Reset daily query counter for an organization.

        Args:
            org_id: Organization ID

        Returns:
            Updated UsageQuota or None
        """
        quota = await self.quota_repo.get_by_org_id(org_id)
        if not quota:
            return None

        previous_queries = quota.queries_today
        quota.reset_daily_queries()
        updated = await self.quota_repo.update(quota)

        await self._publish_event(QuotaReset(
            org_id=org_id,
            reset_type="daily",
            quota_types_reset=["queries"],
            previous_usage={"queries": previous_queries},
        ))

        logger.info("daily_queries_reset", org_id=org_id, previous_queries=previous_queries)

        return updated

    async def reset_monthly_usage(self, org_id: str) -> Optional[UsageQuota]:
        """
        Reset monthly usage counters for an organization.

        Args:
            org_id: Organization ID

        Returns:
            Updated UsageQuota or None
        """
        quota = await self.quota_repo.get_by_org_id(org_id)
        if not quota:
            return None

        previous_usage = {
            "tokens": quota.tokens_used_this_period,
        }
        quota.reset_monthly_usage()
        updated = await self.quota_repo.update(quota)

        await self._publish_event(QuotaReset(
            org_id=org_id,
            reset_type="monthly",
            quota_types_reset=["tokens"],
            previous_usage=previous_usage,
        ))

        logger.info(
            "monthly_usage_reset",
            org_id=org_id,
            previous_tokens=previous_usage["tokens"],
        )

        return updated

    async def has_feature(self, org_id: str, feature: str) -> bool:
        """
        Check if organization has access to a feature.

        Args:
            org_id: Organization ID
            feature: Feature name

        Returns:
            True if feature is enabled
        """
        quota = await self.quota_repo.get_by_org_id(org_id)
        if not quota:
            return False
        return quota.has_feature(feature)

    async def _check_warning_thresholds(
        self,
        org_id: str,
        quota_type: QuotaType,
        user_id: Optional[str] = None,
    ) -> None:
        """Check and emit warning events if thresholds are reached."""
        check_result = await self.check_quota(org_id, quota_type, 0)

        if check_result.percentage_used >= QUOTA_CRITICAL_THRESHOLD:
            await self._publish_event(QuotaWarning(
                org_id=org_id,
                user_id=user_id,
                quota_type=quota_type.value,
                current_usage=check_result.current_usage,
                limit=check_result.limit,
                percentage_used=check_result.percentage_used,
                threshold_percent=QUOTA_CRITICAL_THRESHOLD,
            ))
        elif check_result.percentage_used >= QUOTA_WARNING_THRESHOLD:
            await self._publish_event(QuotaWarning(
                org_id=org_id,
                user_id=user_id,
                quota_type=quota_type.value,
                current_usage=check_result.current_usage,
                limit=check_result.limit,
                percentage_used=check_result.percentage_used,
                threshold_percent=QUOTA_WARNING_THRESHOLD,
            ))

    def _get_current_usage(self, quota: UsageQuota, limit_key: str) -> int:
        """Get current usage for a quota type based on limit key."""
        mapping = {
            "monthly_token_limit": quota.tokens_used_this_period,
            "max_documents": quota.documents_count,
            "storage_limit_bytes": quota.storage_used_bytes,
            "daily_query_limit": quota.queries_today,
            "max_members": quota.members_count,
        }
        return mapping.get(limit_key, 0)

    async def _publish_event(self, event: Any) -> None:
        """Publish event if event bus is available."""
        if self.event_bus:
            try:
                await self.event_bus.publish_async(event)
            except Exception as e:
                logger.error("event_publish_failed", event_type=event.event_type, error=str(e))
