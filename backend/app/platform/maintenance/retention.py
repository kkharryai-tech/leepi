"""Retention enforcement — soft-deletes expired documents for tiers with retention limits.

Extracted from backend/scripts/enforce_retention.py for use in the nightly
Celery Beat maintenance scheduler. The CLI script delegates to this module.

Free-tier orgs have 90-day retention. Documents older than the retention
period are soft-deleted (is_deleted=true, deleted_at=NOW()). Run
purge_deleted_documents afterward to hard-delete and reclaim space.
"""

from typing import Any, Dict

from app.platform.logging import get_logger

logger = get_logger(__name__)


async def enforce_retention(conn: Any, dry_run: bool = True) -> Dict[str, int]:
    """Enforce data retention policy by soft-deleting expired documents.

    Scans all active organizations, finds documents older than the tier's
    retention_days limit, and soft-deletes them.

    Args:
        conn: asyncpg connection (autocommit mode).
        dry_run: If True, count only — no modifications.

    Returns:
        Dict with keys:
            - total_soft_deleted (live) or total_would_delete (dry_run)
            - orgs_processed: number of orgs that had expired docs
            - orgs_skipped: number of orgs with unlimited retention

    Raises:
        asyncpg.PostgresError: On database connection or query failures.
    """
    from app.identity.billing.quotas.limits import TIER_QUOTAS

    # Build tier → retention_days lookup
    tier_retention: Dict[str, int] = {}
    for tier, quotas in TIER_QUOTAS.items():
        tier_retention[tier.value] = quotas.get("retention_days", -1)

    # Get all active orgs
    orgs = await conn.fetch(
        "SELECT id, subscription_tier FROM organizations WHERE is_deleted = false"
    )

    total_affected = 0
    orgs_processed = 0
    orgs_skipped = 0

    for org in orgs:
        org_id = org["id"]
        tier = org["subscription_tier"]
        retention_days = tier_retention.get(tier, -1)

        if retention_days == -1:
            orgs_skipped += 1
            continue

        # Count expired docs
        count = await conn.fetchval(
            """
            SELECT COUNT(*) FROM documents
            WHERE org_id = $1
              AND created_at < NOW() - INTERVAL '1 day' * $2
              AND is_deleted = false
            """,
            org_id,
            retention_days,
        )

        if count == 0:
            continue

        if dry_run:
            logger.info(
                f"retention_preview org_id={org_id} tier={tier} "
                f"expired_docs={count} retention_days={retention_days}"
            )
            total_affected += count
        else:
            result = await conn.execute(
                """
                UPDATE documents
                SET is_deleted = true, deleted_at = NOW()
                WHERE org_id = $1
                  AND created_at < NOW() - INTERVAL '1 day' * $2
                  AND is_deleted = false
                """,
                org_id,
                retention_days,
            )
            n = int(result.split()[-1])
            total_affected += n
            orgs_processed += 1
            logger.info(
                f"retention_enforced org_id={org_id} tier={tier} "
                f"soft_deleted={n} retention_days={retention_days}"
            )

    if dry_run:
        return {
            "total_would_delete": total_affected,
            "orgs_processed": 0,
            "orgs_skipped": orgs_skipped,
        }

    return {
        "total_soft_deleted": total_affected,
        "orgs_processed": orgs_processed,
        "orgs_skipped": orgs_skipped,
    }
