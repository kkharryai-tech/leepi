"""
Admin router for maintenance operations.

WARNING: These endpoints should be protected in production!
"""
from datetime import datetime, timedelta
from enum import Enum
from typing import Literal, Optional
from fastapi import APIRouter, HTTPException, Depends, Query
from pydantic import BaseModel as PydanticBaseModel, field_validator
from sqlalchemy import text, func, select, and_, update
from sqlalchemy.ext.asyncio import AsyncSession
from app.platform.database.connection import async_engine, get_db
from app.platform.database.base_model import BaseModel
from app.platform.logging import get_logger
from app.identity.auth.dependencies import get_current_user
from app.identity.auth.models import User
from app.identity.tenants.models import SubscriptionTier
from app.identity.billing.quotas.limits import TIER_QUOTAS, TIER_FEATURES

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/admin", tags=["admin"])

# Separate router for endpoints that must work in production (tier mgmt, metrics).
# Debug endpoints stay on `router` which is environment-gated in main.py.
prod_router = APIRouter(prefix="/api/v1/admin", tags=["admin"])


# ─── Schemas for tier management ───

class ChangeTierBody(PydanticBaseModel):
    """Request body for superuser tier change."""
    tier: str

    @field_validator("tier")
    @classmethod
    def validate_tier(cls, v: str) -> str:
        valid = {t.value for t in SubscriptionTier}
        if v not in valid:
            raise ValueError(f"Invalid tier '{v}'. Must be one of: {', '.join(sorted(valid))}")
        return v


def require_superuser(current_user: User = Depends(get_current_user)) -> User:
    """
    Dependency to require superuser access.

    Args:
        current_user: Current authenticated user

    Returns:
        User object if superuser

    Raises:
        HTTPException: 403 if not a superuser
    """
    if not current_user.is_superuser:
        raise HTTPException(
            status_code=403,
            detail="Superuser access required"
        )
    return current_user


# ─── Tier Management (Superuser Only) ───


@prod_router.get("/orgs/{org_id}/limits")
async def get_org_limits(
    org_id: str,
    db: AsyncSession = Depends(get_db),
    _: User = Depends(require_superuser),
):
    """
    Returns an org's current tier + all quota/feature values.

    Superuser only. Reads tier from organizations table, then
    looks up quotas and features from the central TIER_QUOTAS/TIER_FEATURES config.
    """
    result = await db.execute(
        text("SELECT subscription_tier, name FROM organizations WHERE id = :org_id AND is_deleted = false"),
        {"org_id": org_id},
    )
    row = result.first()
    if not row:
        raise HTTPException(status_code=404, detail="Organization not found")

    tier_str = row.subscription_tier
    try:
        tier_enum = SubscriptionTier(tier_str)
    except ValueError:
        tier_enum = SubscriptionTier.FREE

    quotas = TIER_QUOTAS.get(tier_enum, TIER_QUOTAS[SubscriptionTier.FREE])
    features = TIER_FEATURES.get(tier_enum, TIER_FEATURES[SubscriptionTier.FREE])

    return {
        "org_id": org_id,
        "org_name": row.name,
        "tier": tier_str,
        "quotas": quotas,
        "features": features,
    }


@prod_router.patch("/orgs/{org_id}/tier")
async def change_org_tier(
    org_id: str,
    body: ChangeTierBody,
    db: AsyncSession = Depends(get_db),
    _: User = Depends(require_superuser),
):
    """
    Superuser-only tier override. Updates org tier + syncs quota limits + invalidates cache.

    Three-step atomic operation:
    1. UPDATE organizations.subscription_tier
    2. UPSERT usage_quotas with new tier limits (preserves current usage counters)
    3. Invalidate in-memory tier cache
    """
    from app.identity.billing.quotas.limits import get_quota_limits
    from app.identity.billing.dependencies import _tier_cache

    result = await db.execute(
        text("SELECT subscription_tier, name FROM organizations WHERE id = :org_id AND is_deleted = false"),
        {"org_id": org_id},
    )
    row = result.first()
    if not row:
        raise HTTPException(status_code=404, detail="Organization not found")

    old_tier = row.subscription_tier
    new_tier = body.tier

    if old_tier == new_tier:
        return {
            "org_id": org_id,
            "org_name": row.name,
            "old_tier": old_tier,
            "new_tier": new_tier,
            "changed": False,
        }

    # Step 1: Update org tier
    await db.execute(
        text("UPDATE organizations SET subscription_tier = :tier WHERE id = :org_id"),
        {"tier": new_tier, "org_id": org_id},
    )

    # Step 2: Upsert usage_quotas with new tier limits (preserve usage counters)
    tier_enum = SubscriptionTier(new_tier)
    quotas = get_quota_limits(tier_enum)
    await db.execute(
        text("""
            INSERT INTO usage_quotas (id, org_id, monthly_token_limit, tokens_used_this_period,
                max_documents, documents_count, storage_limit_bytes, storage_used_bytes,
                daily_query_limit, queries_today, max_members, members_count, features,
                period_start, period_end)
            VALUES (gen_random_uuid()::text, :org_id, :monthly_token_limit, 0,
                :max_documents, 0, :storage_limit_bytes, 0,
                :daily_query_limit, 0, :max_members, 1, '{}',
                now(), now() + interval '30 days')
            ON CONFLICT (org_id) DO UPDATE SET
                monthly_token_limit = :monthly_token_limit,
                max_documents = :max_documents,
                storage_limit_bytes = :storage_limit_bytes,
                daily_query_limit = :daily_query_limit,
                max_members = :max_members
        """),
        {
            "org_id": org_id,
            "monthly_token_limit": quotas["monthly_token_limit"],
            "max_documents": quotas["max_documents"],
            "storage_limit_bytes": quotas["storage_limit_bytes"],
            "daily_query_limit": quotas["daily_query_limit"],
            "max_members": quotas["max_members"],
        },
    )

    await db.commit()

    # Step 3: Invalidate in-memory tier cache so next request reads fresh
    _tier_cache.pop(org_id, None)

    logger.info(
        f"superuser_tier_change org_id={org_id} old_tier={old_tier} new_tier={new_tier} "
        f"quotas_synced=true cache_invalidated=true"
    )

    return {
        "org_id": org_id,
        "org_name": row.name,
        "old_tier": old_tier,
        "new_tier": new_tier,
        "changed": True,
        "quotas_synced": {
            "monthly_token_limit": quotas["monthly_token_limit"],
            "max_documents": quotas["max_documents"],
            "storage_limit_bytes": quotas["storage_limit_bytes"],
            "daily_query_limit": quotas["daily_query_limit"],
            "max_members": quotas["max_members"],
        },
    }



# ─── List All Organizations (Superuser Only) ───


class OrgListItem(PydanticBaseModel):
    """Organization list item for superuser admin."""
    id: str
    name: str
    slug: str
    subscription_tier: str
    member_count: int
    document_count: int
    storage_used_bytes: int
    created_at: str


class OrgListResponse(PydanticBaseModel):
    """Paginated response for superuser organization list."""
    items: list[OrgListItem]
    total: int
    page: int
    per_page: int
    pages: int


@prod_router.get("/orgs", response_model=OrgListResponse)
async def list_all_organizations(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_superuser),
    page: int = Query(default=1, ge=1),
    per_page: int = Query(default=20, ge=1, le=100),
    search: Optional[str] = Query(default=None),
):
    """
    List all organizations system-wide (superuser only).

    Returns paginated organization list with member counts, document counts,
    and storage usage. Supports name/slug search.

    Args:
        db: Async database session
        current_user: Authenticated superuser
        page: Page number (1-indexed)
        per_page: Items per page (max 100)
        search: Optional name/slug search filter

    Returns:
        OrgListResponse with paginated organization data
    """
    logger.info("admin_list_orgs", page=page, search=search, user_id=current_user.id)

    try:
        offset = (page - 1) * per_page

        # Build count query
        count_sql = "SELECT COUNT(*) FROM organizations WHERE is_deleted = false"
        count_params: dict = {}
        if search:
            count_sql += " AND (name ILIKE :search OR slug ILIKE :search)"
            count_params["search"] = f"%{search}%"

        count_result = await db.execute(text(count_sql), count_params)
        total = count_result.scalar() or 0

        # Build data query with member + document counts via LATERAL joins
        data_sql = """
            SELECT
                o.id, o.name, o.slug, o.subscription_tier, o.created_at,
                COALESCE(m.member_count, 0) as member_count,
                COALESCE(d.doc_count, 0) as document_count,
                COALESCE(d.storage_bytes, 0) as storage_used_bytes
            FROM organizations o
            LEFT JOIN LATERAL (
                SELECT COUNT(*) as member_count
                FROM memberships
                WHERE org_id = o.id
            ) m ON true
            LEFT JOIN LATERAL (
                SELECT
                    COUNT(*) as doc_count,
                    COALESCE(SUM(CAST(metadata_json->>'file_size' AS BIGINT)), 0) as storage_bytes
                FROM documents
                WHERE org_id = o.id AND is_deleted = false
            ) d ON true
            WHERE o.is_deleted = false
        """
        data_params: dict = {"limit": per_page, "offset": offset}
        if search:
            data_sql += " AND (o.name ILIKE :search OR o.slug ILIKE :search)"
            data_params["search"] = f"%{search}%"

        data_sql += " ORDER BY o.created_at DESC LIMIT :limit OFFSET :offset"

        result = await db.execute(text(data_sql), data_params)
        rows = result.fetchall()

        items = [
            OrgListItem(
                id=row[0],
                name=row[1],
                slug=row[2],
                subscription_tier=row[3],
                member_count=row[5],
                document_count=row[6],
                storage_used_bytes=row[7],
                created_at=row[4].isoformat() if row[4] else "",
            )
            for row in rows
        ]

        pages = max(1, (total + per_page - 1) // per_page)

        return OrgListResponse(
            items=items,
            total=total,
            page=page,
            per_page=per_page,
            pages=pages,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"admin_list_orgs_failed error={e}")
        raise HTTPException(status_code=500, detail="Failed to list organizations")


@prod_router.get("/metrics/overview")
async def get_metrics_overview(
    period: int = Query(7, ge=1, le=90, description="Number of days to include in metrics"),
    db: AsyncSession = Depends(get_db),
    _: User = Depends(require_superuser),
):
    """
    Get comprehensive system metrics overview for admin dashboard.

    Returns:
        Comprehensive metrics including tokens, costs, APIs, performance, reliability, and resources
    """
    try:
        end_date = datetime.utcnow()
        start_date = end_date - timedelta(days=period)
        today_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
        month_start = datetime.utcnow().replace(day=1, hour=0, minute=0, second=0, microsecond=0)

        async with async_engine.connect() as conn:
            # === TOKEN METRICS ===
            # Total tokens used (all time)
            total_tokens_result = await conn.execute(
                text("SELECT COALESCE(SUM(tokens_used), 0) FROM usage_events")
            )
            total_tokens = total_tokens_result.scalar() or 0

            # Tokens today
            tokens_today_result = await conn.execute(
                text("""
                    SELECT COALESCE(SUM(tokens_used), 0)
                    FROM usage_events
                    WHERE created_at >= :today
                """),
                {"today": today_start}
            )
            tokens_today = tokens_today_result.scalar() or 0

            # Tokens this month
            tokens_month_result = await conn.execute(
                text("""
                    SELECT COALESCE(SUM(tokens_used), 0)
                    FROM usage_events
                    WHERE created_at >= :month_start
                """),
                {"month_start": month_start}
            )
            tokens_month = tokens_month_result.scalar() or 0

            # Tokens by feature (period)
            tokens_by_feature_result = await conn.execute(
                text("""
                    SELECT event_type, COALESCE(SUM(tokens_used), 0) as total
                    FROM usage_events
                    WHERE created_at >= :start_date
                    GROUP BY event_type
                    ORDER BY total DESC
                    LIMIT 10
                """),
                {"start_date": start_date}
            )
            tokens_by_feature = [
                {"name": row[0], "value": row[1]}
                for row in tokens_by_feature_result.fetchall()
            ]

            # Token trend (last N days)
            token_trend_result = await conn.execute(
                text("""
                    SELECT DATE(created_at) as date, COALESCE(SUM(tokens_used), 0) as tokens
                    FROM usage_events
                    WHERE created_at >= :start_date
                    GROUP BY DATE(created_at)
                    ORDER BY date ASC
                """),
                {"start_date": start_date}
            )
            token_trend = [
                {"date": row[0].isoformat(), "tokens": row[1]}
                for row in token_trend_result.fetchall()
            ]

            # === COST METRICS ===
            # Total cost (all time)
            total_cost_result = await conn.execute(
                text("SELECT COALESCE(SUM(estimated_cost_usd), 0) FROM usage_events")
            )
            total_cost = float(total_cost_result.scalar() or 0)

            # Cost by model (period)
            cost_by_model_result = await conn.execute(
                text("""
                    SELECT
                        metadata_json->>'model' as model,
                        COALESCE(SUM(tokens_used), 0) as tokens,
                        COALESCE(SUM(estimated_cost_usd), 0) as cost
                    FROM usage_events
                    WHERE created_at >= :start_date
                    AND metadata_json->>'model' IS NOT NULL
                    GROUP BY metadata_json->>'model'
                    ORDER BY cost DESC
                    LIMIT 10
                """),
                {"start_date": start_date}
            )
            cost_by_model = [
                {"name": row[0] or "unknown", "value": row[1], "cost": float(row[2])}
                for row in cost_by_model_result.fetchall()
            ]

            # Cost by feature (period)
            cost_by_feature_result = await conn.execute(
                text("""
                    SELECT event_type, COALESCE(SUM(estimated_cost_usd), 0) as cost
                    FROM usage_events
                    WHERE created_at >= :start_date
                    GROUP BY event_type
                    ORDER BY cost DESC
                    LIMIT 10
                """),
                {"start_date": start_date}
            )
            cost_by_feature = [
                {"name": row[0], "value": float(row[1])}
                for row in cost_by_feature_result.fetchall()
            ]

            # Cost trend (last N days)
            cost_trend_result = await conn.execute(
                text("""
                    SELECT DATE(created_at) as date, COALESCE(SUM(estimated_cost_usd), 0) as cost
                    FROM usage_events
                    WHERE created_at >= :start_date
                    GROUP BY DATE(created_at)
                    ORDER BY date ASC
                """),
                {"start_date": start_date}
            )
            cost_trend = [
                {"date": row[0].isoformat(), "cost": float(row[1])}
                for row in cost_trend_result.fetchall()
            ]

            # === API METRICS ===
            # Total API calls (period)
            total_calls_result = await conn.execute(
                text("""
                    SELECT COUNT(*)
                    FROM usage_events
                    WHERE created_at >= :start_date
                """),
                {"start_date": start_date}
            )
            total_calls = total_calls_result.scalar() or 0

            # Success rate (period) - assuming events logged are successful by default
            # In a real system, you'd have a status field
            success_rate = 98.5  # Placeholder - would calculate from actual status field

            # API calls by endpoint/event type (period)
            api_by_endpoint_result = await conn.execute(
                text("""
                    SELECT
                        event_type,
                        COUNT(*) as count,
                        COALESCE(AVG(duration_ms), 0) as avg_latency
                    FROM usage_events
                    WHERE created_at >= :start_date
                    GROUP BY event_type
                    ORDER BY count DESC
                    LIMIT 10
                """),
                {"start_date": start_date}
            )
            api_by_endpoint = [
                {"endpoint": row[0], "count": row[1], "avgLatency": float(row[2])}
                for row in api_by_endpoint_result.fetchall()
            ]

            # Calculate success rate from log_records (errors vs total events)
            error_count_result = await conn.execute(
                text("""
                    SELECT COUNT(*)
                    FROM log_records
                    WHERE logged_at >= :start_date
                    AND level IN ('error', 'critical')
                """),
                {"start_date": start_date}
            )
            error_count = error_count_result.scalar() or 0

            # Success rate calculation
            if total_calls > 0:
                success_rate = ((total_calls - error_count) / total_calls) * 100
            else:
                success_rate = 100.0

            # === PERFORMANCE METRICS ===
            # Latency statistics (period) - using duration_ms from usage_events
            latency_stats_result = await conn.execute(
                text("""
                    SELECT
                        COALESCE(AVG(duration_ms), 0) as avg_latency,
                        COALESCE(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY duration_ms), 0) as p50,
                        COALESCE(PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY duration_ms), 0) as p90,
                        COALESCE(PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY duration_ms), 0) as p99
                    FROM usage_events
                    WHERE created_at >= :start_date AND duration_ms > 0
                """),
                {"start_date": start_date}
            )
            latency_stats = latency_stats_result.fetchone()
            avg_latency = float(latency_stats[0] if latency_stats else 0)
            p50 = float(latency_stats[1] if latency_stats else 0)
            p90 = float(latency_stats[2] if latency_stats else 0)
            p99 = float(latency_stats[3] if latency_stats else 0)

            # Slowest endpoints (period)
            slowest_endpoints_result = await conn.execute(
                text("""
                    SELECT
                        event_type,
                        COALESCE(AVG(duration_ms), 0) as avg_latency,
                        COUNT(*) as count
                    FROM usage_events
                    WHERE created_at >= :start_date AND duration_ms > 0
                    GROUP BY event_type
                    ORDER BY avg_latency DESC
                    LIMIT 5
                """),
                {"start_date": start_date}
            )
            slowest_endpoints = [
                {"endpoint": row[0], "avgLatency": float(row[1]), "count": row[2]}
                for row in slowest_endpoints_result.fetchall()
            ]

            # Latency trend (last N days)
            latency_trend_result = await conn.execute(
                text("""
                    SELECT DATE(created_at) as date, COALESCE(AVG(duration_ms), 0) as latency
                    FROM usage_events
                    WHERE created_at >= :start_date AND duration_ms > 0
                    GROUP BY DATE(created_at)
                    ORDER BY date ASC
                """),
                {"start_date": start_date}
            )
            latency_trend = [
                {"date": row[0].isoformat(), "latency": float(row[1])}
                for row in latency_trend_result.fetchall()
            ]

            # === RELIABILITY METRICS ===
            # Error rate calculation from log_records
            total_logs_result = await conn.execute(
                text("""
                    SELECT COUNT(*)
                    FROM log_records
                    WHERE logged_at >= :start_date
                """),
                {"start_date": start_date}
            )
            total_logs = total_logs_result.scalar() or 0

            # Calculate error rate (errors / total events) * 100
            if total_calls > 0:
                error_rate = (error_count / total_calls) * 100
            else:
                error_rate = 0.0

            # Calculate uptime based on critical errors vs total time
            critical_errors_result = await conn.execute(
                text("""
                    SELECT COUNT(*)
                    FROM log_records
                    WHERE logged_at >= :start_date
                    AND level = 'critical'
                """),
                {"start_date": start_date}
            )
            critical_errors = critical_errors_result.scalar() or 0

            # Simplified uptime calculation: 100% - (critical_errors_rate)
            if total_logs > 0:
                uptime = max(0, 100 - ((critical_errors / total_logs) * 100))
            else:
                uptime = 100.0

            # Errors today
            errors_today_result = await conn.execute(
                text("""
                    SELECT COUNT(*)
                    FROM log_records
                    WHERE logged_at >= :today
                    AND level IN ('error', 'critical')
                """),
                {"today": today_start}
            )
            errors_today = errors_today_result.scalar() or 0

            # Errors this month
            errors_month_result = await conn.execute(
                text("""
                    SELECT COUNT(*)
                    FROM log_records
                    WHERE logged_at >= :month_start
                    AND level IN ('error', 'critical')
                """),
                {"month_start": month_start}
            )
            errors_month = errors_month_result.scalar() or 0

            # Recent errors from log_records
            recent_errors_result = await conn.execute(
                text("""
                    SELECT
                        logged_at,
                        message,
                        log_type,
                        metadata_json
                    FROM log_records
                    WHERE level IN ('error', 'critical')
                    ORDER BY logged_at DESC
                    LIMIT 10
                """)
            )
            recent_errors = [
                {
                    "timestamp": row[0].isoformat() if row[0] else None,
                    "endpoint": row[2] or "unknown",  # log_type
                    "error": row[1][:100] if row[1] else "No message",  # Truncate long messages
                    "status": row[3].get("status_code") if row[3] and isinstance(row[3], dict) else None
                }
                for row in recent_errors_result.fetchall()
            ]

            # === RESOURCE USAGE ===
            # Active users (users who logged in within last 30 days)
            active_users_result = await conn.execute(
                text("""
                    SELECT COUNT(DISTINCT id)
                    FROM users
                    WHERE last_login_at >= :thirty_days_ago
                    AND is_deleted = false
                    AND is_active = true
                """),
                {"thirty_days_ago": datetime.utcnow() - timedelta(days=30)}
            )
            active_users = active_users_result.scalar() or 0

            # Total organizations
            total_orgs_result = await conn.execute(
                text("SELECT COUNT(*) FROM organizations WHERE is_deleted = false")
            )
            total_orgs = total_orgs_result.scalar() or 0

            # Total documents
            total_docs_result = await conn.execute(
                text("SELECT COUNT(*) FROM documents WHERE is_deleted = false")
            )
            total_docs = total_docs_result.scalar() or 0

            # Storage used (sum of file sizes in bytes)
            storage_used_result = await conn.execute(
                text("""
                    SELECT COALESCE(SUM(
                        CAST(metadata_json->>'file_size' AS BIGINT)
                    ), 0)
                    FROM documents
                    WHERE is_deleted = false
                    AND metadata_json->>'file_size' IS NOT NULL
                """)
            )
            storage_used = storage_used_result.scalar() or 0

            # Storage limit (1 TB default)
            storage_limit = 1024 * 1024 * 1024 * 1024  # 1 TB in bytes

            # Database size
            db_size_result = await conn.execute(
                text("SELECT pg_database_size(current_database())")
            )
            db_size = db_size_result.scalar() or 0

        return {
            "tokens": {
                "total": total_tokens,
                "today": tokens_today,
                "thisMonth": tokens_month,
                "byFeature": tokens_by_feature,
                "trend": token_trend,
            },
            "costs": {
                "total": total_cost,
                "byModel": cost_by_model,
                "byFeature": cost_by_feature,
                "trend": cost_trend,
            },
            "apis": {
                "totalCalls": total_calls,
                "successRate": success_rate,
                "byEndpoint": api_by_endpoint,
            },
            "performance": {
                "avgLatency": avg_latency,
                "p50": p50,
                "p90": p90,
                "p99": p99,
                "slowestEndpoints": slowest_endpoints,
                "trend": latency_trend,
            },
            "reliability": {
                "uptime": uptime,
                "errorRate": error_rate,
                "errorsToday": errors_today,
                "errorsThisMonth": errors_month,
                "recentErrors": recent_errors,
            },
            "resources": {
                "activeUsers": active_users,
                "totalOrganizations": total_orgs,
                "totalDocuments": total_docs,
                "storageUsed": storage_used,
                "storageLimit": storage_limit,
                "databaseSize": db_size,
            },
        }

    except Exception as e:
        logger.error(f"Failed to fetch metrics overview: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Failed to fetch metrics"
        )


@prod_router.get("/metrics/ragas")
async def get_ragas_metrics(
    period: int = Query(7, ge=1, le=365, description="Number of days to look back for trends"),
    db: AsyncSession = Depends(get_db),
    _: User = Depends(require_superuser),
):
    """
    Get RAGAS evaluation metrics aggregated across all organizations.

    Returns:
        - current: Current period metrics
        - previous: Previous period metrics (for comparison)
        - lastEvaluationAt: Timestamp of most recent evaluation
        - trend: Daily trend data for the period
        - byOrganization: Breakdown by organization (top 20)
        - recentRuns: Last 10 evaluation runs across all orgs

    Requires superuser access.
    """
    try:
        from datetime import datetime

        # Use timezone-naive datetimes to match database column type
        end_date = datetime.utcnow()
        start_date = end_date - timedelta(days=period)
        prev_start_date = start_date - timedelta(days=period)

        async with async_engine.connect() as conn:
            # === CURRENT PERIOD AVERAGES ===
            current_result = await conn.execute(
                text("""
                    SELECT
                        AVG(avg_faithfulness) as faithfulness,
                        AVG(avg_answer_relevancy) as answer_relevancy,
                        AVG(avg_context_precision) as context_precision,
                        AVG(avg_context_recall) as context_recall,
                        COUNT(*) as total_evaluations
                    FROM evaluation_runs
                    WHERE status = 'completed'
                        AND completed_at >= :start_date
                        AND completed_at <= :end_date
                """),
                {"start_date": start_date, "end_date": end_date}
            )
            current_row = current_result.fetchone()

            # === PREVIOUS PERIOD AVERAGES (for comparison) ===
            previous_result = await conn.execute(
                text("""
                    SELECT
                        AVG(avg_faithfulness) as faithfulness,
                        AVG(avg_answer_relevancy) as answer_relevancy,
                        AVG(avg_context_precision) as context_precision,
                        AVG(avg_context_recall) as context_recall
                    FROM evaluation_runs
                    WHERE status = 'completed'
                        AND completed_at >= :prev_start_date
                        AND completed_at < :start_date
                """),
                {"prev_start_date": prev_start_date, "start_date": start_date}
            )
            previous_row = previous_result.fetchone()

            # === LAST EVALUATION TIMESTAMP ===
            last_eval_result = await conn.execute(
                text("""
                    SELECT MAX(completed_at) as last_evaluation_at
                    FROM evaluation_runs
                    WHERE status = 'completed'
                """)
            )
            last_eval_row = last_eval_result.fetchone()

            # === DAILY TREND DATA ===
            trend_result = await conn.execute(
                text("""
                    SELECT
                        DATE(completed_at) as date,
                        AVG(avg_faithfulness) as faithfulness,
                        AVG(avg_answer_relevancy) as answer_relevancy,
                        AVG(avg_context_precision) as context_precision,
                        AVG(avg_context_recall) as context_recall,
                        SUM(sample_size) as sample_size
                    FROM evaluation_runs
                    WHERE status = 'completed'
                        AND completed_at >= :start_date
                    GROUP BY DATE(completed_at)
                    ORDER BY date ASC
                """),
                {"start_date": start_date}
            )
            trend_data = [
                {
                    "date": row[0].isoformat() if row[0] else None,
                    "faithfulness": float(row[1]) if row[1] is not None else None,
                    "answerRelevancy": float(row[2]) if row[2] is not None else None,
                    "contextPrecision": float(row[3]) if row[3] is not None else None,
                    "contextRecall": float(row[4]) if row[4] is not None else None,
                    "sampleSize": int(row[5]) if row[5] is not None else 0,
                }
                for row in trend_result.fetchall()
            ]

            # === ORGANIZATION BREAKDOWN (top 20) ===
            org_result = await conn.execute(
                text("""
                    SELECT
                        er.organization_id as org_id,
                        o.name as org_name,
                        AVG(er.avg_faithfulness) as avg_faithfulness,
                        AVG(er.avg_answer_relevancy) as avg_answer_relevancy,
                        AVG(er.avg_context_precision) as avg_context_precision,
                        AVG(er.avg_context_recall) as avg_context_recall,
                        COUNT(*) as evaluation_count
                    FROM evaluation_runs er
                    LEFT JOIN organizations o ON er.organization_id = o.id
                    WHERE er.status = 'completed'
                        AND er.completed_at >= :start_date
                    GROUP BY er.organization_id, o.name
                    ORDER BY evaluation_count DESC
                    LIMIT 20
                """),
                {"start_date": start_date}
            )
            org_data = [
                {
                    "orgId": row[0],
                    "orgName": row[1] or "Unknown",
                    "avgFaithfulness": float(row[2]) if row[2] is not None else None,
                    "avgAnswerRelevancy": float(row[3]) if row[3] is not None else None,
                    "avgContextPrecision": float(row[4]) if row[4] is not None else None,
                    "avgContextRecall": float(row[5]) if row[5] is not None else None,
                    "evaluationCount": int(row[6]) if row[6] is not None else 0,
                }
                for row in org_result.fetchall()
            ]

            # === RECENT RUNS (last 10 across all orgs) ===
            recent_runs_result = await conn.execute(
                text("""
                    SELECT
                        id, organization_id, name, status,
                        avg_faithfulness, avg_answer_relevancy,
                        avg_context_precision, avg_context_recall,
                        sample_size, completed_at
                    FROM evaluation_runs
                    WHERE status = 'completed'
                    ORDER BY completed_at DESC
                    LIMIT 10
                """)
            )
            recent_runs = [
                {
                    "id": row[0],
                    "orgId": row[1],
                    "name": row[2],
                    "status": row[3],
                    "avgFaithfulness": float(row[4]) if row[4] is not None else None,
                    "avgAnswerRelevancy": float(row[5]) if row[5] is not None else None,
                    "avgContextPrecision": float(row[6]) if row[6] is not None else None,
                    "avgContextRecall": float(row[7]) if row[7] is not None else None,
                    "sampleSize": int(row[8]) if row[8] is not None else 0,
                    "completedAt": row[9].isoformat() if row[9] else None,
                }
                for row in recent_runs_result.fetchall()
            ]

            return {
                "current": {
                    "faithfulness": float(current_row[0]) if current_row[0] is not None else None,
                    "answerRelevancy": float(current_row[1]) if current_row[1] is not None else None,
                    "contextPrecision": float(current_row[2]) if current_row[2] is not None else None,
                    "contextRecall": float(current_row[3]) if current_row[3] is not None else None,
                    "totalEvaluations": int(current_row[4]) if current_row[4] is not None else 0,
                },
                "previous": {
                    "faithfulness": float(previous_row[0]) if previous_row[0] is not None else None,
                    "answerRelevancy": float(previous_row[1]) if previous_row[1] is not None else None,
                    "contextPrecision": float(previous_row[2]) if previous_row[2] is not None else None,
                    "contextRecall": float(previous_row[3]) if previous_row[3] is not None else None,
                } if previous_row and previous_row[0] is not None else None,
                "lastEvaluationAt": last_eval_row[0].isoformat() if last_eval_row and last_eval_row[0] else None,
                "trend": trend_data,
                "byOrganization": org_data,
                "recentRuns": recent_runs,
            }

    except Exception as e:
        logger.error(f"Failed to fetch RAGAS metrics: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Failed to fetch RAGAS metrics"
        )


@router.post("/create-research-tables")
async def create_research_tables(_: User = Depends(require_superuser)):
    """
    Create research module tables if they don't exist.

    Requires superuser access.
    """
    try:
        logger.info("Creating research module tables...")

        # Get only research tables from metadata
        research_tables = [
            table for table in BaseModel.metadata.tables.values()
            if table.name in ['research_sessions', 'research_messages', 'web_search_results', 'research_reports']
        ]

        logger.info(f"Found {len(research_tables)} research tables to create")

        async with async_engine.begin() as conn:
            # Create only research tables
            await conn.run_sync(
                lambda sync_conn: BaseModel.metadata.create_all(
                    sync_conn,
                    tables=research_tables,
                    checkfirst=True  # Only create if they don't exist
                )
            )

        logger.info("Research tables created successfully")

        return {
            "success": True,
            "message": "Research tables created successfully",
            "tables_created": [table.name for table in research_tables]
        }

    except Exception as e:
        logger.error(f"Failed to create research tables: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Failed to create research tables"
        )


@router.post("/recreate-research-tables")
async def recreate_research_tables(_: User = Depends(require_superuser)):
    """
    Drop and recreate research module tables with current schema.

    WARNING: This will delete all existing research data!
    Requires superuser access.
    """
    try:
        logger.info("Dropping and recreating research module tables...")

        # Get only research tables from metadata
        research_tables = [
            table for table in BaseModel.metadata.tables.values()
            if table.name in ['research_sessions', 'research_messages', 'web_search_results', 'research_reports']
        ]

        logger.info(f"Found {len(research_tables)} research tables to recreate")

        ALLOWED_TABLES = frozenset(['research_sessions', 'research_messages', 'web_search_results', 'research_reports'])

        async with async_engine.begin() as conn:
            for table in reversed(research_tables):
                table_name = table.name
                assert table_name in ALLOWED_TABLES, f"Unexpected table: {table_name}"
                try:
                    await conn.execute(
                        text(f"DROP TABLE IF EXISTS {table_name} CASCADE")
                    )
                    logger.info(f"Dropped table {table_name}")
                except Exception as e:
                    logger.warning(f"Error dropping {table_name}: {e}")

            logger.info("Dropped existing research tables")

            # Create tables with current schema
            await conn.run_sync(
                lambda sync_conn: BaseModel.metadata.create_all(
                    sync_conn,
                    tables=research_tables,
                    checkfirst=False  # Force creation
                )
            )
            logger.info("Created research tables with current schema")

        return {
            "success": True,
            "message": "Research tables recreated successfully",
            "tables_recreated": [table.name for table in research_tables]
        }

    except Exception as e:
        logger.error(f"Failed to recreate research tables: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Failed to recreate research tables"
        )


@prod_router.get("/health")
async def admin_health(_: User = Depends(require_superuser)):
    """Admin health check endpoint. Requires superuser access."""
    return {"status": "ok", "service": "admin"}


@router.get("/debug/chunks/{document_id}")
async def debug_chunks(document_id: str, _: User = Depends(require_superuser)):
    """Debug endpoint to check chunks in database."""
    from sqlalchemy import text, select
    from app.business.documents.models import DocumentChunk

    try:
        async with async_engine.connect() as conn:
            # Raw SQL count
            # Parameterized queries to prevent SQL injection (defense-in-depth)
            raw_count = await conn.execute(
                text("SELECT COUNT(*) FROM document_chunks WHERE document_id = :doc_id").bindparams(doc_id=document_id)
            )
            raw_total = raw_count.scalar()

            # Raw SQL select — parameterized
            raw_chunks = await conn.execute(
                text("SELECT id, chunk_index, LEFT(content, 50) as content_preview FROM document_chunks WHERE document_id = :doc_id LIMIT 5").bindparams(doc_id=document_id)
            )
            chunks_data = [{"id": row[0], "chunk_index": row[1], "preview": row[2]} for row in raw_chunks]

            return {
                "document_id": document_id,
                "raw_count": raw_total,
                "chunks": chunks_data
            }
    except Exception as e:
        logger.error(f"Debug chunks failed: {str(e)}", exc_info=True)
        return {"error": "Debug chunks failed"}


@router.get("/debug/storage/{org_id}")
async def debug_storage(org_id: str, _: User = Depends(require_superuser)):
    """Check files in R2/S3 storage for an organization."""
    from app.platform.storage import get_storage_backend

    try:
        storage = get_storage_backend()

        # List files for this org
        files = await storage.list(prefix=f"{org_id}/")

        return {
            "org_id": org_id,
            "backend": storage.__class__.__name__,
            "file_count": len(files),
            "files": [
                {
                    "path": f.path,
                    "size": f.size,
                    "created_at": f.created_at.isoformat() if f.created_at else None,
                }
                for f in files[:20]  # Limit to 20 files
            ]
        }
    except Exception as e:
        logger.error(f"Debug storage failed: {str(e)}", exc_info=True)
        return {"error": "Debug storage failed"}


@router.get("/debug/storage/file/{path:path}")
async def debug_storage_file(path: str, _: User = Depends(require_superuser)):
    """Check if a specific file exists in R2/S3."""
    from app.platform.storage import get_storage_backend

    try:
        storage = get_storage_backend()

        exists = await storage.exists(path)
        info = await storage.get_info(path) if exists else None

        return {
            "path": path,
            "exists": exists,
            "backend": storage.__class__.__name__,
            "info": {
                "size": info.size,
                "content_type": info.content_type,
                "created_at": info.created_at.isoformat() if info.created_at else None,
                "metadata": info.metadata,
            } if info else None
        }
    except Exception as e:
        logger.error(f"Debug storage file failed: {str(e)}", exc_info=True)
        return {"error": "Debug storage file failed"}


@router.get("/debug/qdrant/{org_id}")
async def debug_qdrant(org_id: str, limit: int = 10, _: User = Depends(require_superuser)):
    """Check vectors in Qdrant for an organization."""
    from app.platform.vector import get_vector_store

    try:
        vector_store = get_vector_store()

        # Scroll through vectors for this org
        # Note: Qdrant scroll API is different from search
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        # Get client and collection name
        client = await vector_store._get_client()
        collection = vector_store._collection

        # Scroll with filter
        # Note: LangChain stores metadata with 'metadata.' prefix
        result = await client.scroll(
            collection_name=collection,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="metadata.org_id",
                        match=MatchValue(value=org_id)
                    )
                ]
            ),
            limit=limit,
            with_payload=True,
            with_vectors=False,  # Don't return full vectors
        )

        points, next_page_offset = result

        return {
            "org_id": org_id,
            "collection": collection,
            "vector_count": len(points),
            "has_more": next_page_offset is not None,
            "vectors": [
                {
                    "id": str(point.id),
                    "payload": point.payload,
                }
                for point in points
            ]
        }
    except Exception as e:
        logger.error(f"Debug Qdrant failed: {str(e)}", exc_info=True)
        return {"error": "Debug Qdrant failed"}


@router.get("/debug/qdrant/config")
async def debug_qdrant_config(_: User = Depends(require_superuser)):
    """Check Qdrant configuration (without exposing secrets)."""
    from app.platform.config import get_settings

    settings = get_settings()

    return {
        "qdrant_url": settings.qdrant_url or "(not set)",
        "qdrant_api_key": f"{settings.qdrant_api_key[:8]}..." if settings.qdrant_api_key else "(not set)",
        "qdrant_collection": settings.qdrant_collection or "documents",
        "embedding_model": settings.openai_embedding_model,
        "embedding_dimension": settings.qdrant_vector_size,
        "url_configured": bool(settings.qdrant_url),
        "api_key_configured": bool(settings.qdrant_api_key),
    }


@router.post("/debug/qdrant/create-org-index")
async def create_org_id_index(_: User = Depends(require_superuser)):
    """
    Create metadata.org_id index on Qdrant collection (fixes filtering issue).

    LangChain's Qdrant integration stores metadata with 'metadata.' prefix,
    so we need to index 'metadata.org_id' not just 'org_id'.
    """
    from qdrant_client import AsyncQdrantClient
    from qdrant_client.models import PayloadSchemaType
    from app.platform.config import get_settings

    try:
        settings = get_settings()

        # Get Qdrant client directly
        client = AsyncQdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            timeout=30,
        )

        collection = settings.qdrant_collection or "documents"

        # Create index for metadata.org_id field (LangChain format)
        await client.create_payload_index(
            collection_name=collection,
            field_name="metadata.org_id",
            field_schema=PayloadSchemaType.KEYWORD,
        )

        logger.info(f"Created metadata.org_id index for collection {collection}")

        # Also create index for metadata.document_id for efficient filtering
        await client.create_payload_index(
            collection_name=collection,
            field_name="metadata.document_id",
            field_schema=PayloadSchemaType.KEYWORD,
        )

        logger.info(f"Created metadata.document_id index for collection {collection}")

        return {
            "success": True,
            "collection": collection,
            "message": "Successfully created metadata.org_id and metadata.document_id indexes",
            "indexes": ["metadata.org_id", "metadata.document_id"]
        }
    except Exception as e:
        logger.error(f"Failed to create indexes: {str(e)}", exc_info=True)
        return {
            "success": False,
            "error": "Failed to create indexes",
        }


@router.get("/debug/document/{document_id}")
async def debug_document(document_id: str, _: User = Depends(require_superuser)):
    """Check raw document data in database."""
    try:
        async with async_engine.connect() as conn:
            # Raw SQL to get document with all fields
            # Parameterized query to prevent SQL injection (defense-in-depth)
            result = await conn.execute(
                text("""
                    SELECT
                        id, org_id, created_by_id, title, filename,
                        storage_path, storage_provider, status, created_at
                    FROM documents
                    WHERE id = :doc_id
                    LIMIT 1
                """).bindparams(doc_id=document_id)
            )
            row = result.first()

            if not row:
                return {"error": "Document not found", "document_id": document_id}

            return {
                "document_id": row[0],
                "org_id": row[1],
                "created_by_id": row[2],
                "title": row[3],
                "filename": row[4],
                "storage_path": row[5],
                "storage_provider": row[6],
                "status": row[7],
                "created_at": str(row[8]),
            }
    except Exception as e:
        logger.error(f"Debug document failed: {str(e)}", exc_info=True)
        return {"error": "Debug document failed"}


@router.get("/debug/documents/list")
async def debug_documents_list(limit: int = 20, _: User = Depends(require_superuser)):
    """List all documents to check for null org_id or storage_path."""
    try:
        async with async_engine.connect() as conn:
            # Parameterized query to prevent SQL injection (defense-in-depth)
            result = await conn.execute(
                text("""
                    SELECT
                        id, org_id, storage_path, filename, status, created_at
                    FROM documents
                    ORDER BY created_at DESC
                    LIMIT :lim
                """).bindparams(lim=limit)
            )
            rows = result.fetchall()

            documents = []
            null_org_count = 0
            null_storage_count = 0

            for row in rows:
                doc = {
                    "id": row[0],
                    "org_id": row[1],
                    "storage_path": row[2],
                    "filename": row[3],
                    "status": row[4],
                    "created_at": str(row[5]),
                }
                documents.append(doc)
                if row[1] is None:
                    null_org_count += 1
                if row[2] is None:
                    null_storage_count += 1

            return {
                "total_checked": len(documents),
                "null_org_id_count": null_org_count,
                "null_storage_path_count": null_storage_count,
                "documents": documents,
            }
    except Exception as e:
        logger.error(f"Debug documents list failed: {str(e)}", exc_info=True)
        return {"error": "Debug documents list failed"}


@router.get("/debug/storage-config")
async def debug_storage_config(_: User = Depends(require_superuser)):
    """Check S3/R2 storage configuration (without exposing secrets)."""
    from app.platform.config import get_settings

    settings = get_settings()

    return {
        "storage_backend": "S3Storage",
        "s3_bucket": settings.s3_bucket or "(not set)",
        "s3_region": settings.s3_region,
        "s3_endpoint_url": settings.s3_endpoint_url or "(not set)",
        "s3_access_key": f"{settings.s3_access_key[:8]}..." if settings.s3_access_key else "(not set)",
        "s3_secret_key": f"{settings.s3_secret_key[:8]}..." if settings.s3_secret_key else "(not set)",
        "bucket_configured": bool(settings.s3_bucket),
        "credentials_configured": bool(settings.s3_access_key and settings.s3_secret_key),
    }


@router.post("/debug/test-r2-upload")
async def test_r2_upload(_: User = Depends(require_superuser)):
    """Test uploading a file to R2 to diagnose storage issues."""
    from app.platform.storage import get_storage_backend
    import io
    from datetime import datetime

    try:
        storage = get_storage_backend()

        # Create test content
        test_content = b"Test file created at " + datetime.utcnow().isoformat().encode()
        test_path = f"debug-test/{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}.txt"

        logger.info(f"Testing R2 upload to path: {test_path}")

        # Try to save
        result = await storage.save_bytes(
            path=test_path,
            content=test_content,
            content_type="text/plain",
            metadata={"test": "true", "timestamp": datetime.utcnow().isoformat()}
        )

        logger.info(f"R2 upload successful: {result}")

        # Try to read it back
        exists = await storage.exists(test_path)

        return {
            "success": True,
            "backend": storage.__class__.__name__,
            "test_path": test_path,
            "file_size": result.size,
            "exists": exists,
            "result": {
                "path": result.path,
                "size": result.size,
                "content_type": result.content_type,
                "created_at": result.created_at.isoformat() if result.created_at else None,
            }
        }
    except Exception as e:
        logger.error(f"R2 upload test failed: {str(e)}", exc_info=True)
        return {
            "success": False,
            "error": "R2 upload test failed",
        }


@router.post("/migrate/clause-templates-global")
async def migrate_clause_templates_global(_: User = Depends(require_superuser)):
    """
    Make clause_templates.org_id nullable for global system templates.
    
    This migration allows creating templates without an org_id,
    making them accessible to all organizations.
    
    Requires superuser access.
    """
    try:
        async with async_engine.begin() as conn:
            # Make org_id nullable
            await conn.execute(
                text("""
                    ALTER TABLE clause_templates 
                    ALTER COLUMN org_id DROP NOT NULL
                """)
            )
            logger.info("Made clause_templates.org_id nullable")

            # Drop the org-specific composite indexes if they exist
            try:
                await conn.execute(
                    text("DROP INDEX IF EXISTS idx_clause_templates_org_category")
                )
                await conn.execute(
                    text("DROP INDEX IF EXISTS idx_clause_templates_org_industry")
                )
                logger.info("Dropped old org-specific indexes")
            except Exception as e:
                logger.warning(f"Could not drop old indexes: {e}")

            # Create new indexes (without org_id requirement)
            try:
                await conn.execute(
                    text("CREATE INDEX IF NOT EXISTS idx_clause_templates_category ON clause_templates (category)")
                )
                await conn.execute(
                    text("CREATE INDEX IF NOT EXISTS idx_clause_templates_industry ON clause_templates (industry)")
                )
                await conn.execute(
                    text("CREATE INDEX IF NOT EXISTS idx_clause_templates_system ON clause_templates (is_system_template)")
                )
                logger.info("Created new global-friendly indexes")
            except Exception as e:
                logger.warning(f"Could not create new indexes: {e}")

        return {
            "success": True,
            "message": "Successfully made clause_templates.org_id nullable for global templates",
            "changes": [
                "ALTER TABLE clause_templates ALTER COLUMN org_id DROP NOT NULL",
                "Created idx_clause_templates_category",
                "Created idx_clause_templates_industry",
                "Created idx_clause_templates_system",
            ]
        }
    except Exception as e:
        logger.error(f"Migration failed: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Migration failed"
        )


@router.get("/debug/clause-templates")
async def debug_clause_templates(_: User = Depends(require_superuser)):
    """Debug endpoint to check clause_templates table directly."""
    try:
        async with async_engine.connect() as conn:
            # Count total templates
            total_result = await conn.execute(
                text("SELECT COUNT(*) FROM clause_templates")
            )
            total = total_result.scalar() or 0

            # Count global templates (org_id IS NULL)
            global_result = await conn.execute(
                text("SELECT COUNT(*) FROM clause_templates WHERE org_id IS NULL")
            )
            global_count = global_result.scalar() or 0

            # Count org-specific templates
            org_specific = total - global_count

            # Sample templates (first 5)
            sample_result = await conn.execute(
                text("""
                    SELECT id, name, org_id, industry, is_system_template 
                    FROM clause_templates 
                    ORDER BY created_at DESC 
                    LIMIT 10
                """)
            )
            samples = [
                {
                    "id": row[0],
                    "name": row[1],
                    "org_id": row[2],
                    "industry": row[3],
                    "is_system_template": row[4],
                }
                for row in sample_result.fetchall()
            ]

            return {
                "total_templates": total,
                "global_templates": global_count,
                "org_specific_templates": org_specific,
                "samples": samples,
            }
    except Exception as e:
        logger.error(f"Debug clause templates failed: {str(e)}", exc_info=True)
        return {"error": "Debug clause templates failed"}

