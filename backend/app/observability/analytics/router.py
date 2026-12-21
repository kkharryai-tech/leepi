"""
API router for analytics module.

Provides REST endpoints for:
- Usage statistics and trends
- Cost analysis and budgets
- Dashboard data
- Data export
- Event tracking
- Performance metrics
- Manual aggregation triggers
"""

from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Response, BackgroundTasks
from fastapi.responses import StreamingResponse
import io

import structlog
from app.platform.logging import get_logger

_analytics_logger = get_logger(__name__)
logger = structlog.get_logger(__name__)

from app.observability.analytics.schemas import (
    GranularityEnum,
    DashboardTypeEnum,
    ExportFormatEnum,
    ReportTypeEnum,
    TrackEventRequest,
    TrackEventBatchRequest,
    ExportRequest,
    MessageResponse,
)
from app.observability.analytics.service import AnalyticsService
from app.observability.analytics.collectors import UsageCollector, PerformanceCollector
from app.observability.analytics.dependencies import (
    get_analytics_service,
    get_usage_collector,
    get_performance_collector,
    get_current_user,
    CurrentUser,
)


router = APIRouter(tags=["analytics"])


# =============================================================================
# Usage Endpoints
# =============================================================================


@router.get("/usage/summary")
async def get_usage_summary(
    start_date: datetime = Query(..., description="Start date for the query"),
    end_date: datetime = Query(..., description="End date for the query"),
    service: AnalyticsService = Depends(get_analytics_service),
    current_user: CurrentUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Get usage summary for a time period.

    Returns aggregated usage statistics including total events,
    tokens used, storage consumed, and unique users.
    """
    if end_date <= start_date:
        raise HTTPException(
            status_code=422,
            detail="end_date must be after start_date",
        )

    try:
        result = await service.get_usage_summary(
            org_id=current_user.org_id,
            start=start_date,
            end=end_date,
        )
        # Transform to frontend-expected format
        return {
            "period": f"{start_date.date()} to {end_date.date()}",
            "total_queries": result.get("total_events", 0),
            "total_tokens": result.get("total_tokens", 0),
            "total_cost": result.get("total_cost", 0.0),
            "avg_latency_ms": 0,  # Would need to calculate from events
            "unique_sessions": result.get("unique_users", 0),
        }
    except Exception as e:
        logger.exception(f"analytics_error endpoint=get_usage_summary", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to retrieve usage summary")


@router.get("/usage/trend")
async def get_usage_trend(
    metric: str = Query(..., description="Metric to track (events, tokens, cost, users)"),
    period_days: int = Query(7, ge=1, le=365, description="Number of days"),
    granularity: str = Query("daily", description="Aggregation granularity"),
    service: AnalyticsService = Depends(get_analytics_service),
    current_user: CurrentUser = Depends(get_current_user),
) -> List[Dict[str, Any]]:
    """
    Get trend data for charts.

    Returns time-series data points for the specified metric.
    """
    try:
        return await service.get_trend_data(
            org_id=current_user.org_id,
            metric=metric,
            period_type=granularity,
            period_days=period_days,
        )
    except Exception as e:
        logger.exception(f"analytics_error endpoint=get_usage_trend", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to retrieve usage trend")


@router.get("/usage/top-users")
async def get_top_users(
    period_days: int = Query(7, ge=1, le=365, description="Number of days"),
    limit: int = Query(10, ge=1, le=100, description="Number of users to return"),
    service: AnalyticsService = Depends(get_analytics_service),
    current_user: CurrentUser = Depends(get_current_user),
) -> List[Dict[str, Any]]:
    """
    Get top users by token usage.

    Returns a list of users ranked by their usage metrics.
    """
    try:
        return await service.get_top_users(
            org_id=current_user.org_id,
            period_days=period_days,
            limit=limit,
        )
    except Exception as e:
        logger.exception(f"analytics_error endpoint=get_top_users", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to retrieve top users")


@router.get("/usage/daily")
async def get_daily_usage(
    period_days: int = Query(7, ge=1, le=365, description="Number of days"),
    service: AnalyticsService = Depends(get_analytics_service),
    current_user: CurrentUser = Depends(get_current_user),
) -> List[Dict[str, Any]]:
    """
    Get daily usage statistics for charting.

    Returns an array of daily usage data points.
    """
    try:
        return await service.get_daily_usage_stats(
            org_id=current_user.org_id,
            period_days=period_days,
        )
    except Exception as e:
        logger.exception(f"analytics_error endpoint=get_daily_usage", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to retrieve daily usage")


@router.get("/sessions/active")
async def get_active_sessions(
    limit: int = Query(10, ge=1, le=100, description="Number of sessions to return"),
    service: AnalyticsService = Depends(get_analytics_service),
    current_user: CurrentUser = Depends(get_current_user),
) -> List[Dict[str, Any]]:
    """
    Get active/recent chat sessions with statistics.

    Returns a list of sessions with query counts and last activity.
    """
    try:
        return await service.get_active_sessions_stats(
            org_id=current_user.org_id,
            limit=limit,
        )
    except Exception as e:
        logger.exception(f"analytics_error endpoint=get_active_sessions", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to retrieve active sessions")


@router.get("/documents/popular")
async def get_popular_documents(
    limit: int = Query(10, ge=1, le=100, description="Number of documents to return"),
    service: AnalyticsService = Depends(get_analytics_service),
    current_user: CurrentUser = Depends(get_current_user),
) -> List[Dict[str, Any]]:
    """
    Get most frequently queried documents.

    Returns documents ranked by query frequency.
    """
    try:
        return await service.get_popular_documents_stats(
            org_id=current_user.org_id,
            limit=limit,
        )
    except Exception as e:
        logger.exception(f"analytics_error endpoint=get_popular_documents", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to retrieve popular documents")


# =============================================================================
# Cost Endpoints
# =============================================================================


@router.get("/cost/summary")
async def get_cost_summary(
    start_date: datetime = Query(..., description="Start date for the query"),
    end_date: datetime = Query(..., description="End date for the query"),
    service: AnalyticsService = Depends(get_analytics_service),
    current_user: CurrentUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Get cost summary for a time period.

    Returns aggregated cost data including total cost, breakdown
    by category (LLM, embedding, storage), and cost by model.
    """
    if end_date <= start_date:
        raise HTTPException(
            status_code=422,
            detail="end_date must be after start_date",
        )

    try:
        result = await service.get_cost_summary(
            org_id=current_user.org_id,
            start=start_date,
            end=end_date,
        )
        # Transform to frontend-expected format
        total_cost = result.get("total_cost", 0.0)
        return {
            "period": f"{start_date.date()} to {end_date.date()}",
            "total_cost": total_cost,
            "total_tokens": 0,  # Would need to get from usage
            "total_queries": 0,  # Would need to get from usage
            "avg_cost_per_query": 0.0,  # Would calculate if queries > 0
            "breakdown": [
                {"category": "LLM", "cost": result.get("llm_cost", 0.0)},
                {"category": "Embedding", "cost": result.get("embedding_cost", 0.0)},
                {"category": "Storage", "cost": result.get("storage_cost", 0.0)},
            ],
        }
    except Exception as e:
        logger.exception(f"analytics_error endpoint=get_cost_summary", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to retrieve cost summary")


@router.get("/cost/budget")
async def check_budget(
    budget_usd: float = Query(..., gt=0, description="Budget amount in USD"),
    period_days: int = Query(30, ge=1, le=365, description="Period to check"),
    service: AnalyticsService = Depends(get_analytics_service),
    current_user: CurrentUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Check budget status for the organization.

    Returns current spend, budget amount, percentage used,
    and whether the budget has been exceeded.
    """
    try:
        return await service.check_budget(
            org_id=current_user.org_id,
            budget_usd=budget_usd,
            period_days=period_days,
        )
    except Exception as e:
        logger.exception(f"analytics_error endpoint=check_budget", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to check budget")


# =============================================================================
# Dashboard Endpoints
# =============================================================================


@router.get("/dashboard")
async def get_dashboard(
    dashboard_type: DashboardTypeEnum = Query(..., description="Type of dashboard"),
    period_days: int = Query(7, ge=1, le=365, description="Number of days"),
    refresh: bool = Query(False, description="Force refresh data"),
    service: AnalyticsService = Depends(get_analytics_service),
    current_user: CurrentUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Get dashboard data.

    Returns data for the specified dashboard type (overview, usage, cost).
    """
    try:
        return await service.get_dashboard_data(
            org_id=current_user.org_id,
            dashboard_type=dashboard_type.value,
            period_days=period_days,
            force_refresh=refresh,
        )
    except Exception as e:
        logger.exception(f"analytics_error endpoint=get_dashboard", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to retrieve dashboard data")


@router.post("/dashboard/invalidate")
async def invalidate_cache(
    background_tasks: BackgroundTasks,
    service: AnalyticsService = Depends(get_analytics_service),
    current_user: CurrentUser = Depends(get_current_user),
) -> MessageResponse:
    """
    Invalidate all cached dashboard data and trigger re-aggregation.

    Forces fresh data to be computed on the next dashboard request.
    """
    try:
        await service.invalidate_cache(org_id=current_user.org_id)
        
        # Trigger aggregation in background with error handling
        end_date = datetime.utcnow()

        # Capture values needed in background — the request-scoped service
        # holds a closed session after the response is sent, so the
        # background task must create its own session + service.
        bg_org_id = current_user.org_id

        async def _safe_aggregation():
            try:
                from app.platform.database.connection import get_async_db_context
                from app.observability.analytics.repository import (
                    UsageEventRepository,
                    UsageAggregateRepository,
                    CostBreakdownRepository,
                    UserEngagementRepository,
                    DashboardSnapshotRepository,
                )
                async with get_async_db_context() as bg_session:
                    bg_service = AnalyticsService(
                        event_repo=UsageEventRepository(bg_session),
                        aggregate_repo=UsageAggregateRepository(bg_session),
                        cost_repo=CostBreakdownRepository(bg_session),
                        engagement_repo=UserEngagementRepository(bg_session),
                        snapshot_repo=DashboardSnapshotRepository(bg_session),
                    )
                    await bg_service.run_aggregation_range(
                        org_id=bg_org_id,
                        period_type="daily",
                        start=end_date - timedelta(days=30),
                        end=end_date + timedelta(days=1),
                    )
            except Exception as agg_err:
                _analytics_logger.error(
                    f"background_aggregation_failed org_id={bg_org_id} error={agg_err}"
                )

        background_tasks.add_task(_safe_aggregation)
        
        return MessageResponse(message="Dashboard cache invalidated and aggregation triggered")
    except Exception as e:
        logger.exception(f"analytics_error endpoint=invalidate_cache", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to invalidate dashboard cache")


# =============================================================================
# Export Endpoints
# =============================================================================


@router.post("/export")
async def export_data(
    request: ExportRequest,
    service: AnalyticsService = Depends(get_analytics_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """
    Export analytics data.

    Supports CSV, JSON, and PDF formats for different report types.
    """
    if request.end_date <= request.start_date:
        raise HTTPException(
            status_code=422,
            detail="end_date must be after start_date",
        )

    try:
        # Map report type to export type
        export_type_map = {
            ReportTypeEnum.USAGE: "aggregates",
            ReportTypeEnum.COST: "costs",
            ReportTypeEnum.ENGAGEMENT: "events",
            ReportTypeEnum.SUMMARY: "aggregates",
        }
        export_type = export_type_map.get(request.report_type, "events")

        if request.format == ExportFormatEnum.PDF:
            # Use generate_report for PDF
            data = await service.generate_report(
                org_id=current_user.org_id,
                title=f"{request.report_type.value.title()} Report",
                start=request.start_date,
                end=request.end_date,
                include_costs=(request.report_type in [ReportTypeEnum.COST, ReportTypeEnum.SUMMARY]),
            )
            return Response(
                content=data,
                media_type="application/pdf",
                headers={
                    "Content-Disposition": f"attachment; filename=analytics_report.pdf"
                },
            )
        else:
            data = await service.export_data(
                org_id=current_user.org_id,
                export_type=export_type,
                format=request.format.value,
                start=request.start_date,
                end=request.end_date,
            )

            if request.format == ExportFormatEnum.CSV:
                return Response(
                    content=data if isinstance(data, str) else data.decode(),
                    media_type="text/csv",
                    headers={
                        "Content-Disposition": f"attachment; filename=analytics_export.csv"
                    },
                )
            else:  # JSON
                return Response(
                    content=data if isinstance(data, str) else data.decode(),
                    media_type="application/json",
                    headers={
                        "Content-Disposition": f"attachment; filename=analytics_export.json"
                    },
                )
    except Exception as e:
        logger.exception(f"analytics_error endpoint=export_data", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to export analytics data")


# =============================================================================
# Aggregation Endpoints
# =============================================================================


@router.post("/aggregation/run")
async def run_aggregation(
    period_type: GranularityEnum = Query(..., description="Period type (hourly, daily, weekly, monthly)"),
    target_date: datetime = Query(..., description="Target date for aggregation"),
    service: AnalyticsService = Depends(get_analytics_service),
    current_user: CurrentUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Manually trigger aggregation for a specific period.

    This is typically run by scheduled jobs but can be triggered
    manually for backfilling or corrections.
    """
    try:
        result = await service.run_aggregation(
            org_id=current_user.org_id,
            period_type=period_type,
            target_date=target_date,
        )
        return {
            "message": "Aggregation completed",
            "period_type": period_type,
            "target_date": target_date.isoformat(),
            "aggregate_id": getattr(result, "id", None),
        }
    except Exception as e:
        logger.exception(f"analytics_error endpoint=run_aggregation", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to run aggregation")


@router.post("/aggregation/run-range")
async def run_aggregation_range(
    period_type: GranularityEnum = Query(..., description="Period type"),
    start_date: datetime = Query(..., description="Start date"),
    end_date: datetime = Query(..., description="End date"),
    service: AnalyticsService = Depends(get_analytics_service),
    current_user: CurrentUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Run aggregation for a date range.

    Useful for backfilling historical data or reprocessing
    a range of periods.
    """
    try:
        results = await service.run_aggregation_range(
            org_id=current_user.org_id,
            period_type=period_type,
            start=start_date,
            end=end_date,
        )
        return {
            "message": "Range aggregation completed",
            "period_type": period_type,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "aggregates_created": len(results),
        }
    except Exception as e:
        logger.exception(f"analytics_error endpoint=run_aggregation_range", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to run range aggregation")


# =============================================================================
# Event Tracking Endpoints
# =============================================================================


@router.post("/events/track", status_code=201)
async def track_event(
    request: TrackEventRequest,
    collector: UsageCollector = Depends(get_usage_collector),
    current_user: CurrentUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Track a single usage event.

    Records the event for later aggregation and analysis.
    """
    try:
        event = await collector.track_event(
            org_id=current_user.org_id,
            user_id=current_user.user_id,
            event_type=request.event_type,
            resource_type=request.resource_type,
            resource_id=request.resource_id,
            tokens_used=request.tokens_used,
            storage_bytes=request.storage_bytes,
            duration_ms=request.duration_ms,
            metadata=request.metadata,
        )
        return {
            "message": "Event tracked successfully",
            "event_id": getattr(event, "id", None),
        }
    except Exception as e:
        logger.exception(f"analytics_error endpoint=track_event", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to track event")


@router.post("/events/track/batch", status_code=201)
async def track_batch_events(
    request: TrackEventBatchRequest,
    collector: UsageCollector = Depends(get_usage_collector),
    current_user: CurrentUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Track multiple usage events in batch.

    More efficient than individual tracking for high-volume scenarios.
    """
    try:
        events = await collector.track_batch(
            org_id=current_user.org_id,
            user_id=current_user.user_id,
            events=[
                {
                    "event_type": e.event_type,
                    "resource_type": e.resource_type,
                    "resource_id": e.resource_id,
                    "tokens_used": e.tokens_used,
                    "storage_bytes": e.storage_bytes,
                    "duration_ms": e.duration_ms,
                    "metadata": e.metadata,
                }
                for e in request.events
            ],
        )
        return {
            "message": f"Tracked {len(events)} events successfully",
            "event_count": len(events),
        }
    except Exception as e:
        logger.exception(f"analytics_error endpoint=track_batch_events", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to track batch events")


# =============================================================================
# Performance Endpoints
# =============================================================================


@router.get("/performance")
async def get_performance_stats(
    start_date: datetime = Query(..., description="Start date"),
    end_date: datetime = Query(..., description="End date"),
    collector: PerformanceCollector = Depends(get_performance_collector),
    current_user: CurrentUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Get performance statistics.

    Returns latency metrics for queries, searches, and
    document processing operations.
    """
    if end_date <= start_date:
        raise HTTPException(
            status_code=422,
            detail="end_date must be after start_date",
        )

    try:
        result = await collector.get_performance_summary(
            org_id=current_user.org_id,
            start=start_date,
            end=end_date,
        )
        # Transform to frontend-expected format (flat LatencyStats)
        query_latency = result.get("query_latency", {})
        return {
            "p50": query_latency.get("p50_latency_ms", 0),
            "p90": query_latency.get("p90_latency_ms", 0),
            "p95": query_latency.get("p95_latency_ms", 0),
            "p99": query_latency.get("p99_latency_ms", 0),
            "avg": query_latency.get("avg_latency_ms", 0),
            "min": query_latency.get("min_latency_ms", 0),
            "max": query_latency.get("max_latency_ms", 0),
            "sample_count": query_latency.get("count", 0),
        }
    except Exception as e:
        logger.exception(f"analytics_error endpoint=get_performance_stats", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to retrieve performance stats")
