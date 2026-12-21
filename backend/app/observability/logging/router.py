"""
REST API router for the logging module.

Provides endpoints for:
- GET /logs/ - List logs with filters
- GET /logs/summary - Get log summary for dashboard
- POST /logs/client - Receive frontend logs
"""

from datetime import datetime, timedelta
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket
from fastapi.responses import Response

from app.platform.logging import get_logger

logger = get_logger(__name__)

from app.identity.auth.dependencies import get_current_user
from app.identity.users.models import User
from app.platform.database.connection import get_db
from app.observability.logging.service import LogTrackingService
from app.observability.logging.retention import get_retention_service, LogRetentionPolicy
from app.observability.logging.export import get_log_exporter, ExportFormat
from app.observability.logging.streaming import handle_log_stream, get_stream_manager
from app.observability.logging.models import LogSource, LogLevel
from app.observability.logging.schemas import (
    ClientLogReport,
    LogListResponse,
    LogRecordResponse,
    LogSummaryResponse,
)

# Optional Celery tasks (only available if Celery is installed)
try:
    from app.observability.logging.tasks import cleanup_old_logs_task, get_log_statistics_task
    CELERY_AVAILABLE = True
except ImportError:
    CELERY_AVAILABLE = False
    cleanup_old_logs_task = None
    get_log_statistics_task = None

router = APIRouter(prefix="/logs", tags=["logs"])


async def get_log_service(session=Depends(get_db)) -> LogTrackingService:
    """Dependency to get log tracking service."""
    return LogTrackingService(session)


@router.get("", response_model=LogListResponse)
async def list_logs(
    source: Optional[str] = Query(None, description="Filter by source: backend, database, frontend"),
    level: Optional[str] = Query(None, description="Filter by level: debug, info, warning, error"),
    log_type: Optional[str] = Query(None, description="Filter by log type"),
    period_hours: int = Query(24, ge=1, le=720, description="Time period in hours"),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    org_id: Optional[str] = Query(None, description="Org ID (superuser only)"),
    current_user: User = Depends(get_current_user),
    service: LogTrackingService = Depends(get_log_service),
):
    """
    List logs with optional filters.

    Superusers can view all orgs. Regular users see their org's logs only.
    """
    # Access control
    if org_id and not current_user.is_superuser:
        raise HTTPException(403, "Only superusers can view other organizations' logs")

    target_org = org_id if current_user.is_superuser and org_id else current_user.org_id

    # Only superusers can leave org_id empty (view all)
    if not target_org and not current_user.is_superuser:
        target_org = current_user.org_id

    start_time = datetime.utcnow() - timedelta(hours=period_hours)
    offset = (page - 1) * page_size

    logs = await service.get_logs(
        org_id=target_org,
        source=source,
        level=level,
        log_type=log_type,
        start_time=start_time,
        limit=page_size,
        offset=offset,
    )

    total = await service.count_logs(
        org_id=target_org,
        source=source,
        level=level,
        start_time=start_time,
    )

    return LogListResponse(
        logs=[LogRecordResponse(**log) for log in logs],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/summary", response_model=LogSummaryResponse)
async def get_summary(
    period_hours: int = Query(24, ge=1, le=720, description="Time period in hours"),
    org_id: Optional[str] = Query(None, description="Org ID (superuser only)"),
    current_user: User = Depends(get_current_user),
    service: LogTrackingService = Depends(get_log_service),
):
    """
    Get log summary for dashboard.

    Returns counts by source, level, and log type.
    """
    # Access control
    if org_id and not current_user.is_superuser:
        raise HTTPException(403, "Only superusers can view other organizations' logs")

    target_org = org_id if current_user.is_superuser and org_id else None
    if not current_user.is_superuser:
        target_org = current_user.org_id

    summary = await service.get_summary(org_id=target_org, period_hours=period_hours)
    return LogSummaryResponse(**summary)


@router.post("/client")
async def receive_client_log(
    log: ClientLogReport,
    current_user: User = Depends(get_current_user),
    service: LogTrackingService = Depends(get_log_service),
):
    """
    Receive logs from frontend clients.

    This endpoint accepts logs sent by the frontend logger service.
    Requires JWT authentication to prevent log injection attacks.
    """
    await service.track_frontend_log(
        level=log.level,
        message=log.message,
        log_type=log.log_type,
        stack_trace=log.stack,
        url=log.url,
        user_agent=log.user_agent,
        org_id=str(current_user.current_org_id) if current_user.current_org_id else None,
        user_id=str(current_user.id),
        metadata=log.metadata,
    )
    return {"status": "recorded"}


@router.post("/retention/cleanup")
async def cleanup_logs(
    dry_run: bool = Query(False, description="Preview what would be deleted"),
    current_user: User = Depends(get_current_user),
):
    """
    Manually trigger log cleanup based on retention policy.

    **Superuser only.**

    Default retention policy:
    - DEBUG: 7 days
    - INFO: 30 days
    - WARNING: 90 days
    - ERROR: 365 days
    - CRITICAL: never deleted

    Args:
        dry_run: If True, only report what would be deleted without actually deleting
    """
    if not current_user.is_superuser:
        raise HTTPException(403, "Only superusers can trigger log cleanup")

    retention_service = get_retention_service()
    deleted_counts = retention_service.cleanup_old_logs(dry_run=dry_run)

    return {
        "success": True,
        "dry_run": dry_run,
        "deleted_by_level": deleted_counts,
        "total_deleted": sum(deleted_counts.values()),
    }


@router.get("/retention/statistics")
async def get_log_statistics(
    current_user: User = Depends(get_current_user),
):
    """
    Get current log database statistics.

    **Superuser only.**

    Returns counts per log level and oldest record dates.
    Useful for monitoring database growth.
    """
    if not current_user.is_superuser:
        raise HTTPException(403, "Only superusers can view log statistics")

    retention_service = get_retention_service()
    stats = retention_service.get_log_statistics()

    return {
        "success": True,
        "statistics": stats,
    }


@router.post("/retention/cleanup-async")
async def cleanup_logs_async(
    dry_run: bool = Query(False, description="Preview what would be deleted"),
    current_user: User = Depends(get_current_user),
):
    """
    Trigger asynchronous log cleanup via Celery task.

    **Superuser only.**

    This queues a background task for log cleanup, useful for large databases.
    Check task status via the Celery monitoring tools.
    """
    if not current_user.is_superuser:
        raise HTTPException(403, "Only superusers can trigger log cleanup")

    if not CELERY_AVAILABLE:
        raise HTTPException(
            503,
            "Celery is not available. Use /retention/cleanup endpoint for synchronous cleanup instead."
        )

    # Queue the cleanup task
    task = cleanup_old_logs_task.delay(dry_run=dry_run)

    return {
        "success": True,
        "task_id": task.id,
        "status": "queued",
        "message": "Log cleanup task queued. Check Celery logs for progress.",
    }


@router.get("/retention/policy")
async def get_retention_policy(
    current_user: User = Depends(get_current_user),
):
    """
    Get the current log retention policy.

    **Superuser only.**

    Returns the retention period in days for each log level.
    """
    if not current_user.is_superuser:
        raise HTTPException(403, "Only superusers can view retention policy")

    retention_service = get_retention_service()
    policy = retention_service.policy

    return {
        "success": True,
        "policy": {
            "debug_days": policy.debug_days,
            "info_days": policy.info_days,
            "warning_days": policy.warning_days,
            "error_days": policy.error_days,
            "critical_days": policy.critical_days if policy.critical_days is not None else "never",
        },
    }


@router.get("/export")
async def export_logs(
    format: ExportFormat = Query("json", description="Export format: json or csv"),
    source: Optional[str] = Query(None, description="Filter by source: backend, database, frontend"),
    level: Optional[str] = Query(None, description="Filter by level: debug, info, warning, error"),
    log_type: Optional[str] = Query(None, description="Filter by log type"),
    period_hours: int = Query(24, ge=1, le=720, description="Time period in hours"),
    limit: int = Query(10000, ge=1, le=100000, description="Maximum records to export"),
    org_id: Optional[str] = Query(None, description="Org ID (superuser only)"),
    current_user: User = Depends(get_current_user),
    session=Depends(get_db),
):
    """
    Export logs to CSV or JSON format.

    **Superuser only.**

    Downloads a file containing logs matching the specified filters.
    Use for archival, analysis, or importing into external tools.

    Args:
        format: Export format (json or csv)
        source: Filter by source
        level: Filter by log level
        log_type: Filter by log type
        period_hours: Time period in hours
        limit: Maximum number of records (default 10000, max 100000)
        org_id: Organization ID (superuser only)
    """
    if not current_user.is_superuser:
        raise HTTPException(403, "Only superusers can export logs")

    # Parse enum values
    source_enum = None
    if source:
        try:
            source_enum = LogSource(source)
        except ValueError:
            raise HTTPException(400, f"Invalid source: {source}")

    level_enum = None
    if level:
        try:
            level_enum = LogLevel(level)
        except ValueError:
            raise HTTPException(400, f"Invalid level: {level}")

    # Calculate time range
    start_time = datetime.utcnow() - timedelta(hours=period_hours)
    end_time = datetime.utcnow()

    # Export logs
    exporter = get_log_exporter()
    content = exporter.export_logs(
        format=format,
        org_id=org_id,
        source=source_enum,
        level=level_enum,
        log_type=log_type,
        start_time=start_time,
        end_time=end_time,
        limit=limit,
        session=session,
    )

    # Determine media type and filename
    if format == "json":
        media_type = "application/json"
        extension = "json"
    else:
        media_type = "text/csv"
        extension = "csv"

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    filename = f"logs_export_{timestamp}.{extension}"

    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@router.get("/export/summary")
async def export_summary(
    format: ExportFormat = Query("json", description="Export format: json or csv"),
    period_hours: int = Query(24, ge=1, le=720, description="Time period in hours"),
    org_id: Optional[str] = Query(None, description="Org ID (superuser only)"),
    current_user: User = Depends(get_current_user),
    session=Depends(get_db),
):
    """
    Export log summary statistics.

    **Superuser only.**

    Downloads a summary report showing log counts by source, level, and type.
    Useful for quick analysis and reporting.

    Args:
        format: Export format (json or csv)
        period_hours: Time period in hours
        org_id: Organization ID (superuser only)
    """
    if not current_user.is_superuser:
        raise HTTPException(403, "Only superusers can export logs")

    # Export summary
    exporter = get_log_exporter()
    content = exporter.export_summary(
        org_id=org_id,
        period_hours=period_hours,
        format=format,
        session=session,
    )

    # Determine media type and filename
    if format == "json":
        media_type = "application/json"
        extension = "json"
    else:
        media_type = "text/csv"
        extension = "csv"

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    filename = f"logs_summary_{timestamp}.{extension}"

    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@router.websocket("/stream")
async def stream_logs(
    websocket: WebSocket,
    token: str = Query(..., description="Authentication token"),
    org_id: Optional[str] = Query(None, description="Filter by organization"),
    source: Optional[str] = Query(None, description="Filter by source: backend, database, frontend"),
    level: Optional[str] = Query(None, description="Filter by exact level"),
    log_type: Optional[str] = Query(None, description="Filter by log type"),
    min_level: Optional[str] = Query("debug", description="Minimum level: debug, info, warning, error, critical"),
):
    """
    WebSocket endpoint for real-time log streaming.

    **Superuser only.**

    Connect via WebSocket to receive logs as they arrive in real-time.
    Logs are filtered based on the query parameters.

    Example usage:
    ```javascript
    const ws = new WebSocket(
        'ws://localhost:8000/api/v1/logs/stream?token=YOUR_TOKEN&min_level=warning'
    );

    ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        if (data.type === 'log') {
            console.log('New log:', data.data);
        }
    };
    ```

    Args:
        token: JWT authentication token
        org_id: Filter by organization (superuser can view any org)
        source: Filter by source (backend, database, frontend)
        level: Filter by exact level
        log_type: Filter by log type
        min_level: Minimum log level (debug, info, warning, error, critical)
    """
    # Authenticate user (simple token check)
    # In production, you should verify the JWT token properly
    from app.identity.auth.jwt import decode_token
    from app.identity.users.repository import UserRepository
    from app.platform.database.connection import SessionLocal

    try:
        # Decode token
        payload = decode_token(token)
        user_id = payload.get("sub")

        if not user_id:
            await websocket.close(code=4001, reason="Invalid token")
            return

        # Check if user is superuser
        db = SessionLocal()
        try:
            user_repo = UserRepository(db)
            user = await user_repo.get_by_id(user_id)

            if not user or not user.is_superuser:
                await websocket.close(code=4003, reason="Superuser access required")
                return
        finally:
            db.close()

    except Exception as e:
        logger.warning("log_stream_auth_failed", error=str(e))
        await websocket.close(code=4001, reason="Authentication failed")
        return

    # Handle the stream
    await handle_log_stream(
        websocket=websocket,
        org_id=org_id,
        source=source,
        level=level,
        log_type=log_type,
        min_level=min_level,
    )


@router.get("/stream/connections")
async def get_stream_connections(
    current_user: User = Depends(get_current_user),
):
    """
    Get the number of active WebSocket connections.

    **Superuser only.**

    Useful for monitoring the log streaming system.
    """
    if not current_user.is_superuser:
        raise HTTPException(403, "Only superusers can view stream connections")

    manager = get_stream_manager()
    connection_count = manager.get_connection_count()

    return {
        "success": True,
        "active_connections": connection_count,
    }
