"""
FastAPI router for the audit module.

Defines all audit-related API endpoints.
"""

from typing import Optional, NoReturn
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status, Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database import get_db
from app.platform.utils import PaginationParams, PaginatedResponse
from app.platform.exceptions import NotFoundError
from app.identity.auth.dependencies import get_current_user, CurrentUser
from app.security.audit.schemas import (
    AuditLogResponse,
    AuditLogListResponse,
    AuditLogFilters,
    AuditLogStats,
    AuditLogExport,
    ExportFormat,
)
from app.security.audit.service import AuditService
from app.security.audit.repository import AuditLogRepository


router = APIRouter(prefix="/api/v1", tags=["audit"])


# ============== Dependency Injection ==============


async def get_audit_service(db: AsyncSession = Depends(get_db)) -> AuditService:
    """Create audit service with async database session."""
    return AuditService(audit_repo=AuditLogRepository(db))


def _verify_org_access(current_user, path_org_id: str) -> str:
    """Verify the authenticated user belongs to the requested org. Returns org_id."""
    if current_user.org_id != path_org_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied to this organization",
        )
    return path_org_id


def handle_service_exception(e: Exception) -> NoReturn:
    """Convert service exceptions to HTTP exceptions."""
    if isinstance(e, NotFoundError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )
    else:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        )


# ============== Audit Log Endpoints ==============


@router.get(
    "/organizations/{org_id}/audit-logs",
    response_model=PaginatedResponse,
    summary="List audit logs",
    description="List audit logs for an organization with filtering options.",
)
async def list_audit_logs(
    org_id: str,
    current_user: CurrentUser,
    page: int = Query(default=1, ge=1),
    per_page: int = Query(default=50, ge=1, le=100),
    user_id_filter: Optional[str] = Query(
        default=None, alias="user_id", description="Filter by user ID"
    ),
    action: Optional[str] = Query(
        default=None, description="Filter by action (supports prefix with *)"
    ),
    resource_type: Optional[str] = Query(default=None, description="Filter by resource type"),
    resource_id: Optional[str] = Query(default=None, description="Filter by resource ID"),
    start_date: Optional[datetime] = Query(default=None, description="Filter after this date"),
    end_date: Optional[datetime] = Query(default=None, description="Filter before this date"),
    ip_address: Optional[str] = Query(default=None, description="Filter by IP address"),
    request_id: Optional[str] = Query(default=None, description="Filter by request ID"),
    service: AuditService = Depends(get_audit_service),
) -> PaginatedResponse:
    """List audit logs with filters and pagination."""
    _verify_org_access(current_user, org_id)
    try:
        # Build filters
        filters = AuditLogFilters(
            user_id=user_id_filter,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            start_date=start_date,
            end_date=end_date,
            ip_address=ip_address,
            request_id=request_id,
        )

        logs, total = await service.get_logs(org_id, filters, page, per_page)

        pagination = PaginationParams(page=page, per_page=per_page)

        return PaginatedResponse.create(
            items=[AuditLogListResponse.model_validate(log) for log in logs],
            total=total,
            pagination=pagination,
        )
    except Exception as e:
        handle_service_exception(e)


@router.get(
    "/organizations/{org_id}/audit-logs/stats",
    response_model=AuditLogStats,
    summary="Get audit log statistics",
    description="Get aggregated statistics for audit logs.",
)
async def get_audit_stats(
    org_id: str,
    current_user: CurrentUser,
    user_id_filter: Optional[str] = Query(default=None, alias="user_id"),
    action: Optional[str] = Query(default=None),
    resource_type: Optional[str] = Query(default=None),
    start_date: Optional[datetime] = Query(default=None),
    end_date: Optional[datetime] = Query(default=None),
    service: AuditService = Depends(get_audit_service),
) -> AuditLogStats:
    """Get aggregated statistics for audit logs."""
    _verify_org_access(current_user, org_id)
    try:
        filters = AuditLogFilters(
            user_id=user_id_filter,
            action=action,
            resource_type=resource_type,
            start_date=start_date,
            end_date=end_date,
        )

        return await service.get_stats(org_id, filters)
    except Exception as e:
        handle_service_exception(e)


@router.get(
    "/organizations/{org_id}/audit-logs/export",
    summary="Export audit logs",
    description="Export audit logs in CSV or JSON format.",
)
async def export_audit_logs(
    org_id: str,
    current_user: CurrentUser,
    format: ExportFormat = Query(default=ExportFormat.CSV, description="Export format"),
    include_sensitive: bool = Query(
        default=False, description="Include old/new values"
    ),
    user_id_filter: Optional[str] = Query(default=None, alias="user_id"),
    action: Optional[str] = Query(default=None),
    resource_type: Optional[str] = Query(default=None),
    start_date: Optional[datetime] = Query(default=None),
    end_date: Optional[datetime] = Query(default=None),
    service: AuditService = Depends(get_audit_service),
) -> Response:
    """Export audit logs."""
    _verify_org_access(current_user, org_id)
    try:
        filters = AuditLogFilters(
            user_id=user_id_filter,
            action=action,
            resource_type=resource_type,
            start_date=start_date,
            end_date=end_date,
        )

        data = await service.export_logs(
            org_id=org_id,
            filters=filters,
            format=format,
            include_sensitive=include_sensitive,
            requested_by=current_user.id,
        )

        # Set content type and filename based on format
        if format == ExportFormat.CSV:
            content_type = "text/csv"
            filename = f"audit_logs_{org_id}.csv"
        else:
            content_type = "application/json"
            filename = f"audit_logs_{org_id}.json"

        return Response(
            content=data,
            media_type=content_type,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
            },
        )
    except Exception as e:
        handle_service_exception(e)


@router.get(
    "/organizations/{org_id}/audit-logs/{log_id}",
    response_model=AuditLogResponse,
    summary="Get audit log details",
    description="Get detailed information about a specific audit log entry.",
)
async def get_audit_log(
    org_id: str,
    log_id: str,
    current_user: CurrentUser,
    service: AuditService = Depends(get_audit_service),
) -> AuditLogResponse:
    """Get audit log details."""
    _verify_org_access(current_user, org_id)
    try:
        log = await service.get_log(log_id, org_id)
        return AuditLogResponse.model_validate(log)
    except Exception as e:
        handle_service_exception(e)
