"""
Service layer for the audit module.

Provides business logic for audit logging operations.
"""

from typing import Protocol, Optional, List, Dict, Any
from datetime import datetime
from uuid import uuid4
import csv
import json
import io

from app.platform.exceptions import NotFoundError, ValidationError
from app.platform.events.bus import publish_event
from app.security.audit.models import AuditLog
from app.security.audit.schemas import (
    AuditLogFilters,
    AuditLogStats,
    AuditLogCreate,
    ExportFormat,
    AuditContext,
)
from app.security.audit.repository import IAuditLogRepository, AuditLogRepository
from app.security.audit.events import AuditLogCreated, AuditExportRequested


class IAuditService(Protocol):
    """Protocol defining the audit service interface."""

    async def log(
        self,
        org_id: str,
        user_id: Optional[str],
        action: str,
        resource_type: str,
        resource_id: Optional[str] = None,
        old_values: Optional[Dict[str, Any]] = None,
        new_values: Optional[Dict[str, Any]] = None,
        extra_data: Optional[Dict[str, Any]] = None,
        context: Optional[AuditContext] = None,
    ) -> AuditLog:
        """Create a new audit log entry."""
        ...

    async def get_logs(
        self,
        org_id: str,
        filters: Optional[AuditLogFilters] = None,
        page: int = 1,
        per_page: int = 50,
    ) -> tuple[List[AuditLog], int]:
        """Get audit logs with filters and pagination."""
        ...

    async def get_log(self, log_id: str, org_id: str) -> AuditLog:
        """Get a specific audit log by ID."""
        ...

    async def export_logs(
        self,
        org_id: str,
        filters: Optional[AuditLogFilters] = None,
        format: ExportFormat = ExportFormat.CSV,
        include_sensitive: bool = False,
    ) -> bytes:
        """Export audit logs in specified format."""
        ...

    async def get_stats(
        self,
        org_id: str,
        filters: Optional[AuditLogFilters] = None,
    ) -> AuditLogStats:
        """Get aggregated statistics for audit logs."""
        ...


class AuditService:
    """Service for audit logging operations."""

    def __init__(
        self,
        audit_repo: IAuditLogRepository,
        event_bus: Optional[Any] = None,
    ):
        self.audit_repo = audit_repo
        self.event_bus = event_bus

    def _publish_event(self, event: Any) -> None:
        """Publish an event to the event bus."""
        if self.event_bus:
            self.event_bus.publish(event)
        else:
            publish_event(event)

    async def log(
        self,
        org_id: str,
        user_id: Optional[str],
        action: str,
        resource_type: str,
        resource_id: Optional[str] = None,
        old_values: Optional[Dict[str, Any]] = None,
        new_values: Optional[Dict[str, Any]] = None,
        extra_data: Optional[Dict[str, Any]] = None,
        context: Optional[AuditContext] = None,
    ) -> AuditLog:
        """
        Create a new audit log entry.

        Args:
            org_id: Organization context
            user_id: User who performed the action (None for system actions)
            action: Action performed (e.g., "document.created")
            resource_type: Type of resource (e.g., "document")
            resource_id: ID of the affected resource
            old_values: State before the action (for updates)
            new_values: State after the action
            extra_data: Additional context
            context: Request context (IP, user agent, etc.)

        Returns:
            Created audit log entry
        """
        # Extract context values
        ip_address = None
        user_agent = None
        request_id = None
        endpoint = None
        method = None

        if context:
            ip_address = context.ip_address
            user_agent = context.user_agent
            request_id = context.request_id
            endpoint = context.endpoint
            method = context.method

        # Create audit log
        audit_log = AuditLog(
            id=str(uuid4()),
            org_id=org_id,
            user_id=user_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            old_values=old_values,
            new_values=new_values,
            ip_address=ip_address,
            user_agent=user_agent,
            request_id=request_id,
            endpoint=endpoint,
            method=method,
            extra_data=extra_data,
        )

        audit_log = await self.audit_repo.create(audit_log)

        # Emit event (but not for every log to avoid infinite loops)
        # Only emit for significant actions
        if action not in ["audit.viewed", "audit.exported"]:
            self._publish_event(
                AuditLogCreated(
                    org_id=org_id,
                    user_id=user_id,
                    audit_log_id=audit_log.id,
                    action=action,
                    resource_type=resource_type,
                    resource_id=resource_id,
                    ip_address=ip_address,
                )
            )

        return audit_log

    async def get_logs(
        self,
        org_id: str,
        filters: Optional[AuditLogFilters] = None,
        page: int = 1,
        per_page: int = 50,
    ) -> tuple[List[AuditLog], int]:
        """
        Get audit logs with filters and pagination.

        Args:
            org_id: Organization to get logs for
            filters: Optional filters to apply
            page: Page number (1-indexed)
            per_page: Items per page

        Returns:
            Tuple of (logs, total_count)
        """
        return await self.audit_repo.list_logs(org_id, filters, page, per_page)

    async def get_log(self, log_id: str, org_id: str) -> AuditLog:
        """
        Get a specific audit log by ID.

        Args:
            log_id: Audit log ID
            org_id: Organization context

        Returns:
            Audit log entry

        Raises:
            NotFoundError: If log not found
        """
        log = await self.audit_repo.get_by_id(log_id, org_id)

        if not log:
            raise NotFoundError("AuditLog", log_id)

        return log

    async def export_logs(
        self,
        org_id: str,
        filters: Optional[AuditLogFilters] = None,
        format: ExportFormat = ExportFormat.CSV,
        include_sensitive: bool = False,
        requested_by: Optional[str] = None,
    ) -> bytes:
        """
        Export audit logs in specified format.

        Args:
            org_id: Organization to export logs for
            filters: Optional filters to apply
            format: Export format (CSV or JSON)
            include_sensitive: Include old/new values
            requested_by: User requesting the export

        Returns:
            Exported data as bytes
        """
        # Get logs
        logs = await self.audit_repo.export_logs(org_id, filters)

        # Convert to bytes based on format
        if format == ExportFormat.CSV:
            data = self._export_csv(logs, include_sensitive)
        elif format == ExportFormat.JSON:
            data = self._export_json(logs, include_sensitive)
        else:
            raise ValidationError(f"Unsupported export format: {format}")

        # Emit event
        self._publish_event(
            AuditExportRequested(
                org_id=org_id,
                user_id=requested_by,
                export_format=format.value,
                filters_applied=filters.model_dump() if filters else {},
                total_records=len(logs),
                requested_by=requested_by,
            )
        )

        return data

    def _export_csv(
        self, logs: List[AuditLog], include_sensitive: bool
    ) -> bytes:
        """Export logs as CSV."""
        output = io.StringIO()

        # Define fields
        fields = [
            "id", "org_id", "user_id", "action", "resource_type",
            "resource_id", "ip_address", "request_id", "endpoint",
            "method", "status_code", "timestamp",
        ]

        if include_sensitive:
            fields.extend(["old_values", "new_values", "extra_data"])

        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()

        for log in logs:
            row = {
                "id": log.id,
                "org_id": log.org_id,
                "user_id": log.user_id or "",
                "action": log.action,
                "resource_type": log.resource_type,
                "resource_id": log.resource_id or "",
                "ip_address": log.ip_address or "",
                "request_id": log.request_id or "",
                "endpoint": log.endpoint or "",
                "method": log.method or "",
                "status_code": log.status_code or "",
                "timestamp": log.timestamp.isoformat() if log.timestamp else "",
            }

            if include_sensitive:
                row["old_values"] = json.dumps(log.old_values) if log.old_values else ""
                row["new_values"] = json.dumps(log.new_values) if log.new_values else ""
                row["extra_data"] = json.dumps(log.extra_data) if log.extra_data else ""

            writer.writerow(row)

        return output.getvalue().encode("utf-8")

    def _export_json(
        self, logs: List[AuditLog], include_sensitive: bool
    ) -> bytes:
        """Export logs as JSON."""
        result = []

        for log in logs:
            entry = {
                "id": log.id,
                "org_id": log.org_id,
                "user_id": log.user_id,
                "action": log.action,
                "resource_type": log.resource_type,
                "resource_id": log.resource_id,
                "ip_address": log.ip_address,
                "request_id": log.request_id,
                "endpoint": log.endpoint,
                "method": log.method,
                "status_code": log.status_code,
                "timestamp": log.timestamp.isoformat() if log.timestamp else None,
            }

            if include_sensitive:
                entry["old_values"] = log.old_values
                entry["new_values"] = log.new_values
                entry["extra_data"] = log.extra_data

            result.append(entry)

        return json.dumps(result, indent=2).encode("utf-8")

    async def get_stats(
        self,
        org_id: str,
        filters: Optional[AuditLogFilters] = None,
    ) -> AuditLogStats:
        """
        Get aggregated statistics for audit logs.

        Args:
            org_id: Organization to get stats for
            filters: Optional filters to apply

        Returns:
            Aggregated statistics
        """
        stats_data = await self.audit_repo.get_stats(org_id, filters)

        return AuditLogStats(
            total_logs=stats_data["total_logs"],
            logs_by_action=stats_data["logs_by_action"],
            logs_by_resource_type=stats_data["logs_by_resource_type"],
            logs_by_user=stats_data["logs_by_user"],
            logs_over_time=stats_data["logs_over_time"],
            date_range=stats_data["date_range"],
        )

    async def log_from_create(
        self,
        org_id: str,
        user_id: Optional[str],
        data: AuditLogCreate,
        context: Optional[AuditContext] = None,
    ) -> AuditLog:
        """
        Create audit log from AuditLogCreate schema.

        Args:
            org_id: Organization context
            user_id: User performing the action
            data: Audit log data
            context: Request context

        Returns:
            Created audit log
        """
        return await self.log(
            org_id=org_id,
            user_id=user_id,
            action=data.action,
            resource_type=data.resource_type,
            resource_id=data.resource_id,
            old_values=data.old_values,
            new_values=data.new_values,
            extra_data=data.extra_data,
            context=context,
        )
