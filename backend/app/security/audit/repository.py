"""
Repository layer for the audit module.

Provides async data access operations for AuditLog model.

History:
    - Feb 2026: Migrated from sync .query() pattern to async select() pattern.
                Fixed type annotations (Session → AsyncSession).
                Added comprehensive logging for debugging.
"""

from typing import Optional, List, Tuple, Dict, Any
from datetime import datetime

from sqlalchemy import select, func, desc
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.logging import get_logger
from app.security.audit.models import AuditLog
from app.security.audit.schemas import AuditLogFilters


# =============================================================================
# Module Logger
# =============================================================================

logger = get_logger(__name__)


# =============================================================================
# Repository Protocol (Interface)
# =============================================================================

class IAuditLogRepository:
    """
    Protocol for audit log repository operations.
    
    All methods are async and use SQLAlchemy 2.0 select() syntax.
    """

    async def create(self, audit_log: AuditLog) -> AuditLog:
        """Create a new audit log entry."""
        ...

    async def get_by_id(self, log_id: str, org_id: str) -> Optional[AuditLog]:
        """Get audit log by ID within an organization."""
        ...

    async def list_logs(
        self,
        org_id: str,
        filters: Optional[AuditLogFilters] = None,
        page: int = 1,
        per_page: int = 50,
    ) -> Tuple[List[AuditLog], int]:
        """List audit logs with filters and pagination."""
        ...

    async def get_stats(
        self,
        org_id: str,
        filters: Optional[AuditLogFilters] = None,
    ) -> Dict[str, Any]:
        """Get aggregated statistics for audit logs."""
        ...

    async def export_logs(
        self,
        org_id: str,
        filters: Optional[AuditLogFilters] = None,
    ) -> List[AuditLog]:
        """Get all logs matching filters for export."""
        ...


# =============================================================================
# Repository Implementation
# =============================================================================

class AuditLogRepository:
    """
    Repository for AuditLog model operations.
    
    Uses async/await pattern with SQLAlchemy 2.0 select() syntax.
    All methods log operations for debugging and monitoring.
    
    Usage:
        repo = AuditLogRepository(async_session)
        log = await repo.get_by_id("log-123", "org-456")
    """

    def __init__(self, db: AsyncSession):
        """
        Initialize the repository with an async database session.
        
        Args:
            db: AsyncSession from FastAPI's get_db() dependency.
        """
        self.db = db
        self._logger = get_logger(__name__)

    async def create(self, audit_log: AuditLog) -> AuditLog:
        """
        Create a new audit log entry.
        
        Args:
            audit_log: The AuditLog entity to persist.
            
        Returns:
            The persisted AuditLog with generated ID.
            
        Side Effects:
            - Commits the transaction
            - Refreshes the entity to get DB-generated fields
        """
        self._logger.debug(
            "Creating audit log",
            action=audit_log.action,
            org_id=audit_log.org_id,
            user_id=audit_log.user_id,
        )
        
        self.db.add(audit_log)
        await self.db.commit()
        await self.db.refresh(audit_log)
        
        self._logger.info(
            "Created audit log",
            log_id=audit_log.id,
            action=audit_log.action,
        )
        return audit_log

    async def get_by_id(self, log_id: str, org_id: str) -> Optional[AuditLog]:
        """
        Get audit log by ID within an organization.
        
        Args:
            log_id: The unique identifier of the audit log.
            org_id: The organization ID for multi-tenant filtering.
            
        Returns:
            AuditLog if found, None otherwise.
        """
        self._logger.debug("Fetching audit log", log_id=log_id, org_id=org_id)
        
        stmt = (
            select(AuditLog)
            .where(AuditLog.id == log_id)
            .where(AuditLog.org_id == org_id)
        )
        result = await self.db.execute(stmt)
        log = result.scalar_one_or_none()
        
        if log:
            self._logger.debug("Found audit log", log_id=log_id)
        else:
            self._logger.debug("Audit log not found", log_id=log_id)
        
        return log

    def _build_base_query(self, org_id: str):
        """
        Build base query filtered by organization.
        
        Args:
            org_id: Organization ID for multi-tenant filtering.
            
        Returns:
            SQLAlchemy select statement.
        """
        return select(AuditLog).where(AuditLog.org_id == org_id)

    def _apply_filters(self, stmt, filters: AuditLogFilters):
        """
        Apply filters to a select statement.
        
        Args:
            stmt: The base select statement.
            filters: Filter criteria from the API.
            
        Returns:
            Modified select statement with filters applied.
        """
        if filters.user_id:
            stmt = stmt.where(AuditLog.user_id == filters.user_id)

        if filters.action:
            if filters.action.endswith("*"):
                # Prefix match for action wildcards
                prefix = filters.action[:-1]
                stmt = stmt.where(AuditLog.action.like(f"{prefix}%"))
            else:
                stmt = stmt.where(AuditLog.action == filters.action)

        if filters.resource_type:
            stmt = stmt.where(AuditLog.resource_type == filters.resource_type)

        if filters.resource_id:
            stmt = stmt.where(AuditLog.resource_id == filters.resource_id)

        if filters.start_date:
            stmt = stmt.where(AuditLog.timestamp >= filters.start_date)

        if filters.end_date:
            stmt = stmt.where(AuditLog.timestamp <= filters.end_date)

        if filters.ip_address:
            stmt = stmt.where(AuditLog.ip_address == filters.ip_address)

        if filters.request_id:
            stmt = stmt.where(AuditLog.request_id == filters.request_id)

        return stmt

    async def list_logs(
        self,
        org_id: str,
        filters: Optional[AuditLogFilters] = None,
        page: int = 1,
        per_page: int = 50,
    ) -> Tuple[List[AuditLog], int]:
        """
        List audit logs with filters and pagination.
        
        Args:
            org_id: Organization ID for multi-tenant filtering.
            filters: Optional filter criteria.
            page: Page number (1-indexed).
            per_page: Number of items per page.
            
        Returns:
            Tuple of (list of logs, total count).
        """
        self._logger.debug(
            "Listing audit logs",
            org_id=org_id,
            page=page,
            per_page=per_page,
        )
        
        # Build base query
        stmt = self._build_base_query(org_id)
        
        if filters:
            stmt = self._apply_filters(stmt, filters)

        # Get total count
        count_stmt = select(func.count()).select_from(stmt.subquery())
        count_result = await self.db.execute(count_stmt)
        total = count_result.scalar() or 0

        # Apply pagination and ordering
        offset = (page - 1) * per_page
        stmt = (
            stmt
            .order_by(desc(AuditLog.timestamp))
            .offset(offset)
            .limit(per_page)
        )
        
        result = await self.db.execute(stmt)
        logs = list(result.scalars().all())

        self._logger.debug(
            "Listed audit logs",
            count=len(logs),
            total=total,
        )
        
        return logs, total

    async def get_stats(
        self,
        org_id: str,
        filters: Optional[AuditLogFilters] = None,
    ) -> Dict[str, Any]:
        """
        Get aggregated statistics for audit logs.
        
        Args:
            org_id: Organization ID for multi-tenant filtering.
            filters: Optional filter criteria.
            
        Returns:
            Dictionary with statistics including counts by action,
            resource type, user, and date range.
        """
        self._logger.debug("Getting audit stats", org_id=org_id)
        
        # Build base query
        base_stmt = self._build_base_query(org_id)
        if filters:
            base_stmt = self._apply_filters(base_stmt, filters)

        # Total count
        count_stmt = select(func.count()).select_from(base_stmt.subquery())
        count_result = await self.db.execute(count_stmt)
        total = count_result.scalar() or 0

        # Count by action
        action_stmt = (
            select(AuditLog.action, func.count(AuditLog.id).label("count"))
            .where(AuditLog.org_id == org_id)
        )
        if filters:
            action_stmt = self._apply_filters(action_stmt, filters)
        action_stmt = action_stmt.group_by(AuditLog.action)
        
        action_result = await self.db.execute(action_stmt)
        logs_by_action = {row.action: row.count for row in action_result}

        # Count by resource type
        resource_stmt = (
            select(AuditLog.resource_type, func.count(AuditLog.id).label("count"))
            .where(AuditLog.org_id == org_id)
        )
        if filters:
            resource_stmt = self._apply_filters(resource_stmt, filters)
        resource_stmt = resource_stmt.group_by(AuditLog.resource_type)
        
        resource_result = await self.db.execute(resource_stmt)
        logs_by_resource_type = {
            row.resource_type: row.count for row in resource_result
        }

        # Count by user (top 20)
        user_stmt = (
            select(AuditLog.user_id, func.count(AuditLog.id).label("count"))
            .where(AuditLog.org_id == org_id)
            .where(AuditLog.user_id.isnot(None))
        )
        if filters:
            user_stmt = self._apply_filters(user_stmt, filters)
        user_stmt = user_stmt.group_by(AuditLog.user_id).limit(20)
        
        user_result = await self.db.execute(user_stmt)
        logs_by_user = {row.user_id: row.count for row in user_result}

        # Date range
        date_stmt = (
            select(
                func.min(AuditLog.timestamp).label("min_date"),
                func.max(AuditLog.timestamp).label("max_date"),
            )
            .where(AuditLog.org_id == org_id)
        )
        if filters:
            date_stmt = self._apply_filters(date_stmt, filters)
            
        date_result = await self.db.execute(date_stmt)
        date_row = date_result.first()

        date_range = {
            "start": date_row.min_date.isoformat() if date_row and date_row.min_date else None,
            "end": date_row.max_date.isoformat() if date_row and date_row.max_date else None,
        }

        self._logger.debug("Got audit stats", total=total)

        return {
            "total_logs": total,
            "logs_by_action": logs_by_action,
            "logs_by_resource_type": logs_by_resource_type,
            "logs_by_user": logs_by_user,
            "logs_over_time": [],  # Would require date grouping
            "date_range": date_range,
        }

    async def export_logs(
        self,
        org_id: str,
        filters: Optional[AuditLogFilters] = None,
        limit: int = 10000,
    ) -> List[AuditLog]:
        """
        Get all logs matching filters for export.
        
        Args:
            org_id: Organization ID for multi-tenant filtering.
            filters: Optional filter criteria.
            limit: Maximum number of logs to export (default 10000).
            
        Returns:
            List of audit logs for export.
        """
        self._logger.debug("Exporting audit logs", org_id=org_id, limit=limit)
        
        stmt = self._build_base_query(org_id)
        
        if filters:
            stmt = self._apply_filters(stmt, filters)

        stmt = stmt.order_by(desc(AuditLog.timestamp)).limit(limit)
        
        result = await self.db.execute(stmt)
        logs = list(result.scalars().all())
        
        self._logger.info("Exported audit logs", count=len(logs))
        
        return logs

    async def count_by_user_and_action(
        self,
        org_id: str,
        user_id: str,
        action: str,
        since: datetime,
    ) -> int:
        """
        Count logs for a specific user and action since a timestamp.
        
        Useful for rate limiting or detecting suspicious activity.
        
        Args:
            org_id: Organization ID for multi-tenant filtering.
            user_id: The user to count logs for.
            action: The action type to count.
            since: Only count logs after this timestamp.
            
        Returns:
            Number of matching log entries.
        """
        self._logger.debug(
            "Counting user actions",
            org_id=org_id,
            user_id=user_id,
            action=action,
        )
        
        stmt = (
            select(func.count())
            .select_from(AuditLog)
            .where(AuditLog.org_id == org_id)
            .where(AuditLog.user_id == user_id)
            .where(AuditLog.action == action)
            .where(AuditLog.timestamp >= since)
        )
        
        result = await self.db.execute(stmt)
        count = result.scalar() or 0
        
        self._logger.debug("Counted user actions", count=count)
        
        return count

    async def get_recent_logs(
        self,
        org_id: str,
        limit: int = 10,
    ) -> List[AuditLog]:
        """
        Get most recent logs for an organization.
        
        Args:
            org_id: Organization ID for multi-tenant filtering.
            limit: Maximum number of logs to return.
            
        Returns:
            List of most recent audit logs.
        """
        self._logger.debug("Getting recent logs", org_id=org_id, limit=limit)
        
        stmt = (
            select(AuditLog)
            .where(AuditLog.org_id == org_id)
            .order_by(desc(AuditLog.timestamp))
            .limit(limit)
        )
        
        result = await self.db.execute(stmt)
        logs = list(result.scalars().all())
        
        self._logger.debug("Got recent logs", count=len(logs))
        
        return logs
