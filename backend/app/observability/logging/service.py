"""
Log tracking service.

Provides high-level operations for log tracking and retrieval.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
import logging

from sqlalchemy.ext.asyncio import AsyncSession

from app.observability.logging.models import LogLevel, LogSource
from app.observability.logging.repository import LogRepository

logger = logging.getLogger(__name__)


class LogTrackingService:
    """
    Service for tracking and retrieving logs.

    Provides methods for:
    - Recording logs from backend, database, and frontend
    - Querying logs with filters
    - Getting log summaries for dashboards
    """

    def __init__(self, session: AsyncSession):
        self.session = session
        self.repo = LogRepository(session)

    async def track(
        self,
        source: str,
        level: str,
        message: str,
        org_id: Optional[str] = None,
        user_id: Optional[str] = None,
        log_type: Optional[str] = None,
        stack_trace: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        correlation_id: Optional[str] = None,
    ) -> None:
        """
        Track a log entry.

        Args:
            source: Source of the log (backend, database, frontend)
            level: Log level (debug, info, warning, error, critical)
            message: Log message
            org_id: Organization ID (optional)
            user_id: User ID (optional)
            log_type: Specific log type (rag_failure, slow_query, etc.)
            stack_trace: Stack trace if available
            metadata: Additional context
            correlation_id: For tracing across services
        """
        try:
            await self.repo.create(
                source=source,
                level=level,
                message=message,
                org_id=org_id,
                user_id=user_id,
                log_type=log_type,
                stack_trace=stack_trace,
                metadata=metadata,
                correlation_id=correlation_id,
            )
            await self.session.commit()
        except Exception as e:
            logger.error(f"Failed to track log: {e}")
            await self.session.rollback()

    async def track_backend_error(
        self,
        message: str,
        error_type: str,
        org_id: Optional[str] = None,
        user_id: Optional[str] = None,
        stack_trace: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        correlation_id: Optional[str] = None,
    ) -> None:
        """Convenience method for tracking backend errors."""
        await self.track(
            source=LogSource.BACKEND,
            level=LogLevel.ERROR,
            message=message,
            org_id=org_id,
            user_id=user_id,
            log_type=error_type,
            stack_trace=stack_trace,
            metadata=metadata,
            correlation_id=correlation_id,
        )

    async def track_database_error(
        self,
        message: str,
        query: Optional[str] = None,
        duration_ms: Optional[int] = None,
        org_id: Optional[str] = None,
    ) -> None:
        """Track database query error."""
        await self.track(
            source=LogSource.DATABASE,
            level=LogLevel.ERROR,
            message=message,
            org_id=org_id,
            log_type="query_error",
            metadata={"query": query[:500] if query else None, "duration_ms": duration_ms},
        )

    async def track_slow_query(
        self,
        message: str,
        query: str,
        duration_ms: int,
        org_id: Optional[str] = None,
    ) -> None:
        """Track slow database query."""
        await self.track(
            source=LogSource.DATABASE,
            level=LogLevel.WARNING,
            message=message,
            org_id=org_id,
            log_type="slow_query",
            metadata={"query": query[:500], "duration_ms": duration_ms},
        )

    async def track_frontend_log(
        self,
        level: str,
        message: str,
        log_type: Optional[str] = None,
        stack_trace: Optional[str] = None,
        url: Optional[str] = None,
        user_agent: Optional[str] = None,
        org_id: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Track frontend log/error."""
        meta = metadata or {}
        if url:
            meta["url"] = url
        if user_agent:
            meta["user_agent"] = user_agent

        await self.track(
            source=LogSource.FRONTEND,
            level=level,
            message=message,
            org_id=org_id,
            user_id=user_id,
            log_type=log_type,
            stack_trace=stack_trace,
            metadata=meta,
        )

    async def get_logs(
        self,
        org_id: Optional[str] = None,
        source: Optional[str] = None,
        level: Optional[str] = None,
        log_type: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """Get logs with filters."""
        records = await self.repo.get_logs(
            org_id=org_id,
            source=source,
            level=level,
            log_type=log_type,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
            offset=offset,
        )
        return [r.to_dict() for r in records]

    async def count_logs(
        self,
        org_id: Optional[str] = None,
        source: Optional[str] = None,
        level: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> int:
        """Count logs matching criteria."""
        return await self.repo.count_logs(
            org_id=org_id,
            source=source,
            level=level,
            start_time=start_time,
            end_time=end_time,
        )

    async def get_summary(
        self,
        org_id: Optional[str] = None,
        period_hours: int = 24,
    ) -> Dict[str, Any]:
        """Get log summary for dashboard."""
        return await self.repo.get_summary(org_id=org_id, period_hours=period_hours)
