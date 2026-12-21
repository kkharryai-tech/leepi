"""
Repository for log records.
"""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from sqlalchemy import func, select, and_
from sqlalchemy.ext.asyncio import AsyncSession

from app.observability.logging.models import LogRecord


class LogRepository:
    """Repository for log record CRUD operations."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(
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
    ) -> LogRecord:
        """Create a new log record."""
        record = LogRecord(
            org_id=org_id,
            user_id=user_id,
            source=source,
            level=level,
            log_type=log_type,
            message=message,
            stack_trace=stack_trace,
            metadata_json=metadata or {},
            correlation_id=correlation_id,
        )
        self.session.add(record)
        await self.session.flush()
        return record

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
    ) -> List[LogRecord]:
        """Get logs with optional filtering."""
        query = select(LogRecord)

        conditions = []
        if org_id:
            conditions.append(LogRecord.org_id == org_id)
        if source:
            conditions.append(LogRecord.source == source)
        if level:
            conditions.append(LogRecord.level == level)
        if log_type:
            conditions.append(LogRecord.log_type == log_type)
        if start_time:
            conditions.append(LogRecord.logged_at >= start_time)
        if end_time:
            conditions.append(LogRecord.logged_at <= end_time)

        if conditions:
            query = query.where(and_(*conditions))

        query = query.order_by(LogRecord.logged_at.desc()).limit(limit).offset(offset)

        result = await self.session.execute(query)
        return list(result.scalars().all())

    async def count_logs(
        self,
        org_id: Optional[str] = None,
        source: Optional[str] = None,
        level: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> int:
        """Count logs matching criteria."""
        query = select(func.count(LogRecord.id))

        conditions = []
        if org_id:
            conditions.append(LogRecord.org_id == org_id)
        if source:
            conditions.append(LogRecord.source == source)
        if level:
            conditions.append(LogRecord.level == level)
        if start_time:
            conditions.append(LogRecord.logged_at >= start_time)
        if end_time:
            conditions.append(LogRecord.logged_at <= end_time)

        if conditions:
            query = query.where(and_(*conditions))

        result = await self.session.execute(query)
        return result.scalar() or 0

    async def get_summary(
        self,
        org_id: Optional[str] = None,
        period_hours: int = 24,
    ) -> Dict[str, Any]:
        """Get log summary with counts by source, level, and type."""
        start_time = datetime.utcnow() - timedelta(hours=period_hours)

        base_conditions = [LogRecord.logged_at >= start_time]
        if org_id:
            base_conditions.append(LogRecord.org_id == org_id)

        # Total count
        total_query = select(func.count(LogRecord.id)).where(and_(*base_conditions))
        total_result = await self.session.execute(total_query)
        total_count = total_result.scalar() or 0

        # By source
        source_query = (
            select(LogRecord.source, func.count(LogRecord.id))
            .where(and_(*base_conditions))
            .group_by(LogRecord.source)
        )
        source_result = await self.session.execute(source_query)
        by_source = {row[0]: row[1] for row in source_result.all()}

        # By level
        level_query = (
            select(LogRecord.level, func.count(LogRecord.id))
            .where(and_(*base_conditions))
            .group_by(LogRecord.level)
        )
        level_result = await self.session.execute(level_query)
        by_level = {row[0]: row[1] for row in level_result.all()}

        # By type
        type_query = (
            select(LogRecord.log_type, func.count(LogRecord.id))
            .where(and_(*base_conditions, LogRecord.log_type.isnot(None)))
            .group_by(LogRecord.log_type)
        )
        type_result = await self.session.execute(type_query)
        by_type = {row[0]: row[1] for row in type_result.all()}

        # Error rate per hour
        error_count = by_level.get("error", 0) + by_level.get("critical", 0)
        error_rate = error_count / period_hours if period_hours > 0 else 0

        return {
            "period_hours": period_hours,
            "total_count": total_count,
            "by_source": by_source,
            "by_level": by_level,
            "by_type": by_type,
            "error_rate_per_hour": round(error_rate, 2),
        }
