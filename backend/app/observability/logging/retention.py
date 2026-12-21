"""
Log retention and cleanup service.

Automatically deletes old log records based on configurable retention policies.
Runs as a scheduled task (recommended: daily at 3 AM).
"""

from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy import delete, select, func
from sqlalchemy.orm import Session

from app.observability.logging.models import LogRecord, LogLevel
from app.platform.database.connection import SessionLocal
from app.platform.logging import get_logger

logger = get_logger(__name__)


class LogRetentionPolicy:
    """
    Configurable retention policy for log records.

    Default retention periods:
    - DEBUG: 7 days
    - INFO: 30 days
    - WARNING: 90 days
    - ERROR: 365 days
    - CRITICAL: 365 days (never auto-delete by default)
    """

    def __init__(
        self,
        debug_days: int = 7,
        info_days: int = 30,
        warning_days: int = 90,
        error_days: int = 365,
        critical_days: Optional[int] = None,  # None = never delete
    ):
        self.debug_days = debug_days
        self.info_days = info_days
        self.warning_days = warning_days
        self.error_days = error_days
        self.critical_days = critical_days

    def get_retention_days(self, level: LogLevel) -> Optional[int]:
        """Get retention period in days for a log level."""
        if level == LogLevel.DEBUG:
            return self.debug_days
        elif level == LogLevel.INFO:
            return self.info_days
        elif level == LogLevel.WARNING:
            return self.warning_days
        elif level == LogLevel.ERROR:
            return self.error_days
        elif level == LogLevel.CRITICAL:
            return self.critical_days
        return None


class LogRetentionService:
    """Service for cleaning up old log records."""

    def __init__(self, policy: Optional[LogRetentionPolicy] = None):
        """
        Initialize retention service.

        Args:
            policy: Retention policy (uses default if not provided)
        """
        self.policy = policy or LogRetentionPolicy()

    def cleanup_old_logs(
        self,
        session: Optional[Session] = None,
        dry_run: bool = False,
    ) -> dict[str, int]:
        """
        Delete old log records based on retention policy.

        Args:
            session: Database session (creates new if not provided)
            dry_run: If True, only count records without deleting

        Returns:
            Dictionary with deleted counts per log level
        """
        should_close = session is None
        if session is None:
            session = SessionLocal()

        try:
            logger.info(
                "log_cleanup_started",
                dry_run=dry_run,
                policy={
                    "debug_days": self.policy.debug_days,
                    "info_days": self.policy.info_days,
                    "warning_days": self.policy.warning_days,
                    "error_days": self.policy.error_days,
                    "critical_days": self.policy.critical_days,
                },
            )

            deleted_counts = {}
            total_deleted = 0

            for level in LogLevel:
                retention_days = self.policy.get_retention_days(level)

                # Skip if no retention policy (keep forever)
                if retention_days is None:
                    logger.info(
                        "log_cleanup_skipped",
                        level=level.value,
                        reason="no_retention_policy",
                    )
                    deleted_counts[level.value] = 0
                    continue

                cutoff_date = datetime.utcnow() - timedelta(days=retention_days)

                # Count records to delete
                count_stmt = select(func.count()).select_from(LogRecord).where(
                    LogRecord.level == level,
                    LogRecord.logged_at < cutoff_date,
                )
                count = session.execute(count_stmt).scalar()

                if count == 0:
                    logger.info(
                        "log_cleanup_no_records",
                        level=level.value,
                        retention_days=retention_days,
                    )
                    deleted_counts[level.value] = 0
                    continue

                if dry_run:
                    logger.info(
                        "log_cleanup_dry_run",
                        level=level.value,
                        would_delete=count,
                        retention_days=retention_days,
                        cutoff_date=cutoff_date.isoformat(),
                    )
                    deleted_counts[level.value] = count
                else:
                    # Delete old records
                    delete_stmt = delete(LogRecord).where(
                        LogRecord.level == level,
                        LogRecord.logged_at < cutoff_date,
                    )
                    result = session.execute(delete_stmt)
                    session.commit()

                    deleted_count = result.rowcount
                    total_deleted += deleted_count
                    deleted_counts[level.value] = deleted_count

                    logger.info(
                        "log_cleanup_completed",
                        level=level.value,
                        deleted_count=deleted_count,
                        retention_days=retention_days,
                        cutoff_date=cutoff_date.isoformat(),
                    )

            if not dry_run:
                logger.info(
                    "log_cleanup_finished",
                    total_deleted=total_deleted,
                    deleted_by_level=deleted_counts,
                )
            else:
                logger.info(
                    "log_cleanup_dry_run_finished",
                    total_would_delete=sum(deleted_counts.values()),
                    would_delete_by_level=deleted_counts,
                )

            return deleted_counts

        except Exception as e:
            if not dry_run:
                session.rollback()
            logger.error(
                "log_cleanup_failed",
                error=str(e),
                error_type=type(e).__name__,
                exc_info=True,
            )
            raise
        finally:
            if should_close:
                session.close()

    def get_log_statistics(self, session: Optional[Session] = None) -> dict:
        """
        Get current log record statistics.

        Returns:
            Dictionary with counts per level and oldest record dates
        """
        should_close = session is None
        if session is None:
            session = SessionLocal()

        try:
            stats = {
                "total_records": 0,
                "by_level": {},
                "oldest_by_level": {},
            }

            for level in LogLevel:
                # Count records
                count_stmt = select(func.count()).select_from(LogRecord).where(
                    LogRecord.level == level
                )
                count = session.execute(count_stmt).scalar()
                stats["by_level"][level.value] = count
                stats["total_records"] += count

                # Get oldest record date
                if count > 0:
                    oldest_stmt = select(func.min(LogRecord.logged_at)).where(
                        LogRecord.level == level
                    )
                    oldest = session.execute(oldest_stmt).scalar()
                    if oldest:
                        stats["oldest_by_level"][level.value] = oldest.isoformat()

            return stats

        finally:
            if should_close:
                session.close()

    def cleanup_by_organization(
        self,
        org_id: str,
        retention_days: int,
        session: Optional[Session] = None,
        dry_run: bool = False,
    ) -> int:
        """
        Delete old logs for a specific organization.

        Useful for org-specific retention policies or when an org is deleted.

        Args:
            org_id: Organization ID
            retention_days: How many days to keep
            session: Database session
            dry_run: If True, only count without deleting

        Returns:
            Number of deleted records
        """
        should_close = session is None
        if session is None:
            session = SessionLocal()

        try:
            cutoff_date = datetime.utcnow() - timedelta(days=retention_days)

            # Count records to delete
            count_stmt = select(func.count()).select_from(LogRecord).where(
                LogRecord.org_id == org_id,
                LogRecord.logged_at < cutoff_date,
            )
            count = session.execute(count_stmt).scalar()

            if dry_run:
                logger.info(
                    "org_log_cleanup_dry_run",
                    org_id=org_id,
                    would_delete=count,
                    retention_days=retention_days,
                )
                return count

            # Delete old records
            delete_stmt = delete(LogRecord).where(
                LogRecord.org_id == org_id,
                LogRecord.logged_at < cutoff_date,
            )
            result = session.execute(delete_stmt)
            session.commit()

            deleted_count = result.rowcount

            logger.info(
                "org_log_cleanup_completed",
                org_id=org_id,
                deleted_count=deleted_count,
                retention_days=retention_days,
            )

            return deleted_count

        except Exception as e:
            if not dry_run:
                session.rollback()
            logger.error(
                "org_log_cleanup_failed",
                org_id=org_id,
                error=str(e),
                exc_info=True,
            )
            raise
        finally:
            if should_close:
                session.close()


# Singleton instance with default policy
_retention_service: Optional[LogRetentionService] = None


def get_retention_service() -> LogRetentionService:
    """Get the log retention service singleton."""
    global _retention_service
    if _retention_service is None:
        _retention_service = LogRetentionService()
    return _retention_service
