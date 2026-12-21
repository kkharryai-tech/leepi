"""
Celery tasks for log management.

Scheduled tasks for log cleanup and maintenance.
"""

from typing import Optional

from app.platform.queue.celery_app import celery_app
from app.observability.logging.retention import get_retention_service, LogRetentionPolicy
from app.platform.logging import get_logger

logger = get_logger(__name__)


@celery_app.task(name="observability.logging.cleanup_old_logs")
def cleanup_old_logs_task(dry_run: bool = False) -> dict:
    """
    Celery task to clean up old log records.

    Scheduled to run daily at 3 AM (configured in Celery beat schedule).

    Args:
        dry_run: If True, only report what would be deleted

    Returns:
        Dictionary with deleted counts per log level
    """
    logger.info("log_cleanup_task_started", dry_run=dry_run)

    try:
        retention_service = get_retention_service()
        deleted_counts = retention_service.cleanup_old_logs(dry_run=dry_run)

        logger.info(
            "log_cleanup_task_completed",
            deleted_counts=deleted_counts,
            total_deleted=sum(deleted_counts.values()),
        )

        return deleted_counts

    except Exception as e:
        logger.error(
            "log_cleanup_task_failed",
            error=str(e),
            error_type=type(e).__name__,
            exc_info=True,
        )
        raise


@celery_app.task(name="observability.logging.get_log_stats")
def get_log_statistics_task() -> dict:
    """
    Get current log statistics.

    Useful for monitoring log database growth.

    Returns:
        Dictionary with log counts and oldest records
    """
    logger.info("log_stats_task_started")

    try:
        retention_service = get_retention_service()
        stats = retention_service.get_log_statistics()

        logger.info(
            "log_stats_task_completed",
            total_records=stats["total_records"],
            by_level=stats["by_level"],
        )

        return stats

    except Exception as e:
        logger.error(
            "log_stats_task_failed",
            error=str(e),
            error_type=type(e).__name__,
            exc_info=True,
        )
        raise


@celery_app.task(name="observability.logging.cleanup_org_logs")
def cleanup_org_logs_task(
    org_id: str,
    retention_days: int,
    dry_run: bool = False,
) -> int:
    """
    Clean up logs for a specific organization.

    Args:
        org_id: Organization ID
        retention_days: How many days to keep
        dry_run: If True, only count without deleting

    Returns:
        Number of deleted records
    """
    logger.info(
        "org_log_cleanup_task_started",
        org_id=org_id,
        retention_days=retention_days,
        dry_run=dry_run,
    )

    try:
        retention_service = get_retention_service()
        deleted_count = retention_service.cleanup_by_organization(
            org_id=org_id,
            retention_days=retention_days,
            dry_run=dry_run,
        )

        logger.info(
            "org_log_cleanup_task_completed",
            org_id=org_id,
            deleted_count=deleted_count,
        )

        return deleted_count

    except Exception as e:
        logger.error(
            "org_log_cleanup_task_failed",
            org_id=org_id,
            error=str(e),
            error_type=type(e).__name__,
            exc_info=True,
        )
        raise


# Celery Beat Schedule Configuration
# Add this to your Celery configuration file:
"""
from celery.schedules import crontab

beat_schedule = {
    'cleanup-old-logs': {
        'task': 'observability.logging.cleanup_old_logs',
        'schedule': crontab(hour=3, minute=0),  # Run daily at 3 AM
        'kwargs': {'dry_run': False},
    },
    'log-statistics': {
        'task': 'observability.logging.get_log_stats',
        'schedule': crontab(hour=4, minute=0),  # Run daily at 4 AM
    },
}
"""
