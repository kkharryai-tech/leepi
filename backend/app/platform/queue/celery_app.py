"""Celery app instance, Beat schedule, and queue routing.

This module provides a shared Celery application instance that can be
imported and used with @celery_app.task decorators throughout the application.
Beat schedule runs nightly maintenance tasks. Queue routing isolates
maintenance from future enrichment and default workloads.
"""

from celery import Celery
from celery.schedules import crontab

from app.platform.config import get_settings

settings = get_settings()

# Create Celery application instance
celery_app = Celery(
    "leepi",
    broker=settings.celery_broker_url if settings.queue_enabled else None,
    backend=settings.celery_result_backend if settings.queue_enabled else None,
)

# Configure Celery
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    result_expires=3600,
    broker_connection_retry_on_startup=True,
    broker_connection_retry=True,
    broker_connection_max_retries=10,
)

# Autodiscover task modules
celery_app.conf.include = [
    "app.platform.maintenance.tasks",
    "app.platform.queue.enrichment_tasks",
]

# Queue routing — one line per module, expandable
celery_app.conf.task_routes = {
    "maintenance.*": {"queue": "maintenance"},
    "enrichment.*": {"queue": "enrichment"},
}
celery_app.conf.task_default_queue = "default"

# Beat schedule — nightly maintenance
_maint_hour = getattr(settings, "maintenance_hour_utc", 3)
celery_app.conf.beat_schedule = {
    "nightly-enforce-retention": {
        "task": "maintenance.enforce_retention",
        "schedule": crontab(hour=_maint_hour, minute=0),
    },
    "nightly-purge-and-vacuum": {
        "task": "maintenance.purge_and_vacuum",
        "schedule": crontab(hour=_maint_hour, minute=10),
    },
    "sweep-pending-neo4j-syncs": {
        "task": "enrichment.sweep_pending_neo4j_syncs",
        "schedule": crontab(minute="*/15"),
    },
}

# Enable task lifecycle event signals for monitoring
celery_app.conf.update(
    worker_send_task_events=True,
    task_send_sent_event=True,
)

# Register signal handlers (imported for side-effect — handlers auto-connect
# to Celery signals on import via @signal.connect decorators)
import app.platform.queue.signals  # noqa: F401

__all__ = ["celery_app"]
