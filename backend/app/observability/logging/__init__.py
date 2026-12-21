"""
Logging module for centralized error and log tracking.

This module provides:
- LogRecord model for storing logs from backend, database, and frontend
- LogTrackingService for aggregation and querying
- Event handlers for pipeline failures
- REST API for log access and client reporting
"""

from app.observability.logging.models import LogRecord, LogLevel, LogSource
from app.observability.logging.service import LogTrackingService

__all__ = [
    "LogRecord",
    "LogLevel",
    "LogSource",
    "LogTrackingService",
]
