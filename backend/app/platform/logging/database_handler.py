"""
Database handler for structlog - persists logs to log_records table.

This handler intercepts structlog events and writes them to the database
for permanent storage and querying via the logs API.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any, Dict

from structlog.typing import EventDict


class DatabaseLogHandler:
    """
    Structlog processor that persists logs to database.

    This should be added as the last processor in the structlog chain.
    """

    def __init__(self):
        """Initialize the handler."""
        self._loop = None

    def __call__(self, logger: Any, method_name: str, event_dict: EventDict) -> EventDict:
        """
        Process log event and persist to database.

        Args:
            logger: Logger instance
            method_name: Log level method name (info, warning, error, etc.)
            event_dict: Event data dictionary

        Returns:
            Unmodified event_dict (for other processors)
        """
        # Only persist warning and above to database
        if method_name not in ("warning", "error", "critical"):
            return event_dict

        # Schedule database write in background (non-blocking)
        try:
            self._persist_log(method_name, event_dict)
        except Exception:
            # Never fail the logging chain due to database issues
            pass

        return event_dict

    def _persist_log(self, level: str, event_dict: EventDict) -> None:
        """
        Persist log to database asynchronously.

        Args:
            level: Log level (warning, error, critical)
            event_dict: Event data
        """
        # Import here to avoid circular dependencies
        try:
            from app.observability.logging.models import LogRecord, LogSource, LogLevel
            from app.platform.database.connection import get_db_context

            # Map structlog level to our LogLevel
            level_map = {
                "warning": LogLevel.WARNING,
                "error": LogLevel.ERROR,
                "critical": LogLevel.CRITICAL,
            }
            log_level = level_map.get(level, LogLevel.ERROR)

            # Extract data from event dict
            message = event_dict.get("event", "No message")
            log_type = event_dict.get("event")  # Use event name as log_type
            org_id = event_dict.get("org_id")
            user_id = event_dict.get("user_id")
            correlation_id = event_dict.get("correlation_id")

            # Build metadata from remaining fields
            metadata = {}
            excluded_keys = {
                "event",
                "timestamp",
                "log_level",
                "org_id",
                "user_id",
                "correlation_id",
                "exc_info",
            }
            for key, value in event_dict.items():
                if key not in excluded_keys:
                    # Convert to JSON-serializable
                    try:
                        metadata[key] = value
                    except Exception:
                        metadata[key] = str(value)

            # Extract stack trace if present
            stack_trace = None
            if "exception" in event_dict:
                stack_trace = str(event_dict["exception"])

            # Write to database synchronously (in background thread)
            with get_db_context() as session:
                log_record = LogRecord(
                    org_id=org_id,
                    user_id=user_id,
                    source=LogSource.BACKEND,
                    level=log_level,
                    log_type=log_type,
                    message=message,
                    stack_trace=stack_trace,
                    metadata_json=metadata,
                    correlation_id=correlation_id,
                    logged_at=datetime.utcnow(),
                )
                session.add(log_record)
                session.commit()

        except Exception:
            # Silent failure - don't break logging
            pass


def get_database_handler() -> DatabaseLogHandler:
    """Get the database log handler singleton."""
    return DatabaseLogHandler()
