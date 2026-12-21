"""
Database query performance tracking using SQLAlchemy events.

Automatically logs slow queries to help identify performance bottlenecks.
"""

from __future__ import annotations

import time
from typing import Any

from sqlalchemy import event
from sqlalchemy.engine import Engine

from app.platform.logging.setup import get_logger

logger = get_logger(__name__)

# Threshold for slow query warnings (milliseconds)
SLOW_QUERY_THRESHOLD_MS = 500


def setup_query_logging(engine: Engine) -> None:
    """
    Set up automatic query performance logging.

    Args:
        engine: SQLAlchemy engine instance
    """

    @event.listens_for(engine, "before_cursor_execute")
    def before_cursor_execute(
        conn: Any,
        cursor: Any,
        statement: str,
        parameters: Any,
        context: Any,
        executemany: bool,
    ) -> None:
        """Record query start time."""
        conn.info.setdefault("query_start_time", []).append(time.time())

    @event.listens_for(engine, "after_cursor_execute")
    def after_cursor_execute(
        conn: Any,
        cursor: Any,
        statement: str,
        parameters: Any,
        context: Any,
        executemany: bool,
    ) -> None:
        """Calculate query duration and log if slow."""
        total_time = time.time() - conn.info["query_start_time"].pop()
        latency_ms = int(total_time * 1000)

        if latency_ms > SLOW_QUERY_THRESHOLD_MS:
            # Extract query type (SELECT, INSERT, UPDATE, DELETE)
            query_type = statement.strip().split()[0].upper()

            logger.warning(
                "slow_database_query",
                latency_ms=latency_ms,
                threshold_ms=SLOW_QUERY_THRESHOLD_MS,
                query_type=query_type,
                query=statement[:200],  # First 200 chars
                parameters=str(parameters)[:100] if parameters else None,
            )


def setup_connection_logging(engine: Engine) -> None:
    """
    Set up database connection event logging.

    Args:
        engine: SQLAlchemy engine instance
    """

    @event.listens_for(engine, "connect")
    def receive_connect(dbapi_conn: Any, connection_record: Any) -> None:
        """Log database connection."""
        logger.debug("database_connection_opened")

    @event.listens_for(engine, "close")
    def receive_close(dbapi_conn: Any, connection_record: Any) -> None:
        """Log database connection close."""
        logger.debug("database_connection_closed")


def setup_error_logging(engine: Engine) -> None:
    """
    Set up database error event logging.

    Args:
        engine: SQLAlchemy engine instance
    """

    @event.listens_for(engine, "handle_error")
    def receive_error(exception_context: Any) -> None:
        """Log database errors."""
        logger.error(
            "database_error",
            error=str(exception_context.original_exception),
            error_type=type(exception_context.original_exception).__name__,
            statement=exception_context.statement[:200]
            if exception_context.statement
            else None,
            exc_info=True,
        )


def setup_all_database_logging(engine: Engine) -> None:
    """
    Set up all database logging (convenience function).

    Args:
        engine: SQLAlchemy engine instance
    """
    setup_query_logging(engine)
    setup_connection_logging(engine)
    setup_error_logging(engine)