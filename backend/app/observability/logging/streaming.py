"""
Real-time log streaming via WebSocket.

Allows superusers to watch logs as they arrive in real-time.
"""

import asyncio
import json
from datetime import datetime
from typing import Optional, Set
from uuid import uuid4

from fastapi import WebSocket, WebSocketDisconnect
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.observability.logging.models import LogRecord, LogSource, LogLevel
from app.platform.logging import get_logger

logger = get_logger(__name__)


class LogStreamFilter:
    """Filter criteria for log streaming."""

    def __init__(
        self,
        org_id: Optional[str] = None,
        source: Optional[LogSource] = None,
        level: Optional[LogLevel] = None,
        log_type: Optional[str] = None,
        min_level: Optional[LogLevel] = None,
    ):
        self.org_id = org_id
        self.source = source
        self.level = level
        self.log_type = log_type
        self.min_level = min_level or LogLevel.DEBUG

    def matches(self, log_record: dict) -> bool:
        """Check if a log record matches the filter."""
        if self.org_id and log_record.get("org_id") != self.org_id:
            return False

        if self.source and log_record.get("source") != self.source.value:
            return False

        if self.level and log_record.get("level") != self.level.value:
            return False

        if self.log_type and log_record.get("log_type") != self.log_type:
            return False

        # Check minimum level
        if self.min_level:
            log_level = log_record.get("level")
            try:
                record_level = LogLevel(log_level)
                level_order = {
                    LogLevel.DEBUG: 0,
                    LogLevel.INFO: 1,
                    LogLevel.WARNING: 2,
                    LogLevel.ERROR: 3,
                    LogLevel.CRITICAL: 4,
                }
                if level_order.get(record_level, 0) < level_order.get(self.min_level, 0):
                    return False
            except (ValueError, KeyError):
                pass

        return True


class LogStreamConnection:
    """Represents a single WebSocket connection for log streaming."""

    def __init__(self, connection_id: str, websocket: WebSocket, filter: LogStreamFilter):
        self.connection_id = connection_id
        self.websocket = websocket
        self.filter = filter
        self.connected = False

    async def send_log(self, log_data: dict) -> None:
        """Send a log record to the client."""
        if not self.connected:
            return

        if not self.filter.matches(log_data):
            return

        try:
            await self.websocket.send_json({
                "type": "log",
                "data": log_data,
            })
        except Exception as e:
            logger.warning(
                "log_stream_send_failed",
                connection_id=self.connection_id,
                error=str(e),
            )
            self.connected = False

    async def send_message(self, message_type: str, data: dict) -> None:
        """Send a control message to the client."""
        if not self.connected:
            return

        try:
            await self.websocket.send_json({
                "type": message_type,
                "data": data,
            })
        except Exception as e:
            logger.warning(
                "log_stream_message_failed",
                connection_id=self.connection_id,
                message_type=message_type,
                error=str(e),
            )
            self.connected = False


class LogStreamManager:
    """
    Manages WebSocket connections for real-time log streaming.

    This is a simple in-memory implementation. For production at scale,
    consider using Redis Pub/Sub or a message queue for multi-instance support.
    """

    def __init__(self):
        self._connections: Set[LogStreamConnection] = set()
        self._lock = asyncio.Lock()

    async def connect(
        self,
        websocket: WebSocket,
        filter: LogStreamFilter,
    ) -> LogStreamConnection:
        """
        Register a new WebSocket connection.

        Args:
            websocket: WebSocket connection
            filter: Log filter criteria

        Returns:
            LogStreamConnection object
        """
        connection_id = str(uuid4())
        connection = LogStreamConnection(connection_id, websocket, filter)

        await websocket.accept()
        connection.connected = True

        async with self._lock:
            self._connections.add(connection)

        logger.info(
            "log_stream_connected",
            connection_id=connection_id,
            total_connections=len(self._connections),
            filter={
                "org_id": filter.org_id,
                "source": filter.source.value if filter.source else None,
                "level": filter.level.value if filter.level else None,
                "log_type": filter.log_type,
                "min_level": filter.min_level.value if filter.min_level else None,
            },
        )

        # Send welcome message
        await connection.send_message("connected", {
            "connection_id": connection_id,
            "message": "Log stream connected",
            "timestamp": datetime.utcnow().isoformat(),
        })

        return connection

    async def disconnect(self, connection: LogStreamConnection) -> None:
        """
        Unregister a WebSocket connection.

        Args:
            connection: Connection to remove
        """
        connection.connected = False

        async with self._lock:
            self._connections.discard(connection)

        logger.info(
            "log_stream_disconnected",
            connection_id=connection.connection_id,
            total_connections=len(self._connections),
        )

    async def broadcast_log(self, log_record: LogRecord) -> None:
        """
        Broadcast a log record to all connected clients.

        Args:
            log_record: Log record to broadcast
        """
        if not self._connections:
            return

        log_data = {
            "id": str(log_record.id),
            "logged_at": log_record.logged_at.isoformat(),
            "org_id": log_record.org_id,
            "user_id": log_record.user_id,
            "source": log_record.source.value,
            "level": log_record.level.value,
            "log_type": log_record.log_type,
            "message": log_record.message,
            "correlation_id": log_record.correlation_id,
            "metadata": log_record.metadata_json,
        }

        # Get a snapshot of connections to avoid holding lock during sends
        async with self._lock:
            connections = list(self._connections)

        # Send to all matching connections
        send_tasks = []
        for connection in connections:
            if connection.connected:
                send_tasks.append(connection.send_log(log_data))

        if send_tasks:
            await asyncio.gather(*send_tasks, return_exceptions=True)

        # Clean up disconnected connections
        disconnected = [c for c in connections if not c.connected]
        if disconnected:
            async with self._lock:
                for connection in disconnected:
                    self._connections.discard(connection)

    async def send_heartbeat(self) -> None:
        """Send heartbeat to all connections to keep them alive."""
        if not self._connections:
            return

        async with self._lock:
            connections = list(self._connections)

        heartbeat_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "active_connections": len(connections),
        }

        send_tasks = []
        for connection in connections:
            if connection.connected:
                send_tasks.append(
                    connection.send_message("heartbeat", heartbeat_data)
                )

        if send_tasks:
            await asyncio.gather(*send_tasks, return_exceptions=True)

        # Clean up disconnected
        disconnected = [c for c in connections if not c.connected]
        if disconnected:
            async with self._lock:
                for connection in disconnected:
                    self._connections.discard(connection)

    def get_connection_count(self) -> int:
        """Get the number of active connections."""
        return len(self._connections)


# Singleton instance
_stream_manager: Optional[LogStreamManager] = None


def get_stream_manager() -> LogStreamManager:
    """Get the log stream manager singleton."""
    global _stream_manager
    if _stream_manager is None:
        _stream_manager = LogStreamManager()
    return _stream_manager


async def handle_log_stream(
    websocket: WebSocket,
    org_id: Optional[str] = None,
    source: Optional[str] = None,
    level: Optional[str] = None,
    log_type: Optional[str] = None,
    min_level: Optional[str] = None,
) -> None:
    """
    Handle a log streaming WebSocket connection.

    Args:
        websocket: WebSocket connection
        org_id: Filter by organization
        source: Filter by source
        level: Filter by exact level
        log_type: Filter by log type
        min_level: Minimum log level (debug, info, warning, error, critical)
    """
    # Parse enum values
    source_enum = None
    if source:
        try:
            source_enum = LogSource(source)
        except ValueError:
            await websocket.close(code=4000, reason=f"Invalid source: {source}")
            return

    level_enum = None
    if level:
        try:
            level_enum = LogLevel(level)
        except ValueError:
            await websocket.close(code=4000, reason=f"Invalid level: {level}")
            return

    min_level_enum = None
    if min_level:
        try:
            min_level_enum = LogLevel(min_level)
        except ValueError:
            await websocket.close(code=4000, reason=f"Invalid min_level: {min_level}")
            return

    # Create filter
    filter = LogStreamFilter(
        org_id=org_id,
        source=source_enum,
        level=level_enum,
        log_type=log_type,
        min_level=min_level_enum,
    )

    # Connect to stream manager
    manager = get_stream_manager()
    connection = await manager.connect(websocket, filter)

    try:
        # Keep connection alive and handle client messages
        while connection.connected:
            try:
                # Wait for messages from client (e.g., ping, filter updates)
                data = await asyncio.wait_for(
                    websocket.receive_json(),
                    timeout=30.0,  # 30 second timeout
                )

                message_type = data.get("type")

                if message_type == "ping":
                    await connection.send_message("pong", {
                        "timestamp": datetime.utcnow().isoformat()
                    })

                elif message_type == "close":
                    break

            except asyncio.TimeoutError:
                # Send heartbeat if no messages received
                await connection.send_message("heartbeat", {
                    "timestamp": datetime.utcnow().isoformat()
                })

            except WebSocketDisconnect:
                break

            except Exception as e:
                logger.warning(
                    "log_stream_error",
                    connection_id=connection.connection_id,
                    error=str(e),
                )
                break

    finally:
        await manager.disconnect(connection)
