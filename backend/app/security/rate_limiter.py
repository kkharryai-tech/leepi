"""Rate limiting for REST endpoints and WebSocket connections."""

import time
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from threading import Lock
from typing import Optional, Dict, List

from fastapi import FastAPI, Request
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

logger = logging.getLogger(__name__)


class RateLimitConfig:
    """Centralized rate limit configuration."""

    # REST endpoint limits (requests per period)
    CHAT_QUERY = "10/minute"
    CHAT_SIMPLE = "20/minute"
    DOCUMENT_UPLOAD = "100/minute"
    DOCUMENT_LIST = "30/minute"
    DOCUMENT_DELETE = "10/minute"
    HISTORY_READ = "60/minute"
    HISTORY_WRITE = "30/minute"
    EVALUATION_RUN = "2/minute"
    TRAINING_GENERATE = "1/minute"
    DEFAULT = "100/minute"

    # WebSocket limits
    WS_CONNECTIONS_PER_IP = 3
    WS_MESSAGES_PER_MINUTE = 20
    WS_MAX_MESSAGE_SIZE = 10000  # bytes


# Create limiter with remote address as default key
limiter = Limiter(key_func=get_remote_address)


def setup_rate_limiting(app: FastAPI) -> None:
    """
    Configure rate limiting for the FastAPI application.

    Args:
        app: The FastAPI application instance
    """
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    logger.info("Rate limiting configured")


@dataclass
class WebSocketConnectionState:
    """Track state for a WebSocket connection."""

    connected_at: float = field(default_factory=time.time)
    message_timestamps: List[float] = field(default_factory=list)
    total_messages: int = 0
    ip_address: str = ""


class WebSocketRateLimiter:
    """Rate limiting for WebSocket connections."""

    def __init__(
        self,
        max_connections_per_ip: int = RateLimitConfig.WS_CONNECTIONS_PER_IP,
        max_messages_per_minute: int = RateLimitConfig.WS_MESSAGES_PER_MINUTE,
        max_message_size: int = RateLimitConfig.WS_MAX_MESSAGE_SIZE,
    ):
        """
        Initialize WebSocket rate limiter.

        Args:
            max_connections_per_ip: Maximum concurrent connections from one IP
            max_messages_per_minute: Maximum messages per connection per minute
            max_message_size: Maximum message size in bytes
        """
        self.max_connections_per_ip = max_connections_per_ip
        self.max_messages_per_minute = max_messages_per_minute
        self.max_message_size = max_message_size

        # Track connections per IP: {ip: [client_id, ...]}
        self._connections: Dict[str, List[str]] = defaultdict(list)
        # Track message rates per connection: {client_id: WebSocketConnectionState}
        self._connection_states: Dict[str, WebSocketConnectionState] = {}
        self._lock = Lock()

    def can_connect(self, ip_address: str, client_id: str) -> tuple[bool, str]:
        """
        Check if a new connection is allowed.

        Args:
            ip_address: Client's IP address
            client_id: Unique client identifier

        Returns:
            Tuple of (is_allowed, error_message)
        """
        with self._lock:
            current_connections = self._connections[ip_address]
            if len(current_connections) >= self.max_connections_per_ip:
                logger.warning(
                    f"Connection limit exceeded for IP {ip_address}: "
                    f"{len(current_connections)}/{self.max_connections_per_ip}"
                )
                return False, f"Too many connections from this IP (max {self.max_connections_per_ip})"
            return True, ""

    def register_connection(self, ip_address: str, client_id: str) -> None:
        """
        Register a new WebSocket connection.

        Args:
            ip_address: Client's IP address
            client_id: Unique client identifier
        """
        with self._lock:
            self._connections[ip_address].append(client_id)
            self._connection_states[client_id] = WebSocketConnectionState(
                ip_address=ip_address
            )
            logger.info(
                f"WebSocket connected: client={client_id}, ip={ip_address}, "
                f"total_from_ip={len(self._connections[ip_address])}"
            )

    def unregister_connection(self, ip_address: str, client_id: str) -> None:
        """
        Unregister a WebSocket connection.

        Args:
            ip_address: Client's IP address
            client_id: Unique client identifier
        """
        with self._lock:
            if client_id in self._connections[ip_address]:
                self._connections[ip_address].remove(client_id)
            if client_id in self._connection_states:
                del self._connection_states[client_id]
            # Clean up empty IP entries
            if not self._connections[ip_address]:
                del self._connections[ip_address]
            logger.info(f"WebSocket disconnected: client={client_id}, ip={ip_address}")

    def can_send_message(self, client_id: str, message_size: int) -> tuple[bool, str]:
        """
        Check if a message can be sent (rate and size limits).

        Args:
            client_id: Unique client identifier
            message_size: Size of message in bytes

        Returns:
            Tuple of (is_allowed, error_message)
        """
        # Check message size
        if message_size > self.max_message_size:
            logger.warning(
                f"Message too large from {client_id}: "
                f"{message_size} > {self.max_message_size}"
            )
            return False, f"Message too large (max {self.max_message_size} bytes)"

        with self._lock:
            state = self._connection_states.get(client_id)
            if not state:
                return False, "Connection not registered"

            # Clean old timestamps (older than 1 minute)
            current_time = time.time()
            state.message_timestamps = [
                ts for ts in state.message_timestamps if current_time - ts < 60
            ]

            # Check rate
            if len(state.message_timestamps) >= self.max_messages_per_minute:
                logger.warning(
                    f"Rate limit exceeded for {client_id}: "
                    f"{len(state.message_timestamps)}/{self.max_messages_per_minute} per minute"
                )
                return False, f"Rate limit exceeded (max {self.max_messages_per_minute} messages/minute)"

            # Record this message
            state.message_timestamps.append(current_time)
            state.total_messages += 1

            return True, ""

    def get_connection_count(self, ip_address: str) -> int:
        """Get current connection count for an IP."""
        with self._lock:
            return len(self._connections.get(ip_address, []))

    def get_stats(self) -> Dict:
        """Get rate limiter statistics."""
        with self._lock:
            return {
                "total_ips": len(self._connections),
                "total_connections": sum(
                    len(clients) for clients in self._connections.values()
                ),
                "connections_by_ip": {
                    ip: len(clients) for ip, clients in self._connections.items()
                },
            }


# Singleton instance
_ws_limiter: Optional[WebSocketRateLimiter] = None


def get_ws_rate_limiter() -> WebSocketRateLimiter:
    """Get the singleton WebSocket rate limiter instance."""
    global _ws_limiter
    if _ws_limiter is None:
        _ws_limiter = WebSocketRateLimiter()
    return _ws_limiter
