"""
Connection manager for WebSocket connections.
"""

from typing import Dict, Optional, List, Set
from datetime import datetime
from uuid import uuid4
import asyncio
import logging
import random

from app.business.chat.models import ActiveConnection, ConnectionStatus
from app.business.chat.repository import IActiveConnectionRepository

logger = logging.getLogger(__name__)


class ConnectionManager:
    """
    Manages WebSocket connections.
    
    Handles:
    - Connection tracking
    - Session subscriptions
    - Broadcasting to sessions
    - Cleanup of stale connections
    """
    
    def __init__(self, connection_repo: IActiveConnectionRepository):
        """Initialize connection manager."""
        self.connection_repo = connection_repo
        self._connections: Dict[str, any] = {}  # connection_id -> websocket
        self._session_connections: Dict[str, Set[str]] = {}  # session_id -> connection_ids
        self._user_connections: Dict[str, Set[str]] = {}  # user_id -> connection_ids
    
    async def register(
        self,
        websocket,
        user_id: str,
        org_id: str,
        client_info: Optional[Dict] = None,
    ) -> str:
        """Register a new connection."""
        connection_id = str(uuid4())
        
        connection = ActiveConnection(
            id=str(uuid4()),
            user_id=user_id,
            org_id=org_id,
            connection_id=connection_id,
            client_info=client_info or {},
            status=ConnectionStatus.CONNECTED,
            is_typing=False,
            last_ping_at=datetime.utcnow(),
            created_at=datetime.utcnow(),
        )
        
        await self.connection_repo.create(connection)
        
        self._connections[connection_id] = websocket
        
        if user_id not in self._user_connections:
            self._user_connections[user_id] = set()
        self._user_connections[user_id].add(connection_id)
        
        return connection_id
    
    async def unregister(self, connection_id: str) -> None:
        """Unregister a connection."""
        await self.connection_repo.disconnect(connection_id)
        
        self._connections.pop(connection_id, None)
        
        # Remove from session subscriptions
        for session_id, connections in self._session_connections.items():
            connections.discard(connection_id)
        
        # Remove from user connections
        for user_id, connections in self._user_connections.items():
            connections.discard(connection_id)
    
    async def subscribe_to_session(
        self,
        connection_id: str,
        session_id: str,
    ) -> None:
        """Subscribe connection to session updates."""
        if session_id not in self._session_connections:
            self._session_connections[session_id] = set()
        self._session_connections[session_id].add(connection_id)
    
    async def unsubscribe_from_session(
        self,
        connection_id: str,
        session_id: str,
    ) -> None:
        """Unsubscribe connection from session updates."""
        if session_id in self._session_connections:
            self._session_connections[session_id].discard(connection_id)
    
    async def broadcast_to_session(
        self,
        session_id: str,
        message: Dict,
        exclude: Optional[str] = None,
    ) -> int:
        """
        Broadcast message to all session subscribers.
        
        Returns number of connections sent to.
        """
        connection_ids = self._session_connections.get(session_id, set())
        sent = 0
        
        for conn_id in connection_ids:
            if conn_id == exclude:
                continue
            
            websocket = self._connections.get(conn_id)
            if websocket:
                try:
                    await websocket.send_json(message)
                    sent += 1
                except Exception:
                    logger.warning(f"Failed to send to {conn_id}")
        
        return sent
    
    async def broadcast_to_user(
        self,
        user_id: str,
        message: Dict,
    ) -> int:
        """Broadcast message to all user's connections."""
        connection_ids = self._user_connections.get(user_id, set())
        sent = 0
        
        for conn_id in connection_ids:
            websocket = self._connections.get(conn_id)
            if websocket:
                try:
                    await websocket.send_json(message)
                    sent += 1
                except Exception:
                    logger.warning(f"Failed to send to {conn_id}")
        
        return sent
    
    def get_connection_count(self, session_id: Optional[str] = None) -> int:
        """Get number of active connections."""
        if session_id:
            return len(self._session_connections.get(session_id, set()))
        return len(self._connections)


class HeartbeatMonitor:
    """
    Monitors connection health with ping/pong.
    """
    
    def __init__(
        self,
        connection_manager: ConnectionManager,
        interval_seconds: int = 30,
        timeout_seconds: int = 60,
    ):
        """Initialize heartbeat monitor."""
        self.connection_manager = connection_manager
        self.interval_seconds = interval_seconds
        self.timeout_seconds = timeout_seconds
        self._running = False
        self._task: Optional[asyncio.Task] = None
    
    async def start(self) -> None:
        """Start heartbeat monitoring."""
        self._running = True
        self._task = asyncio.create_task(self._monitor_loop())
    
    async def stop(self) -> None:
        """Stop heartbeat monitoring."""
        self._running = False
        if self._task:
            self._task.cancel()
    
    async def _monitor_loop(self) -> None:
        """Main monitoring loop."""
        while self._running:
            await asyncio.sleep(self.interval_seconds)
            await self._check_connections()
    
    async def _check_connections(self) -> None:
        """Check all connections for staleness."""
        # Would query connection repo for stale connections
        # and disconnect them
        pass


class ReconnectionHandler:
    """
    Handles client reconnection logic.
    """
    
    def __init__(self, max_attempts: int = 5, base_delay_ms: int = 1000, jitter_ms: int = 500):
        """Initialize reconnection handler."""
        self.max_attempts = max_attempts
        self.base_delay_ms = base_delay_ms
        self.jitter_ms = jitter_ms

    def get_retry_delay(self, attempt: int) -> int:
        """Get delay for retry attempt with exponential backoff + jitter."""
        jitter = random.randint(0, self.jitter_ms)
        return min(self.base_delay_ms * (2 ** attempt) + jitter, 30000)  # Max 30 seconds
    
    def should_retry(self, attempt: int, error: Exception) -> bool:
        """Determine if reconnection should be attempted."""
        if attempt >= self.max_attempts:
            return False
        
        # Don't retry on auth errors
        if "unauthorized" in str(error).lower():
            return False
        
        return True
