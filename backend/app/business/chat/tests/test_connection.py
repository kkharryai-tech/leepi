"""
Tests for connection submodule.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock


class TestConnectionManager:
    """Tests for ConnectionManager."""

    @pytest.mark.asyncio
    async def test_register(self, mock_connection_repo, org_id, user_id):
        """Test connection registration."""
        from app.business.chat.connection.manager import ConnectionManager
        from app.business.chat.models import ActiveConnection, ConnectionStatus
        
        mock_connection_repo.create.return_value = MagicMock()
        
        manager = ConnectionManager(connection_repo=mock_connection_repo)
        mock_ws = AsyncMock()
        
        conn_id = await manager.register(mock_ws, user_id, org_id)
        
        assert conn_id is not None
        mock_connection_repo.create.assert_called_once()

    @pytest.mark.asyncio
    async def test_unregister(self, mock_connection_repo):
        """Test connection unregistration."""
        from app.business.chat.connection.manager import ConnectionManager
        
        mock_connection_repo.disconnect.return_value = True
        
        manager = ConnectionManager(connection_repo=mock_connection_repo)
        manager._connections["conn-1"] = AsyncMock()
        
        await manager.unregister("conn-1")
        
        mock_connection_repo.disconnect.assert_called_once()
        assert "conn-1" not in manager._connections

    @pytest.mark.asyncio
    async def test_broadcast_to_session(self, mock_connection_repo, session_id):
        """Test session broadcasting."""
        from app.business.chat.connection.manager import ConnectionManager
        
        manager = ConnectionManager(connection_repo=mock_connection_repo)
        
        mock_ws = AsyncMock()
        manager._connections["conn-1"] = mock_ws
        manager._session_connections[session_id] = {"conn-1"}
        
        sent = await manager.broadcast_to_session(session_id, {"type": "test"})
        
        assert sent == 1
        mock_ws.send_json.assert_called_once()

    def test_get_connection_count(self, mock_connection_repo, session_id):
        """Test connection counting."""
        from app.business.chat.connection.manager import ConnectionManager
        
        manager = ConnectionManager(connection_repo=mock_connection_repo)
        manager._connections["conn-1"] = AsyncMock()
        manager._connections["conn-2"] = AsyncMock()
        manager._session_connections[session_id] = {"conn-1"}
        
        assert manager.get_connection_count() == 2
        assert manager.get_connection_count(session_id) == 1


class TestReconnectionHandler:
    """Tests for ReconnectionHandler."""

    def test_get_retry_delay(self):
        """Test exponential backoff with jitter."""
        from app.business.chat.connection.manager import ReconnectionHandler

        handler = ReconnectionHandler(base_delay_ms=1000, jitter_ms=500)

        delay_0 = handler.get_retry_delay(0)
        assert 1000 <= delay_0 <= 1500  # 1000 + 0..500

        delay_1 = handler.get_retry_delay(1)
        assert 2000 <= delay_1 <= 2500  # 2000 + 0..500

        delay_2 = handler.get_retry_delay(2)
        assert 4000 <= delay_2 <= 4500  # 4000 + 0..500

        delay_10 = handler.get_retry_delay(10)
        assert delay_10 == 30000  # Max cap still enforced

    def test_get_retry_delay_zero_jitter(self):
        """Test deterministic backoff when jitter disabled."""
        from app.business.chat.connection.manager import ReconnectionHandler

        handler = ReconnectionHandler(base_delay_ms=1000, jitter_ms=0)

        assert handler.get_retry_delay(0) == 1000
        assert handler.get_retry_delay(1) == 2000
        assert handler.get_retry_delay(2) == 4000
        assert handler.get_retry_delay(10) == 30000

    def test_should_retry(self):
        """Test retry decision."""
        from app.business.chat.connection.manager import ReconnectionHandler
        
        handler = ReconnectionHandler(max_attempts=3)
        
        assert handler.should_retry(0, Exception("Network error")) is True
        assert handler.should_retry(3, Exception("Network error")) is False
        assert handler.should_retry(0, Exception("unauthorized")) is False
