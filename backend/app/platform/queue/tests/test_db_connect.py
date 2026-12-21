"""Tests for connect_with_retry — resilient asyncpg.connect() wrapper.

TDD RED phase: these tests are written BEFORE the implementation.
"""

import asyncio
import socket
from unittest.mock import AsyncMock

import pytest
from tenacity import wait_none

from app.platform.queue.db_connect import connect_with_retry


@pytest.fixture(autouse=True)
def disable_retry_wait():
    """Skip real sleeps in retry — use wait_none for instant retries."""
    original_wait = connect_with_retry.retry.wait
    connect_with_retry.retry.wait = wait_none()
    yield
    connect_with_retry.retry.wait = original_wait


class TestConnectWithRetry:
    """Tests for connect_with_retry()."""

    @pytest.mark.asyncio
    async def test_connect_success_first_attempt(self):
        """Happy path — connect succeeds immediately."""
        mock_conn = AsyncMock()
        mock_connect = AsyncMock(return_value=mock_conn)

        result = await connect_with_retry("postgres://host/db", _connect=mock_connect)

        assert result is mock_conn
        mock_connect.assert_awaited_once_with("postgres://host/db", timeout=10.0)

    @pytest.mark.asyncio
    async def test_connect_retries_on_dns_failure(self):
        """socket.gaierror (DNS) on attempt 1, success on attempt 2."""
        mock_conn = AsyncMock()
        mock_connect = AsyncMock(
            side_effect=[
                socket.gaierror(-3, "Temporary failure in name resolution"),
                mock_conn,
            ]
        )

        result = await connect_with_retry("postgres://host/db", _connect=mock_connect)

        assert result is mock_conn
        assert mock_connect.await_count == 2

    @pytest.mark.asyncio
    async def test_connect_retries_on_connection_refused(self):
        """ConnectionRefusedError on attempt 1, success on attempt 2."""
        mock_conn = AsyncMock()
        mock_connect = AsyncMock(
            side_effect=[ConnectionRefusedError("Connection refused"), mock_conn]
        )

        result = await connect_with_retry("postgres://host/db", _connect=mock_connect)

        assert result is mock_conn
        assert mock_connect.await_count == 2

    @pytest.mark.asyncio
    async def test_connect_retries_on_timeout(self):
        """asyncio.TimeoutError on attempt 1, success on attempt 2."""
        mock_conn = AsyncMock()
        mock_connect = AsyncMock(
            side_effect=[asyncio.TimeoutError(), mock_conn]
        )

        result = await connect_with_retry("postgres://host/db", _connect=mock_connect)

        assert result is mock_conn
        assert mock_connect.await_count == 2

    @pytest.mark.asyncio
    async def test_connect_exhausts_retries_raises(self):
        """All 3 attempts fail — original exception propagated."""
        dns_error = socket.gaierror(-3, "Temporary failure in name resolution")
        mock_connect = AsyncMock(side_effect=dns_error)

        with pytest.raises(socket.gaierror):
            await connect_with_retry("postgres://host/db", _connect=mock_connect)

        assert mock_connect.await_count == 3

    @pytest.mark.asyncio
    async def test_connect_no_retry_on_non_transient_error(self):
        """Non-transient errors (e.g. ValueError) fail immediately — no retry."""
        mock_connect = AsyncMock(side_effect=ValueError("invalid URL"))

        with pytest.raises(ValueError):
            await connect_with_retry("postgres://host/db", _connect=mock_connect)

        assert mock_connect.await_count == 1

    @pytest.mark.asyncio
    async def test_connect_passes_custom_timeout(self):
        """Custom timeout kwarg is passed through to connect fn."""
        mock_conn = AsyncMock()
        mock_connect = AsyncMock(return_value=mock_conn)

        await connect_with_retry(
            "postgres://host/db", timeout=30.0, _connect=mock_connect
        )

        mock_connect.assert_awaited_once_with("postgres://host/db", timeout=30.0)

    @pytest.mark.asyncio
    async def test_connect_uses_injected_connect_fn(self):
        """_connect param is used instead of default asyncpg.connect."""
        mock_conn = AsyncMock()
        custom_connect = AsyncMock(return_value=mock_conn)

        result = await connect_with_retry("postgres://host/db", _connect=custom_connect)

        assert result is mock_conn
        custom_connect.assert_awaited_once()
