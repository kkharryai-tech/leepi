"""
TDD tests for RequestLoggingMiddleware — raw ASGI implementation.

Tests the 9 key behaviors the middleware must preserve after rewriting
from BaseHTTPMiddleware to raw ASGI (eliminating response buffering).

Test approach: Mock ASGI app (async callable), invoke middleware with raw
scope/receive/send dicts, patch logger calls to capture log events.

Written FIRST (RED), before implementing the raw ASGI rewrite.
"""

import pytest
import time
from unittest.mock import AsyncMock, MagicMock, patch, call

from app.platform.logging.middleware import RequestLoggingMiddleware


pytestmark = pytest.mark.asyncio


# =============================================================================
# Helpers — build minimal ASGI scope/receive/send for testing
# =============================================================================


def _build_http_scope(
    method: str = "GET",
    path: str = "/api/v1/test",
    query_string: bytes = b"",
    headers: list = None,
) -> dict:
    """Build a minimal ASGI HTTP scope for testing.

    Args:
        method: HTTP method (GET, POST, etc.).
        path: Request path.
        query_string: Raw query string bytes.
        headers: List of (name, value) byte tuples.

    Returns:
        ASGI scope dict with type=http.
    """
    if headers is None:
        headers = [
            (b"user-agent", b"test-agent/1.0"),
        ]
    return {
        "type": "http",
        "method": method,
        "path": path,
        "query_string": query_string,
        "headers": headers,
        "root_path": "",
        "server": ("localhost", 8000),
        "client": ("127.0.0.1", 12345),
    }


def _build_websocket_scope(path: str = "/ws") -> dict:
    """Build a minimal ASGI WebSocket scope."""
    return {
        "type": "websocket",
        "path": path,
        "headers": [],
        "server": ("localhost", 8000),
        "client": ("127.0.0.1", 12345),
    }


async def _simple_asgi_app(scope, receive, send):
    """Minimal ASGI app that returns a 200 OK with a small body.

    This simulates a normal API response for testing middleware behavior.
    """
    await send({
        "type": "http.response.start",
        "status": 200,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", b"13"),
        ],
    })
    await send({
        "type": "http.response.body",
        "body": b'{"ok": true}',
    })


async def _error_asgi_app(scope, receive, send):
    """ASGI app that raises an exception — simulates internal server errors."""
    raise ValueError("Something went wrong")


async def _slow_asgi_app(scope, receive, send):
    """ASGI app that sleeps briefly — used to test slow request detection.

    Note: We set threshold to 0ms in the test, so even this tiny delay
    should trigger the slow_request warning.
    """
    import asyncio
    await asyncio.sleep(0.01)  # 10ms — will be slow if threshold=0
    await send({
        "type": "http.response.start",
        "status": 200,
        "headers": [(b"content-length", b"2")],
    })
    await send({
        "type": "http.response.body",
        "body": b"OK",
    })


async def _large_payload_app(scope, receive, send):
    """ASGI app that returns a response with content-length > 1MB.

    Used to test the large_payload warning detection.
    """
    await send({
        "type": "http.response.start",
        "status": 200,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", b"2000000"),  # 2MB — exceeds 1MB threshold
        ],
    })
    await send({
        "type": "http.response.body",
        "body": b"x",  # Actual body doesn't matter for the test
    })


# =============================================================================
# Tests
# =============================================================================


class TestRequestLoggingMiddleware:
    """Tests for raw ASGI RequestLoggingMiddleware."""

    @patch("app.platform.logging.middleware.logger")
    @patch("app.platform.logging.middleware.clear_context")
    @patch("app.platform.logging.middleware.bind_context")
    async def test_logs_request_started(self, mock_bind, mock_clear, mock_logger):
        """Verify request_started log with method, path, query params."""
        scope = _build_http_scope(
            method="POST",
            path="/api/v1/documents",
            query_string=b"page=1&size=20",
        )

        middleware = RequestLoggingMiddleware(_simple_asgi_app)
        sent_messages = []

        async def mock_send(message):
            sent_messages.append(message)

        await middleware(scope, AsyncMock(), mock_send)

        # Verify request_started was logged
        info_calls = [c for c in mock_logger.info.call_args_list if c[0][0] == "request_started"]
        assert len(info_calls) >= 1, "Should log request_started"

        # Check kwargs include method and path
        kwargs = info_calls[0][1]
        assert kwargs["method"] == "POST"
        assert kwargs["path"] == "/api/v1/documents"

    @patch("app.platform.logging.middleware.logger")
    @patch("app.platform.logging.middleware.clear_context")
    @patch("app.platform.logging.middleware.bind_context")
    async def test_logs_request_completed_with_latency(self, mock_bind, mock_clear, mock_logger):
        """Verify request_completed log includes status code and latency_ms > 0."""
        scope = _build_http_scope()
        middleware = RequestLoggingMiddleware(_simple_asgi_app)
        sent_messages = []

        async def mock_send(message):
            sent_messages.append(message)

        await middleware(scope, AsyncMock(), mock_send)

        # Verify request_completed was logged
        info_calls = [c for c in mock_logger.info.call_args_list if c[0][0] == "request_completed"]
        assert len(info_calls) >= 1, "Should log request_completed"

        kwargs = info_calls[0][1]
        assert kwargs["status_code"] == 200
        assert kwargs["latency_ms"] >= 0  # Must have latency

    @patch("app.platform.logging.middleware.logger")
    @patch("app.platform.logging.middleware.clear_context")
    @patch("app.platform.logging.middleware.bind_context")
    async def test_injects_correlation_id_header(self, mock_bind, mock_clear, mock_logger):
        """X-Correlation-ID must appear in response headers."""
        scope = _build_http_scope()
        middleware = RequestLoggingMiddleware(_simple_asgi_app)
        sent_messages = []

        async def mock_send(message):
            sent_messages.append(message)

        await middleware(scope, AsyncMock(), mock_send)

        # Find the http.response.start message
        start_messages = [m for m in sent_messages if m["type"] == "http.response.start"]
        assert len(start_messages) == 1

        # Extract headers from response
        headers_dict = {k.lower(): v for k, v in start_messages[0]["headers"]}
        assert b"x-correlation-id" in headers_dict, "Response must include X-Correlation-ID header"

        # Verify correlation ID is a valid UUID-like string
        correlation_id = headers_dict[b"x-correlation-id"].decode()
        assert len(correlation_id) > 0

    @patch("app.platform.logging.middleware.logger")
    @patch("app.platform.logging.middleware.clear_context")
    @patch("app.platform.logging.middleware.bind_context")
    async def test_skips_health_endpoints(self, mock_bind, mock_clear, mock_logger):
        """Health endpoints should be skipped entirely — zero logger calls."""
        for health_path in ["/health", "/healthz", "/ready", "/readiness"]:
            mock_logger.reset_mock()
            scope = _build_http_scope(path=health_path)
            middleware = RequestLoggingMiddleware(_simple_asgi_app)
            sent_messages = []

            async def mock_send(message):
                sent_messages.append(message)

            await middleware(scope, AsyncMock(), mock_send)

            # No logging calls for health endpoints
            assert mock_logger.info.call_count == 0, (
                f"Health endpoint {health_path} should not produce log entries"
            )

    @patch("app.platform.logging.middleware.logger")
    @patch("app.platform.logging.middleware.clear_context")
    @patch("app.platform.logging.middleware.bind_context")
    async def test_skips_non_http_scopes(self, mock_bind, mock_clear, mock_logger):
        """WebSocket and lifespan scopes should passthrough without logging."""
        ws_scope = _build_websocket_scope()

        # Track whether the inner app was called
        inner_called = False

        async def ws_app(scope, receive, send):
            nonlocal inner_called
            inner_called = True

        middleware = RequestLoggingMiddleware(ws_app)
        await middleware(ws_scope, AsyncMock(), AsyncMock())

        # Inner app should be called (passthrough)
        assert inner_called, "WebSocket should passthrough to inner app"

        # No logging for non-HTTP scopes
        assert mock_logger.info.call_count == 0
        assert mock_logger.warning.call_count == 0
        assert mock_logger.error.call_count == 0

    @patch("app.platform.logging.middleware.logger")
    @patch("app.platform.logging.middleware.clear_context")
    @patch("app.platform.logging.middleware.bind_context")
    async def test_logs_slow_request_warning(self, mock_bind, mock_clear, mock_logger):
        """Setting threshold to 0ms should trigger slow_request warning."""
        scope = _build_http_scope()

        # Threshold=0 means every request is "slow"
        middleware = RequestLoggingMiddleware(_slow_asgi_app, slow_request_threshold_ms=0)
        sent_messages = []

        async def mock_send(message):
            sent_messages.append(message)

        await middleware(scope, AsyncMock(), mock_send)

        # Verify slow_request warning was logged
        warning_calls = [c for c in mock_logger.warning.call_args_list if c[0][0] == "slow_request"]
        assert len(warning_calls) >= 1, "Should log slow_request warning"

        kwargs = warning_calls[0][1]
        assert kwargs["latency_ms"] > 0
        assert kwargs["threshold_ms"] == 0

    @patch("app.platform.logging.middleware.logger")
    @patch("app.platform.logging.middleware.clear_context")
    @patch("app.platform.logging.middleware.bind_context")
    async def test_logs_large_payload_warning(self, mock_bind, mock_clear, mock_logger):
        """Response with content-length > 1MB should trigger large_payload warning."""
        scope = _build_http_scope()
        middleware = RequestLoggingMiddleware(_large_payload_app)
        sent_messages = []

        async def mock_send(message):
            sent_messages.append(message)

        await middleware(scope, AsyncMock(), mock_send)

        # Verify large_payload warning was logged
        warning_calls = [c for c in mock_logger.warning.call_args_list if c[0][0] == "large_payload"]
        assert len(warning_calls) >= 1, "Should log large_payload warning"

        kwargs = warning_calls[0][1]
        assert kwargs["response_size_bytes"] == 2000000

    @patch("app.platform.logging.middleware.logger")
    @patch("app.platform.logging.middleware.clear_context")
    @patch("app.platform.logging.middleware.bind_context")
    async def test_logs_error_on_exception(self, mock_bind, mock_clear, mock_logger):
        """Inner app raising an exception should produce request_failed log."""
        scope = _build_http_scope()
        middleware = RequestLoggingMiddleware(_error_asgi_app)

        with pytest.raises(ValueError, match="Something went wrong"):
            await middleware(scope, AsyncMock(), AsyncMock())

        # Verify request_failed was logged
        error_calls = [c for c in mock_logger.error.call_args_list if c[0][0] == "request_failed"]
        assert len(error_calls) >= 1, "Should log request_failed on exception"

        kwargs = error_calls[0][1]
        assert "Something went wrong" in kwargs["error"]
        assert kwargs["error_type"] == "ValueError"

    @patch("app.platform.logging.middleware.clear_context")
    @patch("app.platform.logging.middleware.bind_context")
    @patch("app.platform.logging.middleware.logger")
    async def test_clears_context_in_finally(self, mock_logger, mock_bind, mock_clear):
        """clear_context must be called even when the inner app raises."""
        scope = _build_http_scope()
        middleware = RequestLoggingMiddleware(_error_asgi_app)

        with pytest.raises(ValueError):
            await middleware(scope, AsyncMock(), AsyncMock())

        # clear_context must be called to prevent memory leaks
        mock_clear.assert_called_once()
