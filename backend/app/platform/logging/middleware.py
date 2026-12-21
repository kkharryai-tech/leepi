"""
Enhanced logging middleware for FastAPI — Raw ASGI implementation.

Rewritten from BaseHTTPMiddleware to raw ASGI to eliminate response body
buffering. Starlette's BaseHTTPMiddleware reads the entire response body
into memory via call_next(), adding 8-15ms overhead per request. This raw
ASGI implementation uses a send_wrapper to capture response status and
content-length from http.response.start messages without buffering the body.

Automatically logs:
- All incoming requests (method, path, headers, query params)
- All outgoing responses (status, latency, size)
- Errors with full context
- Slow requests (configurable threshold, default >2s)
- Large payloads (>1MB)

Skips logging for:
- Health/readiness check endpoints (reduces log noise)
- Non-HTTP scopes (WebSocket, lifespan — passthrough)
- Documentation endpoints (/docs, /redoc, /openapi.json)
"""

from __future__ import annotations

import time
import uuid
from typing import Optional

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from app.platform.logging.setup import get_logger, bind_context, clear_context

logger = get_logger(__name__)

# Paths to skip logging for — health checks, docs, and metrics endpoints
# produce high-frequency log noise with no diagnostic value.
_SKIP_PATHS: frozenset[str] = frozenset({
    "/health",
    "/healthz",
    "/ready",
    "/readiness",
    "/metrics",
    "/docs",
    "/redoc",
    "/openapi.json",
})


def _extract_request_info(scope: Scope, headers: Headers) -> dict:
    """Extract request metadata from ASGI scope and headers.

    Centralizes header parsing logic for the request_started log event.
    Uses starlette.datastructures.Headers for case-insensitive lookup
    of raw ASGI header tuples.

    Args:
        scope: ASGI HTTP scope dict.
        headers: Parsed request headers (starlette Headers object).

    Returns:
        Dict of request metadata for structured logging.
    """
    # Parse query string if present
    query_string = scope.get("query_string", b"")
    query_params = None
    if query_string:
        from urllib.parse import parse_qs
        query_params = parse_qs(query_string.decode("utf-8", errors="replace"))

    # Extract client IP — scope["client"] is (host, port) or None
    client = scope.get("client")
    ip = client[0] if client else None

    return {
        "method": scope["method"],
        "path": scope["path"],
        "query_params": query_params,
        "user_agent": headers.get("user-agent"),
        "ip": ip,
        "content_length": headers.get("content-length"),
    }


class RequestLoggingMiddleware:
    """
    Raw ASGI middleware for HTTP request/response logging.

    Unlike the previous BaseHTTPMiddleware implementation, this does NOT
    buffer the response body in memory. Instead, it wraps the `send`
    callable to intercept http.response.start messages and capture the
    status code + content-length header without touching the body bytes.

    Features preserved from the original implementation:
    1. Correlation ID generation (uuid4) and X-Correlation-ID response header
    2. User context binding from X-User-Id / X-Org-Id headers
    3. request_started log with method, path, query, user-agent, IP, content-length
    4. request_completed log with status code, latency_ms, response_size_bytes
    5. Slow request warning (configurable threshold, default 2000ms)
    6. Large payload warning (>1MB response)
    7. Error logging with request_failed + exc_info
    8. Context cleanup in finally block (prevents memory leaks)

    New improvements:
    - Skip health/docs/metrics endpoints (reduces log noise)
    - Skip non-HTTP scopes (WebSocket, lifespan) — passthrough
    - Zero response buffering — body bytes pass through send untouched
    """

    def __init__(self, app: ASGIApp, slow_request_threshold_ms: int = 2000):
        """
        Initialize middleware.

        Args:
            app: The inner ASGI application to wrap.
            slow_request_threshold_ms: Threshold in ms for slow request
                warning logs. Requests exceeding this trigger a warning.
                Default: 2000ms (2 seconds).
        """
        self.app = app
        self.slow_request_threshold_ms = slow_request_threshold_ms

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """ASGI entry point — dispatch HTTP requests, passthrough everything else."""

        # --- Non-HTTP scopes (lifespan) — passthrough immediately ---
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        # --- WebSocket scopes — log connect/disconnect for observability ---
        if scope["type"] == "websocket":
            ws_path = scope.get("path", "?")
            logger.info(f"ws_connect path={ws_path}")
            try:
                await self.app(scope, receive, send)
            finally:
                logger.info(f"ws_disconnect path={ws_path}")
            return

        # --- Skip noisy endpoints (health checks, docs, metrics) ---
        path = scope.get("path", "")
        if path in _SKIP_PATHS:
            await self.app(scope, receive, send)
            return

        # --- Parse request headers ---
        # starlette.datastructures.Headers provides case-insensitive lookup
        # over raw ASGI header tuples without reading the body.
        headers = Headers(scope=scope)

        # --- Generate correlation ID for request tracing ---
        correlation_id = str(uuid.uuid4())
        bind_context(correlation_id=correlation_id)

        # --- Bind user context from auth-injected headers ---
        user_id = headers.get("x-user-id")
        org_id = headers.get("x-org-id")
        if user_id:
            bind_context(user_id=user_id)
        if org_id:
            bind_context(org_id=org_id)

        # --- Log request start ---
        start_time = time.time()
        request_info = _extract_request_info(scope, headers)
        logger.info("request_started", **request_info)

        # --- Capture response metadata via send wrapper ---
        # These variables are set by the send_wrapper when it intercepts
        # the http.response.start message. We use them after the inner app
        # completes to log response metrics.
        response_status: Optional[int] = None
        response_size_bytes: Optional[int] = None

        async def send_wrapper(message: dict) -> None:
            """Intercept http.response.start to capture status + inject correlation ID.

            Body messages (http.response.body) pass through untouched —
            zero buffering, unlike BaseHTTPMiddleware's call_next().
            """
            nonlocal response_status, response_size_bytes

            if message["type"] == "http.response.start":
                # Capture status code for logging
                response_status = message.get("status", 0)

                # Extract content-length from response headers (if set)
                raw_headers = message.get("headers", [])
                for name, value in raw_headers:
                    if name.lower() == b"content-length":
                        try:
                            response_size_bytes = int(value)
                        except (ValueError, TypeError):
                            pass
                        break

                # Inject X-Correlation-ID into response headers for tracing.
                # We append to the existing headers list rather than replacing.
                message = dict(message)  # Don't mutate the original
                message["headers"] = list(raw_headers) + [
                    (b"x-correlation-id", correlation_id.encode()),
                ]

            await send(message)

        # --- Execute inner app and capture metrics ---
        try:
            await self.app(scope, receive, send_wrapper)

            # Calculate latency after the inner app completes
            latency_ms = int((time.time() - start_time) * 1000)

            # Log successful response
            logger.info(
                "request_completed",
                status_code=response_status,
                latency_ms=latency_ms,
                response_size_bytes=response_size_bytes,
            )

            # Log slow requests — configurable threshold
            if latency_ms > self.slow_request_threshold_ms:
                logger.warning(
                    "slow_request",
                    latency_ms=latency_ms,
                    threshold_ms=self.slow_request_threshold_ms,
                    path=path,
                    method=scope["method"],
                )

            # Log large payloads (>1MB) — may indicate missing pagination
            if response_size_bytes and response_size_bytes > 1_000_000:
                logger.warning(
                    "large_payload",
                    response_size_bytes=response_size_bytes,
                    response_size_mb=round(response_size_bytes / 1_000_000, 2),
                    path=path,
                )

        except Exception as e:
            latency_ms = int((time.time() - start_time) * 1000)

            # Log request failure with full error context
            logger.error(
                "request_failed",
                error=str(e),
                error_type=type(e).__name__,
                latency_ms=latency_ms,
                path=path,
                method=scope["method"],
                exc_info=True,
            )
            raise

        finally:
            # Clear structlog context after request to prevent memory leaks.
            # This runs even on exception — critical for long-running processes.
            clear_context()
