"""
Audit middleware for automatic request logging.

Captures audit events from HTTP requests automatically.
"""

import time
from typing import Optional, Set, Callable
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from app.security.audit.schemas import AuditContext


# Endpoints to skip auditing
SKIP_AUDIT_ENDPOINTS: Set[str] = {
    "/health",
    "/healthz",
    "/ready",
    "/readiness",
    "/metrics",
    "/docs",
    "/redoc",
    "/openapi.json",
    "/api/v1/permissions",  # Public permission list
}

# Endpoints that contain sensitive data - don't log request/response bodies
SENSITIVE_ENDPOINTS: Set[str] = {
    "/api/v1/auth/login",
    "/api/v1/auth/register",
    "/api/v1/auth/password",
    "/api/v1/users/me/password",
}

# HTTP methods that indicate mutations (should be audited)
MUTATION_METHODS: Set[str] = {"POST", "PUT", "PATCH", "DELETE"}


class AuditMiddleware(BaseHTTPMiddleware):
    """
    Middleware to automatically capture audit events from requests.

    Logs all mutating operations (POST, PUT, PATCH, DELETE) with
    request metadata including IP address, user agent, and correlation ID.
    """

    def __init__(
        self,
        app: ASGIApp,
        audit_callback: Optional[Callable] = None,
        skip_endpoints: Optional[Set[str]] = None,
    ):
        """
        Initialize audit middleware.

        Args:
            app: ASGI application
            audit_callback: Callback to log audit entries
            skip_endpoints: Additional endpoints to skip
        """
        super().__init__(app)
        self.audit_callback = audit_callback
        self.skip_endpoints = SKIP_AUDIT_ENDPOINTS.copy()
        if skip_endpoints:
            self.skip_endpoints.update(skip_endpoints)

    async def dispatch(self, request: Request, call_next) -> Response:
        """Process request and capture audit information."""
        # Generate or use existing request ID
        request_id = request.headers.get("x-request-id", str(uuid4()))

        # Store request ID in state for later use
        request.state.request_id = request_id

        # Skip non-mutation methods
        if request.method not in MUTATION_METHODS:
            response = await call_next(request)
            response.headers["x-request-id"] = request_id
            return response

        # Skip certain endpoints
        path = request.url.path
        if self._should_skip(path):
            response = await call_next(request)
            response.headers["x-request-id"] = request_id
            return response

        # Capture request start time
        start_time = time.time()

        # Get IP address (consider X-Forwarded-For for proxied requests)
        ip_address = self._get_client_ip(request)

        # Get user agent
        user_agent = request.headers.get("user-agent", "")

        # Process request
        response = await call_next(request)

        # Calculate duration
        duration_ms = int((time.time() - start_time) * 1000)

        # Create audit context
        context = AuditContext(
            user_id=getattr(request.state, "user_id", None),
            org_id=getattr(request.state, "org_id", None),
            ip_address=ip_address,
            user_agent=user_agent,
            request_id=request_id,
            endpoint=path,
            method=request.method,
        )

        # Determine action from path and method
        action = self._determine_action(request.method, path)
        resource_type, resource_id = self._extract_resource(path)

        # Call audit callback if provided
        if self.audit_callback and context.org_id:
            try:
                await self.audit_callback(
                    org_id=context.org_id,
                    user_id=context.user_id,
                    action=action,
                    resource_type=resource_type,
                    resource_id=resource_id,
                    extra_data={
                        "duration_ms": duration_ms,
                        "status_code": response.status_code,
                    },
                    context=context,
                )
            except Exception:
                # Don't let audit failures break the request
                pass

        # Add request ID to response
        response.headers["x-request-id"] = request_id

        return response

    def _should_skip(self, path: str) -> bool:
        """Check if endpoint should be skipped."""
        # Exact match
        if path in self.skip_endpoints:
            return True

        # Prefix match for common patterns
        for skip in self.skip_endpoints:
            if path.startswith(skip):
                return True

        return False

    def _get_client_ip(self, request: Request) -> str:
        """Get client IP address, trusting proxy headers only from private IPs."""
        import ipaddress

        direct_ip = request.client.host if request.client else None

        # Only trust proxy headers from private/internal IPs (Railway LB, Docker)
        if direct_ip:
            try:
                addr = ipaddress.ip_address(direct_ip)
                is_trusted = addr.is_private or addr.is_loopback
            except ValueError:
                is_trusted = False

            if is_trusted:
                forwarded_for = request.headers.get("x-forwarded-for")
                if forwarded_for:
                    return forwarded_for.split(",")[0].strip()

                real_ip = request.headers.get("x-real-ip")
                if real_ip:
                    return real_ip

        return direct_ip or "unknown"

    def _determine_action(self, method: str, path: str) -> str:
        """Determine action from HTTP method and path."""
        # Extract resource from path
        parts = path.strip("/").split("/")

        # Find the resource name (usually after /api/v1/)
        resource = "unknown"
        for i, part in enumerate(parts):
            if part == "v1" and i + 1 < len(parts):
                resource = parts[i + 1]
                break

        # Map method to action
        method_action_map = {
            "POST": "created",
            "PUT": "updated",
            "PATCH": "updated",
            "DELETE": "deleted",
        }

        action_suffix = method_action_map.get(method, "modified")
        return f"{resource}.{action_suffix}"

    def _extract_resource(self, path: str) -> tuple[str, Optional[str]]:
        """Extract resource type and ID from path."""
        parts = path.strip("/").split("/")

        resource_type = "unknown"
        resource_id = None

        # Find resource after /api/v1/
        for i, part in enumerate(parts):
            if part == "v1" and i + 1 < len(parts):
                resource_type = parts[i + 1]
                # Check for resource ID
                if i + 2 < len(parts) and self._is_uuid_like(parts[i + 2]):
                    resource_id = parts[i + 2]
                break

        return resource_type, resource_id

    def _is_uuid_like(self, value: str) -> bool:
        """Check if a string looks like a UUID."""
        # Simple check - UUIDs are 36 chars with dashes
        if len(value) == 36 and value.count("-") == 4:
            return True
        # Also check for 32-char hex strings (UUID without dashes)
        if len(value) == 32:
            try:
                int(value, 16)
                return True
            except ValueError:
                pass
        return False


def setup_audit_middleware(
    app: FastAPI,
    audit_callback: Optional[Callable] = None,
) -> None:
    """
    Configure audit middleware for a FastAPI application.

    Args:
        app: FastAPI application
        audit_callback: Callback function to log audit entries
    """
    app.add_middleware(
        AuditMiddleware,
        audit_callback=audit_callback,
    )


async def get_audit_context(request: Request) -> AuditContext:
    """
    Extract audit context from a request.

    Use this as a FastAPI dependency to get request context for manual logging.
    """
    # Get IP address
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        ip_address = forwarded_for.split(",")[0].strip()
    elif request.client:
        ip_address = request.client.host
    else:
        ip_address = "unknown"

    return AuditContext(
        user_id=getattr(request.state, "user_id", None),
        org_id=getattr(request.state, "org_id", None),
        ip_address=ip_address,
        user_agent=request.headers.get("user-agent", ""),
        request_id=getattr(request.state, "request_id", str(uuid4())),
        endpoint=str(request.url.path),
        method=request.method,
    )
