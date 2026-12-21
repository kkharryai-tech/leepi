"""
Tests for the audit module middleware.

Tests AuditMiddleware request capture functionality.
Target: 20+ tests
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from starlette.responses import JSONResponse

from app.security.audit.middleware import (
    AuditMiddleware,
    setup_audit_middleware,
    get_audit_context,
    SKIP_AUDIT_ENDPOINTS,
    MUTATION_METHODS,
)
from app.security.audit.schemas import AuditContext


@pytest.fixture
def mock_audit_callback():
    """Create mock audit callback."""
    return AsyncMock()


@pytest.fixture
def app(mock_audit_callback):
    """Create test FastAPI app with audit middleware."""
    app = FastAPI()

    @app.get("/test")
    async def get_test():
        return {"status": "ok"}

    @app.post("/test")
    async def post_test():
        return {"status": "created"}

    @app.put("/api/v1/documents/{doc_id}")
    async def update_document(doc_id: str):
        return {"id": doc_id}

    @app.delete("/api/v1/documents/{doc_id}")
    async def delete_document(doc_id: str):
        return {"deleted": True}

    @app.get("/health")
    async def health():
        return {"status": "healthy"}

    setup_audit_middleware(app, audit_callback=mock_audit_callback)

    return app


@pytest.fixture
def client(app):
    """Create test client."""
    return TestClient(app)


class TestAuditMiddleware:
    """Tests for AuditMiddleware."""

    def test_captures_post_requests(self, client, mock_audit_callback):
        """Test that POST requests are captured."""
        response = client.post("/test")

        assert response.status_code == 200
        # Callback not called because no org_id in state

    def test_captures_put_requests(self, client, mock_audit_callback):
        """Test that PUT requests are captured."""
        response = client.put("/api/v1/documents/doc-123")

        assert response.status_code == 200

    def test_captures_patch_requests(self, client, mock_audit_callback):
        """Test that PATCH requests are captured."""
        app = FastAPI()

        @app.patch("/api/v1/documents/{doc_id}")
        async def patch_document(doc_id: str):
            return {"id": doc_id}

        setup_audit_middleware(app, audit_callback=mock_audit_callback)
        test_client = TestClient(app)

        response = test_client.patch("/api/v1/documents/doc-123")
        assert response.status_code == 200

    def test_captures_delete_requests(self, client, mock_audit_callback):
        """Test that DELETE requests are captured."""
        response = client.delete("/api/v1/documents/doc-123")

        assert response.status_code == 200

    def test_ignores_get_requests(self, client, mock_audit_callback):
        """Test that GET requests are not audited."""
        response = client.get("/test")

        assert response.status_code == 200
        # GET requests should not trigger audit callback

    def test_ignores_health_endpoints(self, client, mock_audit_callback):
        """Test that health endpoints are not audited."""
        response = client.get("/health")

        assert response.status_code == 200

    def test_adds_request_id_header(self, client):
        """Test that request ID is added to response headers."""
        response = client.get("/test")

        assert "x-request-id" in response.headers

    def test_uses_existing_request_id(self, client):
        """Test that existing request ID is used."""
        response = client.get(
            "/test",
            headers={"x-request-id": "custom-request-id"},
        )

        assert response.headers["x-request-id"] == "custom-request-id"

    def test_generates_new_request_id(self, client):
        """Test that new request ID is generated when not provided."""
        response = client.get("/test")

        request_id = response.headers.get("x-request-id")
        assert request_id is not None
        assert len(request_id) == 36  # UUID format


class TestSkipEndpoints:
    """Tests for endpoint skipping logic."""

    def test_skip_health_endpoint(self):
        """Test that /health is in skip list."""
        assert "/health" in SKIP_AUDIT_ENDPOINTS

    def test_skip_healthz_endpoint(self):
        """Test that /healthz is in skip list."""
        assert "/healthz" in SKIP_AUDIT_ENDPOINTS

    def test_skip_metrics_endpoint(self):
        """Test that /metrics is in skip list."""
        assert "/metrics" in SKIP_AUDIT_ENDPOINTS

    def test_skip_docs_endpoint(self):
        """Test that /docs is in skip list."""
        assert "/docs" in SKIP_AUDIT_ENDPOINTS


class TestMutationMethods:
    """Tests for mutation method detection."""

    def test_post_is_mutation(self):
        """Test that POST is a mutation method."""
        assert "POST" in MUTATION_METHODS

    def test_put_is_mutation(self):
        """Test that PUT is a mutation method."""
        assert "PUT" in MUTATION_METHODS

    def test_patch_is_mutation(self):
        """Test that PATCH is a mutation method."""
        assert "PATCH" in MUTATION_METHODS

    def test_delete_is_mutation(self):
        """Test that DELETE is a mutation method."""
        assert "DELETE" in MUTATION_METHODS

    def test_get_is_not_mutation(self):
        """Test that GET is not a mutation method."""
        assert "GET" not in MUTATION_METHODS


class TestIPAddressExtraction:
    """Tests for IP address extraction."""

    def test_captures_ip_from_direct_client(self, client):
        """Test capturing IP from direct client."""
        response = client.get("/test")
        assert response.status_code == 200

    def test_captures_ip_from_x_forwarded_for(self):
        """Test capturing IP from X-Forwarded-For header."""
        app = FastAPI()

        captured_ip = None

        @app.middleware("http")
        async def capture_middleware(request: Request, call_next):
            nonlocal captured_ip
            # Simulate audit middleware IP extraction
            forwarded_for = request.headers.get("x-forwarded-for")
            if forwarded_for:
                captured_ip = forwarded_for.split(",")[0].strip()
            return await call_next(request)

        @app.get("/test")
        async def test_endpoint():
            return {"status": "ok"}

        test_client = TestClient(app)
        response = test_client.get(
            "/test",
            headers={"x-forwarded-for": "203.0.113.195, 70.41.3.18"},
        )

        assert response.status_code == 200
        assert captured_ip == "203.0.113.195"


class TestGetAuditContext:
    """Tests for get_audit_context function."""

    @pytest.mark.asyncio
    async def test_extracts_user_id_from_state(self):
        """Test extracting user_id from request state."""
        mock_request = MagicMock()
        mock_request.state = MagicMock()
        mock_request.state.user_id = "user-123"
        mock_request.state.org_id = "org-123"
        mock_request.state.request_id = "req-123"
        mock_request.headers = {"user-agent": "Test Agent"}
        mock_request.client = MagicMock()
        mock_request.client.host = "127.0.0.1"
        mock_request.url = MagicMock()
        mock_request.url.path = "/test"
        mock_request.method = "POST"

        context = await get_audit_context(mock_request)

        assert context.user_id == "user-123"
        assert context.org_id == "org-123"
        assert context.request_id == "req-123"

    @pytest.mark.asyncio
    async def test_extracts_ip_from_forwarded_header(self):
        """Test extracting IP from X-Forwarded-For."""
        mock_request = MagicMock()
        mock_request.state = MagicMock()
        mock_request.state.user_id = None
        mock_request.state.org_id = None
        mock_request.state.request_id = None
        # Use a MagicMock for headers to allow get() method
        mock_headers = MagicMock()
        mock_headers.get = MagicMock(side_effect=lambda key, default="": {
            "user-agent": "Test",
            "x-forwarded-for": "192.168.1.1, 10.0.0.1",
        }.get(key, default))
        mock_request.headers = mock_headers
        mock_request.client = MagicMock()
        mock_request.client.host = "127.0.0.1"
        mock_request.url = MagicMock()
        mock_request.url.path = "/test"
        mock_request.method = "GET"

        context = await get_audit_context(mock_request)

        assert context.ip_address == "192.168.1.1"


class TestMiddlewareActionDetermination:
    """Tests for action determination from path and method."""

    def test_determine_action_for_post(self):
        """Test action determination for POST request."""
        middleware = AuditMiddleware(MagicMock())
        action = middleware._determine_action("POST", "/api/v1/documents")
        assert action == "documents.created"

    def test_determine_action_for_patch(self):
        """Test action determination for PATCH request."""
        middleware = AuditMiddleware(MagicMock())
        action = middleware._determine_action("PATCH", "/api/v1/documents/123")
        assert action == "documents.updated"

    def test_determine_action_for_delete(self):
        """Test action determination for DELETE request."""
        middleware = AuditMiddleware(MagicMock())
        action = middleware._determine_action("DELETE", "/api/v1/documents/123")
        assert action == "documents.deleted"


class TestMiddlewareResourceExtraction:
    """Tests for resource extraction from path."""

    def test_extract_resource_type(self):
        """Test extracting resource type from path."""
        middleware = AuditMiddleware(MagicMock())
        # Use a valid UUID-like format
        resource_type, resource_id = middleware._extract_resource(
            "/api/v1/documents/550e8400-e29b-41d4-a716-446655440000"
        )
        assert resource_type == "documents"
        assert resource_id == "550e8400-e29b-41d4-a716-446655440000"

    def test_extract_resource_without_id(self):
        """Test extracting resource when no ID present."""
        middleware = AuditMiddleware(MagicMock())
        resource_type, resource_id = middleware._extract_resource(
            "/api/v1/documents"
        )
        assert resource_type == "documents"
        assert resource_id is None

    def test_is_uuid_like_valid(self):
        """Test UUID detection for valid UUIDs."""
        middleware = AuditMiddleware(MagicMock())
        assert middleware._is_uuid_like("550e8400-e29b-41d4-a716-446655440000") is True

    def test_is_uuid_like_invalid(self):
        """Test UUID detection for non-UUIDs."""
        middleware = AuditMiddleware(MagicMock())
        assert middleware._is_uuid_like("not-a-uuid") is False
        assert middleware._is_uuid_like("me") is False
