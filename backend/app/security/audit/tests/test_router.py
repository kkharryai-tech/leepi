"""
Tests for the audit module router.

Tests FastAPI endpoints for audit.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from fastapi.testclient import TestClient
from fastapi import FastAPI
from datetime import datetime

from app.security.audit.router import router, get_audit_service
from app.identity.auth.dependencies import get_current_user
from app.security.audit.models import AuditLog
from app.security.audit.schemas import AuditLogStats


# Shared mock user for auth override — matches org_id in test URLs
_MOCK_USER = MagicMock()
_MOCK_USER.id = "user-123"
_MOCK_USER.org_id = "org-123"


@pytest.fixture
def app():
    """Create test FastAPI app."""
    app = FastAPI()
    app.include_router(router)
    return app


@pytest.fixture
def mock_service():
    """Create mock audit service."""
    return AsyncMock()


def create_mock_audit_log():
    """Create a mock AuditLog object."""
    log = MagicMock(spec=AuditLog)
    log.id = "log-123"
    log.org_id = "org-123"
    log.user_id = "user-123"
    log.action = "document.created"
    log.resource_type = "document"
    log.resource_id = "doc-123"
    log.old_values = None
    log.new_values = None
    log.ip_address = "127.0.0.1"
    log.user_agent = None
    log.request_id = None
    log.endpoint = None
    log.method = None
    log.status_code = None
    log.timestamp = datetime.utcnow()
    log.extra_data = None
    return log


class TestListAuditLogs:
    """Tests for GET /organizations/{org_id}/audit-logs endpoint."""

    def test_list_audit_logs_requires_auth(self, app):
        """Test that listing logs requires authentication."""
        client = TestClient(app)
        response = client.get("/api/v1/organizations/org-123/audit-logs")
        assert response.status_code == 401

    def test_list_audit_logs_success(self, app, mock_service):
        """Test listing audit logs successfully."""
        mock_log = create_mock_audit_log()
        mock_service.get_logs.return_value = ([mock_log], 1)

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_audit_service] = override_service

        client = TestClient(app)
        response = client.get("/api/v1/organizations/org-123/audit-logs")

        assert response.status_code == 200
        data = response.json()
        assert "items" in data
        assert data["total"] == 1

        # Clean up
        app.dependency_overrides.clear()

    def test_list_audit_logs_with_filters(self, app, mock_service):
        """Test listing logs with filter parameters."""
        mock_service.get_logs.return_value = ([], 0)

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_audit_service] = override_service

        client = TestClient(app)
        response = client.get(
            "/api/v1/organizations/org-123/audit-logs",
            params={
                "user_id": "user-456",
                "action": "document.*",
                "resource_type": "document",
            },
        )

        assert response.status_code == 200
        mock_service.get_logs.assert_called_once()

        app.dependency_overrides.clear()

    def test_list_audit_logs_pagination(self, app, mock_service):
        """Test pagination parameters."""
        mock_service.get_logs.return_value = ([], 0)

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_audit_service] = override_service

        client = TestClient(app)
        response = client.get(
            "/api/v1/organizations/org-123/audit-logs",
            params={"page": 2, "per_page": 25},
        )

        assert response.status_code == 200

        app.dependency_overrides.clear()


class TestGetAuditStats:
    """Tests for GET /organizations/{org_id}/audit-logs/stats endpoint."""

    def test_get_stats_success(self, app, mock_service):
        """Test getting audit statistics."""
        mock_service.get_stats.return_value = AuditLogStats(
            total_logs=100,
            logs_by_action={"document.created": 50},
            logs_by_resource_type={"document": 100},
            logs_by_user={},
            date_range={},
        )

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_audit_service] = override_service

        client = TestClient(app)
        response = client.get("/api/v1/organizations/org-123/audit-logs/stats")

        assert response.status_code == 200
        data = response.json()
        assert data["total_logs"] == 100

        app.dependency_overrides.clear()

    def test_get_stats_with_filters(self, app, mock_service):
        """Test getting stats with filters."""
        mock_service.get_stats.return_value = AuditLogStats(
            total_logs=50,
        )

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_audit_service] = override_service

        client = TestClient(app)
        response = client.get(
            "/api/v1/organizations/org-123/audit-logs/stats",
            params={"user_id": "user-456"},
        )

        assert response.status_code == 200

        app.dependency_overrides.clear()


class TestExportAuditLogs:
    """Tests for GET /organizations/{org_id}/audit-logs/export endpoint."""

    def test_export_csv(self, app, mock_service):
        """Test exporting logs as CSV."""
        mock_service.export_logs.return_value = b"id,action\nlog-1,test"

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_audit_service] = override_service

        client = TestClient(app)
        response = client.get(
            "/api/v1/organizations/org-123/audit-logs/export",
            params={"format": "csv"},
        )

        assert response.status_code == 200
        assert "text/csv" in response.headers["content-type"]
        assert "attachment" in response.headers["content-disposition"]

        app.dependency_overrides.clear()

    def test_export_json(self, app, mock_service):
        """Test exporting logs as JSON."""
        mock_service.export_logs.return_value = b'[{"id": "log-1"}]'

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_audit_service] = override_service

        client = TestClient(app)
        response = client.get(
            "/api/v1/organizations/org-123/audit-logs/export",
            params={"format": "json"},
        )

        assert response.status_code == 200
        assert "application/json" in response.headers["content-type"]

        app.dependency_overrides.clear()

    def test_export_with_sensitive_data(self, app, mock_service):
        """Test exporting with sensitive data flag."""
        mock_service.export_logs.return_value = b"data"

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_audit_service] = override_service

        client = TestClient(app)
        response = client.get(
            "/api/v1/organizations/org-123/audit-logs/export",
            params={"include_sensitive": True},
        )

        assert response.status_code == 200
        mock_service.export_logs.assert_called_once()

        app.dependency_overrides.clear()


class TestGetAuditLog:
    """Tests for GET /organizations/{org_id}/audit-logs/{log_id} endpoint."""

    def test_get_audit_log_success(self, app, mock_service):
        """Test getting a specific audit log."""
        mock_log = create_mock_audit_log()
        mock_service.get_log.return_value = mock_log

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_audit_service] = override_service

        client = TestClient(app)
        response = client.get("/api/v1/organizations/org-123/audit-logs/log-123")

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "log-123"

        app.dependency_overrides.clear()

    def test_get_audit_log_not_found(self, app, mock_service):
        """Test getting non-existent audit log."""
        from app.platform.exceptions import NotFoundError

        mock_service.get_log.side_effect = NotFoundError("AuditLog", "non-existent")

        async def override_auth():
            return _MOCK_USER

        def override_service():
            return mock_service

        app.dependency_overrides[get_current_user] = override_auth
        app.dependency_overrides[get_audit_service] = override_service

        client = TestClient(app)
        response = client.get(
            "/api/v1/organizations/org-123/audit-logs/non-existent"
        )

        assert response.status_code == 404

        app.dependency_overrides.clear()
