"""
Tests for the audit module schemas.

Tests Pydantic validation for audit schemas.
"""

import pytest
from datetime import datetime
from pydantic import ValidationError as PydanticValidationError

from app.security.audit.schemas import (
    AuditLogCreate,
    AuditLogResponse,
    AuditLogListResponse,
    AuditLogFilters,
    AuditLogStats,
    AuditLogExport,
    ExportFormat,
    AuditContext,
)


class TestAuditLogCreate:
    """Tests for AuditLogCreate schema."""

    def test_valid_audit_log_create(self):
        """Test creating a valid audit log."""
        create = AuditLogCreate(
            action="document.created",
            resource_type="document",
            resource_id="doc-123",
            new_values={"title": "New Document"},
        )

        assert create.action == "document.created"
        assert create.resource_type == "document"
        assert create.resource_id == "doc-123"

    def test_audit_log_create_minimal(self):
        """Test creating with minimal required fields."""
        create = AuditLogCreate(
            action="test.action",
            resource_type="test",
        )

        assert create.action == "test.action"
        assert create.resource_type == "test"
        assert create.resource_id is None
        assert create.old_values is None
        assert create.new_values is None

    def test_audit_log_create_with_values(self):
        """Test creating with old and new values."""
        create = AuditLogCreate(
            action="user.updated",
            resource_type="user",
            resource_id="user-123",
            old_values={"name": "Old Name"},
            new_values={"name": "New Name"},
            extra_data={"source": "api"},
        )

        assert create.old_values == {"name": "Old Name"}
        assert create.new_values == {"name": "New Name"}
        assert create.extra_data == {"source": "api"}

    def test_audit_log_create_action_min_length(self):
        """Test action minimum length validation."""
        with pytest.raises(PydanticValidationError):
            AuditLogCreate(
                action="",
                resource_type="test",
            )

    def test_audit_log_create_action_max_length(self):
        """Test action maximum length validation."""
        with pytest.raises(PydanticValidationError):
            AuditLogCreate(
                action="a" * 101,
                resource_type="test",
            )

    def test_audit_log_create_resource_type_min_length(self):
        """Test resource_type minimum length validation."""
        with pytest.raises(PydanticValidationError):
            AuditLogCreate(
                action="test.action",
                resource_type="",
            )


class TestAuditLogResponse:
    """Tests for AuditLogResponse schema."""

    def test_valid_audit_log_response(self):
        """Test creating a valid audit log response."""
        response = AuditLogResponse(
            id="log-123",
            org_id="org-123",
            user_id="user-123",
            action="document.created",
            resource_type="document",
            resource_id="doc-123",
            timestamp=datetime.utcnow(),
        )

        assert response.id == "log-123"
        assert response.org_id == "org-123"
        assert response.action == "document.created"

    def test_audit_log_response_optional_fields(self):
        """Test response with optional fields."""
        response = AuditLogResponse(
            id="log-123",
            org_id="org-123",
            action="test.action",
            resource_type="test",
            timestamp=datetime.utcnow(),
        )

        assert response.user_id is None
        assert response.resource_id is None
        assert response.old_values is None
        assert response.new_values is None

    def test_audit_log_response_from_attributes(self):
        """Test response with from_attributes config."""
        class MockLog:
            id = "log-123"
            org_id = "org-123"
            user_id = "user-123"
            action = "test.action"
            resource_type = "test"
            resource_id = None
            old_values = None
            new_values = None
            ip_address = "127.0.0.1"
            user_agent = None
            request_id = None
            endpoint = None
            method = None
            status_code = None
            timestamp = datetime.utcnow()
            extra_data = None

        response = AuditLogResponse.model_validate(MockLog())
        assert response.id == "log-123"


class TestAuditLogListResponse:
    """Tests for AuditLogListResponse schema."""

    def test_valid_list_response(self):
        """Test creating a valid list response."""
        response = AuditLogListResponse(
            id="log-123",
            user_id="user-123",
            action="document.created",
            resource_type="document",
            resource_id="doc-123",
            ip_address="127.0.0.1",
            timestamp=datetime.utcnow(),
        )

        assert response.id == "log-123"
        assert response.action == "document.created"


class TestAuditLogFilters:
    """Tests for AuditLogFilters schema."""

    def test_empty_filters(self):
        """Test creating empty filters."""
        filters = AuditLogFilters()

        assert filters.user_id is None
        assert filters.action is None
        assert filters.resource_type is None
        assert filters.start_date is None
        assert filters.end_date is None

    def test_partial_filters(self):
        """Test creating filters with some fields."""
        filters = AuditLogFilters(
            user_id="user-123",
            action="document.*",
            resource_type="document",
        )

        assert filters.user_id == "user-123"
        assert filters.action == "document.*"
        assert filters.resource_type == "document"

    def test_date_range_filters(self):
        """Test creating filters with date range."""
        start = datetime(2024, 1, 1)
        end = datetime(2024, 12, 31)

        filters = AuditLogFilters(
            start_date=start,
            end_date=end,
        )

        assert filters.start_date == start
        assert filters.end_date == end

    def test_filters_extra_fields_forbidden(self):
        """Test that extra fields are rejected."""
        with pytest.raises(PydanticValidationError):
            AuditLogFilters(
                user_id="user-123",
                extra_field="value",
            )

    def test_filters_with_ip_and_request_id(self):
        """Test filters with IP and request ID."""
        filters = AuditLogFilters(
            ip_address="192.168.1.1",
            request_id="req-123",
        )

        assert filters.ip_address == "192.168.1.1"
        assert filters.request_id == "req-123"


class TestAuditLogStats:
    """Tests for AuditLogStats schema."""

    def test_valid_stats(self):
        """Test creating valid statistics."""
        stats = AuditLogStats(
            total_logs=100,
            logs_by_action={"document.created": 50, "document.deleted": 50},
            logs_by_resource_type={"document": 100},
            logs_by_user={"user-123": 60, "user-456": 40},
            date_range={"start": "2024-01-01", "end": "2024-12-31"},
        )

        assert stats.total_logs == 100
        assert stats.logs_by_action["document.created"] == 50

    def test_empty_stats(self):
        """Test creating empty statistics."""
        stats = AuditLogStats(
            total_logs=0,
        )

        assert stats.total_logs == 0
        assert stats.logs_by_action == {}
        assert stats.logs_by_resource_type == {}


class TestAuditLogExport:
    """Tests for AuditLogExport schema."""

    def test_default_export(self):
        """Test default export settings."""
        export = AuditLogExport()

        assert export.format == ExportFormat.CSV
        assert export.filters is None
        assert export.include_sensitive is False

    def test_json_export(self):
        """Test JSON export format."""
        export = AuditLogExport(
            format=ExportFormat.JSON,
            include_sensitive=True,
        )

        assert export.format == ExportFormat.JSON
        assert export.include_sensitive is True

    def test_export_with_filters(self):
        """Test export with filters."""
        filters = AuditLogFilters(user_id="user-123")

        export = AuditLogExport(
            format=ExportFormat.CSV,
            filters=filters,
        )

        assert export.filters is not None
        assert export.filters.user_id == "user-123"


class TestExportFormat:
    """Tests for ExportFormat enum."""

    def test_csv_format(self):
        """Test CSV format value."""
        assert ExportFormat.CSV.value == "csv"

    def test_json_format(self):
        """Test JSON format value."""
        assert ExportFormat.JSON.value == "json"


class TestAuditContext:
    """Tests for AuditContext schema."""

    def test_full_context(self):
        """Test creating full audit context."""
        context = AuditContext(
            user_id="user-123",
            org_id="org-123",
            ip_address="127.0.0.1",
            user_agent="Mozilla/5.0",
            request_id="req-123",
            endpoint="/api/v1/documents",
            method="POST",
        )

        assert context.user_id == "user-123"
        assert context.org_id == "org-123"
        assert context.ip_address == "127.0.0.1"

    def test_empty_context(self):
        """Test creating empty audit context."""
        context = AuditContext()

        assert context.user_id is None
        assert context.org_id is None
        assert context.ip_address is None

    def test_partial_context(self):
        """Test creating partial audit context."""
        context = AuditContext(
            ip_address="192.168.1.1",
            request_id="req-456",
        )

        assert context.ip_address == "192.168.1.1"
        assert context.request_id == "req-456"
        assert context.user_id is None
