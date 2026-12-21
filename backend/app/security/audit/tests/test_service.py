"""
Tests for the audit module service.

Comprehensive tests for AuditService business logic.
Target: 40+ tests
"""

import pytest
import json
from unittest.mock import AsyncMock, MagicMock
from datetime import datetime

from app.security.audit.models import AuditLog
from app.security.audit.schemas import (
    AuditLogFilters,
    AuditLogCreate,
    ExportFormat,
    AuditContext,
)
from app.security.audit.service import AuditService
from app.security.audit.events import AuditLogCreated, AuditExportRequested


@pytest.fixture
def mock_audit_repo():
    """Create mocked audit repository."""
    return AsyncMock()


@pytest.fixture
def mock_event_bus():
    """Create mocked event bus."""
    return MagicMock()


@pytest.fixture
def audit_service(mock_audit_repo, mock_event_bus):
    """Create AuditService with mocked dependencies."""
    return AuditService(
        audit_repo=mock_audit_repo,
        event_bus=mock_event_bus,
    )


def create_mock_audit_log(
    log_id="log-123",
    org_id="org-123",
    user_id="user-123",
    action="test.action",
    resource_type="test",
    resource_id=None,
):
    """Create a mock AuditLog object."""
    log = MagicMock(spec=AuditLog)
    log.id = log_id
    log.org_id = org_id
    log.user_id = user_id
    log.action = action
    log.resource_type = resource_type
    log.resource_id = resource_id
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


class TestLogAudit:
    """Tests for log method."""

    @pytest.mark.asyncio
    async def test_log_creates_entry(
        self, audit_service, mock_audit_repo, mock_event_bus
    ):
        """Test that log creates an audit entry."""
        mock_audit_repo.create.return_value = create_mock_audit_log()

        result = await audit_service.log(
            org_id="org-123",
            user_id="user-123",
            action="document.created",
            resource_type="document",
            resource_id="doc-123",
        )

        assert result is not None
        mock_audit_repo.create.assert_called_once()

    @pytest.mark.asyncio
    async def test_log_captures_old_values(
        self, audit_service, mock_audit_repo
    ):
        """Test that log captures old values."""
        mock_audit_repo.create.return_value = create_mock_audit_log()

        await audit_service.log(
            org_id="org-123",
            user_id="user-123",
            action="document.updated",
            resource_type="document",
            resource_id="doc-123",
            old_values={"title": "Old Title"},
        )

        call_args = mock_audit_repo.create.call_args[0][0]
        assert call_args.old_values == {"title": "Old Title"}

    @pytest.mark.asyncio
    async def test_log_captures_new_values(
        self, audit_service, mock_audit_repo
    ):
        """Test that log captures new values."""
        mock_audit_repo.create.return_value = create_mock_audit_log()

        await audit_service.log(
            org_id="org-123",
            user_id="user-123",
            action="document.created",
            resource_type="document",
            new_values={"title": "New Document"},
        )

        call_args = mock_audit_repo.create.call_args[0][0]
        assert call_args.new_values == {"title": "New Document"}

    @pytest.mark.asyncio
    async def test_log_captures_ip_address(
        self, audit_service, mock_audit_repo
    ):
        """Test that log captures IP address from context."""
        mock_audit_repo.create.return_value = create_mock_audit_log()

        context = AuditContext(ip_address="192.168.1.1")

        await audit_service.log(
            org_id="org-123",
            user_id="user-123",
            action="test.action",
            resource_type="test",
            context=context,
        )

        call_args = mock_audit_repo.create.call_args[0][0]
        assert call_args.ip_address == "192.168.1.1"

    @pytest.mark.asyncio
    async def test_log_captures_user_agent(
        self, audit_service, mock_audit_repo
    ):
        """Test that log captures user agent from context."""
        mock_audit_repo.create.return_value = create_mock_audit_log()

        context = AuditContext(user_agent="Mozilla/5.0")

        await audit_service.log(
            org_id="org-123",
            user_id="user-123",
            action="test.action",
            resource_type="test",
            context=context,
        )

        call_args = mock_audit_repo.create.call_args[0][0]
        assert call_args.user_agent == "Mozilla/5.0"

    @pytest.mark.asyncio
    async def test_log_captures_request_id(
        self, audit_service, mock_audit_repo
    ):
        """Test that log captures request ID from context."""
        mock_audit_repo.create.return_value = create_mock_audit_log()

        context = AuditContext(request_id="req-123")

        await audit_service.log(
            org_id="org-123",
            user_id="user-123",
            action="test.action",
            resource_type="test",
            context=context,
        )

        call_args = mock_audit_repo.create.call_args[0][0]
        assert call_args.request_id == "req-123"

    @pytest.mark.asyncio
    async def test_log_captures_extra_data(
        self, audit_service, mock_audit_repo
    ):
        """Test that log captures extra_data."""
        mock_audit_repo.create.return_value = create_mock_audit_log()

        await audit_service.log(
            org_id="org-123",
            user_id="user-123",
            action="test.action",
            resource_type="test",
            extra_data={"source": "api", "version": "1.0"},
        )

        call_args = mock_audit_repo.create.call_args[0][0]
        assert call_args.extra_data == {"source": "api", "version": "1.0"}

    @pytest.mark.asyncio
    async def test_log_with_null_old_values(
        self, audit_service, mock_audit_repo
    ):
        """Test log with null old values (create operations)."""
        mock_audit_repo.create.return_value = create_mock_audit_log()

        await audit_service.log(
            org_id="org-123",
            user_id="user-123",
            action="document.created",
            resource_type="document",
            old_values=None,
            new_values={"title": "New"},
        )

        call_args = mock_audit_repo.create.call_args[0][0]
        assert call_args.old_values is None

    @pytest.mark.asyncio
    async def test_log_with_null_new_values(
        self, audit_service, mock_audit_repo
    ):
        """Test log with null new values (delete operations)."""
        mock_audit_repo.create.return_value = create_mock_audit_log()

        await audit_service.log(
            org_id="org-123",
            user_id="user-123",
            action="document.deleted",
            resource_type="document",
            old_values={"title": "Deleted"},
            new_values=None,
        )

        call_args = mock_audit_repo.create.call_args[0][0]
        assert call_args.new_values is None

    @pytest.mark.asyncio
    async def test_log_emits_event(
        self, audit_service, mock_audit_repo, mock_event_bus
    ):
        """Test that log emits AuditLogCreated event."""
        mock_audit_repo.create.return_value = create_mock_audit_log()

        await audit_service.log(
            org_id="org-123",
            user_id="user-123",
            action="document.created",
            resource_type="document",
        )

        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, AuditLogCreated)


class TestGetLogs:
    """Tests for get_logs method."""

    @pytest.mark.asyncio
    async def test_get_logs_paginated(
        self, audit_service, mock_audit_repo
    ):
        """Test getting paginated logs."""
        logs = [create_mock_audit_log() for _ in range(5)]
        mock_audit_repo.list_logs.return_value = (logs, 15)

        result, total = await audit_service.get_logs("org-123", page=1, per_page=5)

        assert len(result) == 5
        assert total == 15

    @pytest.mark.asyncio
    async def test_get_logs_filter_by_user(
        self, audit_service, mock_audit_repo
    ):
        """Test filtering logs by user."""
        mock_audit_repo.list_logs.return_value = ([], 0)

        filters = AuditLogFilters(user_id="user-123")
        await audit_service.get_logs("org-123", filters=filters)

        mock_audit_repo.list_logs.assert_called_with("org-123", filters, 1, 50)

    @pytest.mark.asyncio
    async def test_get_logs_filter_by_action(
        self, audit_service, mock_audit_repo
    ):
        """Test filtering logs by action."""
        mock_audit_repo.list_logs.return_value = ([], 0)

        filters = AuditLogFilters(action="document.*")
        await audit_service.get_logs("org-123", filters=filters)

        mock_audit_repo.list_logs.assert_called()

    @pytest.mark.asyncio
    async def test_get_logs_filter_by_resource_type(
        self, audit_service, mock_audit_repo
    ):
        """Test filtering logs by resource type."""
        mock_audit_repo.list_logs.return_value = ([], 0)

        filters = AuditLogFilters(resource_type="document")
        await audit_service.get_logs("org-123", filters=filters)

        mock_audit_repo.list_logs.assert_called()

    @pytest.mark.asyncio
    async def test_get_logs_filter_by_date_range(
        self, audit_service, mock_audit_repo
    ):
        """Test filtering logs by date range."""
        mock_audit_repo.list_logs.return_value = ([], 0)

        filters = AuditLogFilters(
            start_date=datetime(2024, 1, 1),
            end_date=datetime(2024, 12, 31),
        )
        await audit_service.get_logs("org-123", filters=filters)

        mock_audit_repo.list_logs.assert_called()

    @pytest.mark.asyncio
    async def test_get_logs_filter_by_ip(
        self, audit_service, mock_audit_repo
    ):
        """Test filtering logs by IP address."""
        mock_audit_repo.list_logs.return_value = ([], 0)

        filters = AuditLogFilters(ip_address="192.168.1.1")
        await audit_service.get_logs("org-123", filters=filters)

        mock_audit_repo.list_logs.assert_called()

    @pytest.mark.asyncio
    async def test_get_logs_combined_filters(
        self, audit_service, mock_audit_repo
    ):
        """Test combining multiple filters."""
        mock_audit_repo.list_logs.return_value = ([], 0)

        filters = AuditLogFilters(
            user_id="user-123",
            action="document.created",
            resource_type="document",
        )
        await audit_service.get_logs("org-123", filters=filters)

        mock_audit_repo.list_logs.assert_called()

    @pytest.mark.asyncio
    async def test_get_logs_org_isolation(
        self, audit_service, mock_audit_repo
    ):
        """Test that logs are isolated by org."""
        mock_audit_repo.list_logs.return_value = ([], 0)

        await audit_service.get_logs("org-123")

        call_args = mock_audit_repo.list_logs.call_args
        assert call_args[0][0] == "org-123"


class TestGetLog:
    """Tests for get_log method."""

    @pytest.mark.asyncio
    async def test_get_log_success(
        self, audit_service, mock_audit_repo
    ):
        """Test getting a specific log."""
        log = create_mock_audit_log()
        mock_audit_repo.get_by_id.return_value = log

        result = await audit_service.get_log("log-123", "org-123")

        assert result == log

    @pytest.mark.asyncio
    async def test_get_log_not_found(
        self, audit_service, mock_audit_repo
    ):
        """Test getting non-existent log raises NotFoundError."""
        mock_audit_repo.get_by_id.return_value = None

        from app.platform.exceptions import NotFoundError
        with pytest.raises(NotFoundError):
            await audit_service.get_log("non-existent", "org-123")


class TestExportLogs:
    """Tests for export_logs method."""

    @pytest.mark.asyncio
    async def test_export_csv_format(
        self, audit_service, mock_audit_repo, mock_event_bus
    ):
        """Test exporting logs as CSV."""
        logs = [create_mock_audit_log()]
        mock_audit_repo.export_logs.return_value = logs

        result = await audit_service.export_logs(
            "org-123",
            format=ExportFormat.CSV,
        )

        assert isinstance(result, bytes)
        content = result.decode("utf-8")
        assert "id" in content
        assert "action" in content

    @pytest.mark.asyncio
    async def test_export_json_format(
        self, audit_service, mock_audit_repo, mock_event_bus
    ):
        """Test exporting logs as JSON."""
        logs = [create_mock_audit_log()]
        mock_audit_repo.export_logs.return_value = logs

        result = await audit_service.export_logs(
            "org-123",
            format=ExportFormat.JSON,
        )

        assert isinstance(result, bytes)
        data = json.loads(result.decode("utf-8"))
        assert isinstance(data, list)

    @pytest.mark.asyncio
    async def test_export_with_filters(
        self, audit_service, mock_audit_repo, mock_event_bus
    ):
        """Test exporting logs with filters."""
        mock_audit_repo.export_logs.return_value = []

        filters = AuditLogFilters(user_id="user-123")
        await audit_service.export_logs(
            "org-123",
            filters=filters,
        )

        mock_audit_repo.export_logs.assert_called_with("org-123", filters)

    @pytest.mark.asyncio
    async def test_export_large_dataset(
        self, audit_service, mock_audit_repo, mock_event_bus
    ):
        """Test exporting large dataset."""
        logs = [create_mock_audit_log(log_id=f"log-{i}") for i in range(100)]
        mock_audit_repo.export_logs.return_value = logs

        result = await audit_service.export_logs("org-123")

        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_export_emits_event(
        self, audit_service, mock_audit_repo, mock_event_bus
    ):
        """Test that export emits AuditExportRequested event."""
        mock_audit_repo.export_logs.return_value = []

        await audit_service.export_logs(
            "org-123",
            requested_by="user-123",
        )

        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, AuditExportRequested)


class TestGetStats:
    """Tests for get_stats method."""

    @pytest.mark.asyncio
    async def test_stats_by_action(
        self, audit_service, mock_audit_repo
    ):
        """Test getting statistics by action."""
        mock_audit_repo.get_stats.return_value = {
            "total_logs": 100,
            "logs_by_action": {"document.created": 50, "document.deleted": 50},
            "logs_by_resource_type": {},
            "logs_by_user": {},
            "logs_over_time": [],
            "date_range": {},
        }

        result = await audit_service.get_stats("org-123")

        assert result.total_logs == 100
        assert result.logs_by_action["document.created"] == 50

    @pytest.mark.asyncio
    async def test_stats_by_user(
        self, audit_service, mock_audit_repo
    ):
        """Test getting statistics by user."""
        mock_audit_repo.get_stats.return_value = {
            "total_logs": 100,
            "logs_by_action": {},
            "logs_by_resource_type": {},
            "logs_by_user": {"user-1": 60, "user-2": 40},
            "logs_over_time": [],
            "date_range": {},
        }

        result = await audit_service.get_stats("org-123")

        assert result.logs_by_user["user-1"] == 60

    @pytest.mark.asyncio
    async def test_stats_by_resource_type(
        self, audit_service, mock_audit_repo
    ):
        """Test getting statistics by resource type."""
        mock_audit_repo.get_stats.return_value = {
            "total_logs": 100,
            "logs_by_action": {},
            "logs_by_resource_type": {"document": 70, "user": 30},
            "logs_by_user": {},
            "logs_over_time": [],
            "date_range": {},
        }

        result = await audit_service.get_stats("org-123")

        assert result.logs_by_resource_type["document"] == 70


class TestLogFromCreate:
    """Tests for log_from_create method."""

    @pytest.mark.asyncio
    async def test_log_from_create(
        self, audit_service, mock_audit_repo
    ):
        """Test creating log from AuditLogCreate schema."""
        mock_audit_repo.create.return_value = create_mock_audit_log()

        data = AuditLogCreate(
            action="document.created",
            resource_type="document",
            resource_id="doc-123",
            new_values={"title": "New Doc"},
        )

        result = await audit_service.log_from_create(
            org_id="org-123",
            user_id="user-123",
            data=data,
        )

        assert result is not None
        call_args = mock_audit_repo.create.call_args[0][0]
        assert call_args.action == "document.created"
