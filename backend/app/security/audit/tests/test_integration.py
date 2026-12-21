"""
Integration tests for the audit module.

End-to-end tests covering the full audit workflow.
"""

import pytest
from uuid import uuid4
from datetime import datetime, timedelta

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.platform.database.connection import Base
from app.security.audit.models import AuditLog
from app.security.audit.repository import AuditLogRepository
from app.security.audit.service import AuditService
from app.security.audit.schemas import AuditLogFilters, AuditContext, ExportFormat


@pytest.fixture(scope="function")
def db_session():
    """Create a test database session."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    yield session
    session.close()


@pytest.fixture
def audit_service(db_session):
    """Create audit service with real repository."""
    return AuditService(audit_repo=AuditLogRepository(db_session))


class TestAuditLogging:
    """Integration tests for audit logging."""

    @pytest.mark.asyncio
    async def test_log_and_retrieve(self, audit_service):
        """Test logging and retrieving an audit entry."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        # Log an action
        log = await audit_service.log(
            org_id=org_id,
            user_id=user_id,
            action="document.created",
            resource_type="document",
            resource_id="doc-123",
            new_values={"title": "Test Document"},
        )

        assert log is not None
        assert log.action == "document.created"

        # Retrieve it
        retrieved = await audit_service.get_log(log.id, org_id)
        assert retrieved.id == log.id
        assert retrieved.new_values == {"title": "Test Document"}

    @pytest.mark.asyncio
    async def test_log_with_context(self, audit_service):
        """Test logging with full context information."""
        org_id = str(uuid4())

        context = AuditContext(
            user_id="user-123",
            org_id=org_id,
            ip_address="192.168.1.1",
            user_agent="Mozilla/5.0",
            request_id="req-123",
            endpoint="/api/v1/documents",
            method="POST",
        )

        log = await audit_service.log(
            org_id=org_id,
            user_id="user-123",
            action="document.created",
            resource_type="document",
            context=context,
        )

        assert log.ip_address == "192.168.1.1"
        assert log.user_agent == "Mozilla/5.0"
        assert log.request_id == "req-123"

    @pytest.mark.asyncio
    async def test_log_update_with_diff(self, audit_service):
        """Test logging an update with before/after values."""
        org_id = str(uuid4())

        log = await audit_service.log(
            org_id=org_id,
            user_id="user-123",
            action="document.updated",
            resource_type="document",
            resource_id="doc-123",
            old_values={"title": "Old Title", "status": "draft"},
            new_values={"title": "New Title", "status": "published"},
        )

        assert log.old_values == {"title": "Old Title", "status": "draft"}
        assert log.new_values == {"title": "New Title", "status": "published"}


class TestAuditFiltering:
    """Integration tests for audit log filtering."""

    @pytest.mark.asyncio
    async def test_filter_by_user(self, audit_service):
        """Test filtering logs by user."""
        org_id = str(uuid4())

        # Create logs for different users
        for i in range(3):
            await audit_service.log(
                org_id=org_id,
                user_id="user-1",
                action=f"action-{i}",
                resource_type="test",
            )

        for i in range(2):
            await audit_service.log(
                org_id=org_id,
                user_id="user-2",
                action=f"action-{i}",
                resource_type="test",
            )

        filters = AuditLogFilters(user_id="user-1")
        logs, total = await audit_service.get_logs(org_id, filters=filters)

        assert total == 3

    @pytest.mark.asyncio
    async def test_filter_by_action_prefix(self, audit_service):
        """Test filtering logs by action prefix."""
        org_id = str(uuid4())

        await audit_service.log(
            org_id=org_id, user_id="user-1",
            action="document.created", resource_type="document",
        )
        await audit_service.log(
            org_id=org_id, user_id="user-1",
            action="document.updated", resource_type="document",
        )
        await audit_service.log(
            org_id=org_id, user_id="user-1",
            action="user.created", resource_type="user",
        )

        filters = AuditLogFilters(action="document.*")
        logs, total = await audit_service.get_logs(org_id, filters=filters)

        assert total == 2

    @pytest.mark.asyncio
    async def test_filter_combined(self, audit_service):
        """Test combining multiple filters."""
        org_id = str(uuid4())

        await audit_service.log(
            org_id=org_id, user_id="user-1",
            action="document.created", resource_type="document",
        )
        await audit_service.log(
            org_id=org_id, user_id="user-1",
            action="document.deleted", resource_type="document",
        )
        await audit_service.log(
            org_id=org_id, user_id="user-2",
            action="document.created", resource_type="document",
        )

        filters = AuditLogFilters(user_id="user-1", action="document.created")
        logs, total = await audit_service.get_logs(org_id, filters=filters)

        assert total == 1


class TestAuditStats:
    """Integration tests for audit statistics."""

    @pytest.mark.asyncio
    async def test_stats_aggregation(self, audit_service):
        """Test statistics aggregation."""
        org_id = str(uuid4())

        # Create various logs
        for _ in range(5):
            await audit_service.log(
                org_id=org_id, user_id="user-1",
                action="document.created", resource_type="document",
            )

        for _ in range(3):
            await audit_service.log(
                org_id=org_id, user_id="user-2",
                action="document.deleted", resource_type="document",
            )

        for _ in range(2):
            await audit_service.log(
                org_id=org_id, user_id="user-1",
                action="user.updated", resource_type="user",
            )

        stats = await audit_service.get_stats(org_id)

        assert stats.total_logs == 10
        assert stats.logs_by_action["document.created"] == 5
        assert stats.logs_by_action["document.deleted"] == 3
        assert stats.logs_by_resource_type["document"] == 8
        assert stats.logs_by_resource_type["user"] == 2


class TestAuditExport:
    """Integration tests for audit export."""

    @pytest.mark.asyncio
    async def test_export_csv(self, audit_service):
        """Test exporting logs as CSV."""
        org_id = str(uuid4())

        for i in range(3):
            await audit_service.log(
                org_id=org_id, user_id="user-1",
                action=f"action-{i}", resource_type="test",
            )

        data = await audit_service.export_logs(org_id, format=ExportFormat.CSV)

        content = data.decode("utf-8")
        lines = content.strip().split("\n")

        # Header + 3 data rows
        assert len(lines) == 4
        assert "id" in lines[0]
        assert "action" in lines[0]

    @pytest.mark.asyncio
    async def test_export_json(self, audit_service):
        """Test exporting logs as JSON."""
        org_id = str(uuid4())

        for i in range(3):
            await audit_service.log(
                org_id=org_id, user_id="user-1",
                action=f"action-{i}", resource_type="test",
            )

        data = await audit_service.export_logs(org_id, format=ExportFormat.JSON)

        import json
        logs = json.loads(data.decode("utf-8"))

        assert len(logs) == 3

    @pytest.mark.asyncio
    async def test_export_with_filters(self, audit_service):
        """Test exporting with filters applied."""
        org_id = str(uuid4())

        await audit_service.log(
            org_id=org_id, user_id="user-1",
            action="document.created", resource_type="document",
        )
        await audit_service.log(
            org_id=org_id, user_id="user-2",
            action="user.created", resource_type="user",
        )

        filters = AuditLogFilters(user_id="user-1")
        data = await audit_service.export_logs(
            org_id, filters=filters, format=ExportFormat.JSON
        )

        import json
        logs = json.loads(data.decode("utf-8"))

        assert len(logs) == 1
        assert logs[0]["user_id"] == "user-1"


class TestOrgIsolation:
    """Integration tests for organization isolation."""

    @pytest.mark.asyncio
    async def test_logs_isolated_by_org(self, audit_service):
        """Test that logs are isolated by organization."""
        org1_id = str(uuid4())
        org2_id = str(uuid4())

        # Create logs in both orgs
        for i in range(3):
            await audit_service.log(
                org_id=org1_id, user_id="user-1",
                action=f"action-{i}", resource_type="test",
            )

        for i in range(5):
            await audit_service.log(
                org_id=org2_id, user_id="user-2",
                action=f"action-{i}", resource_type="test",
            )

        # Each org should only see its own logs
        logs1, total1 = await audit_service.get_logs(org1_id)
        logs2, total2 = await audit_service.get_logs(org2_id)

        assert total1 == 3
        assert total2 == 5

    @pytest.mark.asyncio
    async def test_get_log_wrong_org(self, audit_service):
        """Test that logs from other orgs are not accessible."""
        org1_id = str(uuid4())
        org2_id = str(uuid4())

        log = await audit_service.log(
            org_id=org1_id, user_id="user-1",
            action="test", resource_type="test",
        )

        from app.platform.exceptions import NotFoundError
        with pytest.raises(NotFoundError):
            await audit_service.get_log(log.id, org2_id)


class TestPagination:
    """Integration tests for pagination."""

    @pytest.mark.asyncio
    async def test_pagination(self, audit_service):
        """Test log pagination."""
        org_id = str(uuid4())

        # Create 25 logs
        for i in range(25):
            await audit_service.log(
                org_id=org_id, user_id="user-1",
                action=f"action-{i}", resource_type="test",
            )

        # Get first page
        logs, total = await audit_service.get_logs(org_id, page=1, per_page=10)
        assert len(logs) == 10
        assert total == 25

        # Get second page
        logs, total = await audit_service.get_logs(org_id, page=2, per_page=10)
        assert len(logs) == 10

        # Get third page (partial)
        logs, total = await audit_service.get_logs(org_id, page=3, per_page=10)
        assert len(logs) == 5

    @pytest.mark.asyncio
    async def test_logs_ordered_newest_first(self, audit_service, db_session):
        """Test that logs are ordered by timestamp descending."""
        org_id = str(uuid4())

        # Create logs
        for i in range(5):
            await audit_service.log(
                org_id=org_id, user_id="user-1",
                action=f"action-{i}", resource_type="test",
            )

        logs, _ = await audit_service.get_logs(org_id)

        # Most recent should be first
        for i in range(len(logs) - 1):
            assert logs[i].timestamp >= logs[i + 1].timestamp
