"""
Tests for the audit module repository.

Tests AuditLogRepository data access operations.
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.platform.database.connection import Base
from app.security.audit.models import AuditLog
from app.security.audit.repository import AuditLogRepository
from app.security.audit.schemas import AuditLogFilters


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
def audit_repo(db_session):
    """Create audit repository."""
    return AuditLogRepository(db_session)


class TestAuditLogRepository:
    """Tests for the AuditLogRepository."""

    @pytest.mark.asyncio
    async def test_create_audit_log(self, audit_repo):
        """Test creating an audit log."""
        audit_log = AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            user_id="user-123",
            action="document.created",
            resource_type="document",
            resource_id="doc-123",
        )

        result = await audit_repo.create(audit_log)

        assert result.id == audit_log.id
        assert result.org_id == "org-123"
        assert result.action == "document.created"

    @pytest.mark.asyncio
    async def test_get_by_id(self, audit_repo):
        """Test getting an audit log by ID."""
        audit_log = AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="test.action",
            resource_type="test",
        )
        await audit_repo.create(audit_log)

        result = await audit_repo.get_by_id(audit_log.id, "org-123")

        assert result is not None
        assert result.id == audit_log.id

    @pytest.mark.asyncio
    async def test_get_by_id_wrong_org(self, audit_repo):
        """Test getting audit log from wrong org returns None."""
        audit_log = AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="test.action",
            resource_type="test",
        )
        await audit_repo.create(audit_log)

        result = await audit_repo.get_by_id(audit_log.id, "org-456")

        assert result is None

    @pytest.mark.asyncio
    async def test_get_by_id_not_found(self, audit_repo):
        """Test getting non-existent audit log."""
        result = await audit_repo.get_by_id("non-existent", "org-123")

        assert result is None


class TestListLogs:
    """Tests for list_logs method."""

    @pytest.mark.asyncio
    async def test_list_logs_paginated(self, audit_repo):
        """Test listing logs with pagination."""
        for i in range(15):
            await audit_repo.create(AuditLog(
                id=str(uuid4()),
                org_id="org-123",
                action=f"action-{i}",
                resource_type="test",
            ))

        logs, total = await audit_repo.list_logs("org-123", page=1, per_page=10)

        assert len(logs) == 10
        assert total == 15

    @pytest.mark.asyncio
    async def test_list_logs_filter_by_user(self, audit_repo):
        """Test filtering logs by user ID."""
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            user_id="user-1",
            action="action-1",
            resource_type="test",
        ))
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            user_id="user-2",
            action="action-2",
            resource_type="test",
        ))

        filters = AuditLogFilters(user_id="user-1")
        logs, total = await audit_repo.list_logs("org-123", filters=filters)

        assert total == 1
        assert logs[0].user_id == "user-1"

    @pytest.mark.asyncio
    async def test_list_logs_filter_by_action(self, audit_repo):
        """Test filtering logs by action."""
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="document.created",
            resource_type="document",
        ))
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="user.updated",
            resource_type="user",
        ))

        filters = AuditLogFilters(action="document.created")
        logs, total = await audit_repo.list_logs("org-123", filters=filters)

        assert total == 1
        assert logs[0].action == "document.created"

    @pytest.mark.asyncio
    async def test_list_logs_filter_by_action_prefix(self, audit_repo):
        """Test filtering logs by action prefix with wildcard."""
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="document.created",
            resource_type="document",
        ))
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="document.updated",
            resource_type="document",
        ))
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="user.created",
            resource_type="user",
        ))

        filters = AuditLogFilters(action="document.*")
        logs, total = await audit_repo.list_logs("org-123", filters=filters)

        assert total == 2

    @pytest.mark.asyncio
    async def test_list_logs_filter_by_resource_type(self, audit_repo):
        """Test filtering logs by resource type."""
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="action-1",
            resource_type="document",
        ))
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="action-2",
            resource_type="user",
        ))

        filters = AuditLogFilters(resource_type="document")
        logs, total = await audit_repo.list_logs("org-123", filters=filters)

        assert total == 1
        assert logs[0].resource_type == "document"

    @pytest.mark.asyncio
    async def test_list_logs_filter_by_resource_id(self, audit_repo):
        """Test filtering logs by resource ID."""
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="action-1",
            resource_type="document",
            resource_id="doc-123",
        ))
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="action-2",
            resource_type="document",
            resource_id="doc-456",
        ))

        filters = AuditLogFilters(resource_id="doc-123")
        logs, total = await audit_repo.list_logs("org-123", filters=filters)

        assert total == 1
        assert logs[0].resource_id == "doc-123"

    @pytest.mark.asyncio
    async def test_list_logs_filter_by_date_range(self, audit_repo, db_session):
        """Test filtering logs by date range."""
        now = datetime.utcnow()

        # Create logs with different timestamps
        old_log = AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="old.action",
            resource_type="test",
        )
        db_session.add(old_log)
        db_session.commit()

        # Manually set timestamp to old date
        old_log.timestamp = now - timedelta(days=30)
        db_session.commit()

        new_log = AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="new.action",
            resource_type="test",
        )
        await audit_repo.create(new_log)

        filters = AuditLogFilters(start_date=now - timedelta(days=1))
        logs, total = await audit_repo.list_logs("org-123", filters=filters)

        assert total == 1
        assert logs[0].action == "new.action"

    @pytest.mark.asyncio
    async def test_list_logs_filter_by_ip(self, audit_repo):
        """Test filtering logs by IP address."""
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="action-1",
            resource_type="test",
            ip_address="192.168.1.1",
        ))
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="action-2",
            resource_type="test",
            ip_address="10.0.0.1",
        ))

        filters = AuditLogFilters(ip_address="192.168.1.1")
        logs, total = await audit_repo.list_logs("org-123", filters=filters)

        assert total == 1
        assert logs[0].ip_address == "192.168.1.1"

    @pytest.mark.asyncio
    async def test_list_logs_combined_filters(self, audit_repo):
        """Test combining multiple filters."""
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            user_id="user-1",
            action="document.created",
            resource_type="document",
        ))
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            user_id="user-1",
            action="document.deleted",
            resource_type="document",
        ))
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            user_id="user-2",
            action="document.created",
            resource_type="document",
        ))

        filters = AuditLogFilters(
            user_id="user-1",
            action="document.created",
        )
        logs, total = await audit_repo.list_logs("org-123", filters=filters)

        assert total == 1

    @pytest.mark.asyncio
    async def test_list_logs_org_isolation(self, audit_repo):
        """Test that logs are isolated by organization."""
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-1",
            action="action-1",
            resource_type="test",
        ))
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-2",
            action="action-2",
            resource_type="test",
        ))

        logs, total = await audit_repo.list_logs("org-1")

        assert total == 1
        assert logs[0].org_id == "org-1"

    @pytest.mark.asyncio
    async def test_list_logs_ordered_by_timestamp_desc(self, audit_repo, db_session):
        """Test that logs are ordered by timestamp descending."""
        for i in range(3):
            log = AuditLog(
                id=str(uuid4()),
                org_id="org-123",
                action=f"action-{i}",
                resource_type="test",
            )
            db_session.add(log)
            db_session.commit()

        logs, _ = await audit_repo.list_logs("org-123")

        # Most recent first
        for i in range(len(logs) - 1):
            assert logs[i].timestamp >= logs[i + 1].timestamp


class TestGetStats:
    """Tests for get_stats method."""

    @pytest.mark.asyncio
    async def test_stats_by_action(self, audit_repo):
        """Test statistics grouped by action."""
        for _ in range(3):
            await audit_repo.create(AuditLog(
                id=str(uuid4()),
                org_id="org-123",
                action="document.created",
                resource_type="document",
            ))
        for _ in range(2):
            await audit_repo.create(AuditLog(
                id=str(uuid4()),
                org_id="org-123",
                action="document.deleted",
                resource_type="document",
            ))

        stats = await audit_repo.get_stats("org-123")

        assert stats["total_logs"] == 5
        assert stats["logs_by_action"]["document.created"] == 3
        assert stats["logs_by_action"]["document.deleted"] == 2

    @pytest.mark.asyncio
    async def test_stats_by_user(self, audit_repo):
        """Test statistics grouped by user."""
        for _ in range(4):
            await audit_repo.create(AuditLog(
                id=str(uuid4()),
                org_id="org-123",
                user_id="user-1",
                action="test",
                resource_type="test",
            ))
        for _ in range(2):
            await audit_repo.create(AuditLog(
                id=str(uuid4()),
                org_id="org-123",
                user_id="user-2",
                action="test",
                resource_type="test",
            ))

        stats = await audit_repo.get_stats("org-123")

        assert stats["logs_by_user"]["user-1"] == 4
        assert stats["logs_by_user"]["user-2"] == 2

    @pytest.mark.asyncio
    async def test_stats_by_resource_type(self, audit_repo):
        """Test statistics grouped by resource type."""
        for _ in range(5):
            await audit_repo.create(AuditLog(
                id=str(uuid4()),
                org_id="org-123",
                action="test",
                resource_type="document",
            ))
        for _ in range(3):
            await audit_repo.create(AuditLog(
                id=str(uuid4()),
                org_id="org-123",
                action="test",
                resource_type="user",
            ))

        stats = await audit_repo.get_stats("org-123")

        assert stats["logs_by_resource_type"]["document"] == 5
        assert stats["logs_by_resource_type"]["user"] == 3


class TestExportLogs:
    """Tests for export_logs method."""

    @pytest.mark.asyncio
    async def test_export_logs(self, audit_repo):
        """Test exporting logs."""
        for i in range(5):
            await audit_repo.create(AuditLog(
                id=str(uuid4()),
                org_id="org-123",
                action=f"action-{i}",
                resource_type="test",
            ))

        logs = await audit_repo.export_logs("org-123")

        assert len(logs) == 5

    @pytest.mark.asyncio
    async def test_export_logs_with_filters(self, audit_repo):
        """Test exporting logs with filters."""
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="document.created",
            resource_type="document",
        ))
        await audit_repo.create(AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="user.created",
            resource_type="user",
        ))

        filters = AuditLogFilters(resource_type="document")
        logs = await audit_repo.export_logs("org-123", filters=filters)

        assert len(logs) == 1

    @pytest.mark.asyncio
    async def test_export_logs_limit(self, audit_repo):
        """Test export respects limit."""
        for i in range(20):
            await audit_repo.create(AuditLog(
                id=str(uuid4()),
                org_id="org-123",
                action=f"action-{i}",
                resource_type="test",
            ))

        logs = await audit_repo.export_logs("org-123", limit=10)

        assert len(logs) == 10


class TestHelperMethods:
    """Tests for helper methods."""

    @pytest.mark.asyncio
    async def test_count_by_user_and_action(self, audit_repo):
        """Test counting logs by user and action."""
        now = datetime.utcnow()

        for _ in range(3):
            await audit_repo.create(AuditLog(
                id=str(uuid4()),
                org_id="org-123",
                user_id="user-1",
                action="login.failed",
                resource_type="session",
            ))

        count = await audit_repo.count_by_user_and_action(
            "org-123", "user-1", "login.failed", now - timedelta(hours=1)
        )

        assert count == 3

    @pytest.mark.asyncio
    async def test_get_recent_logs(self, audit_repo):
        """Test getting recent logs."""
        for i in range(20):
            await audit_repo.create(AuditLog(
                id=str(uuid4()),
                org_id="org-123",
                action=f"action-{i}",
                resource_type="test",
            ))

        logs = await audit_repo.get_recent_logs("org-123", limit=5)

        assert len(logs) == 5
