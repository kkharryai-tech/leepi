"""
Tests for the audit module models.

Tests AuditLog SQLAlchemy model.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.platform.database.connection import Base
from app.security.audit.models import AuditLog


@pytest.fixture(scope="function")
def db_session():
    """Create a test database session."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    yield session
    session.close()


class TestAuditLogModel:
    """Tests for the AuditLog model."""

    def test_audit_log_creation(self, db_session):
        """Test creating an audit log with required fields."""
        audit_log = AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            user_id="user-123",
            action="document.created",
            resource_type="document",
            resource_id="doc-123",
        )

        db_session.add(audit_log)
        db_session.commit()

        assert audit_log.id is not None
        assert audit_log.org_id == "org-123"
        assert audit_log.user_id == "user-123"
        assert audit_log.action == "document.created"
        assert audit_log.resource_type == "document"
        assert audit_log.resource_id == "doc-123"
        assert audit_log.timestamp is not None

    def test_audit_log_with_all_fields(self, db_session):
        """Test creating an audit log with all optional fields."""
        audit_log = AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            user_id="user-123",
            action="document.updated",
            resource_type="document",
            resource_id="doc-123",
            old_values={"title": "Old Title"},
            new_values={"title": "New Title"},
            ip_address="192.168.1.1",
            user_agent="Mozilla/5.0",
            request_id="req-123",
            endpoint="/api/v1/documents/doc-123",
            method="PATCH",
            status_code="200",
            extra_data={"source": "api"},
        )

        db_session.add(audit_log)
        db_session.commit()

        assert audit_log.old_values == {"title": "Old Title"}
        assert audit_log.new_values == {"title": "New Title"}
        assert audit_log.ip_address == "192.168.1.1"
        assert audit_log.user_agent == "Mozilla/5.0"
        assert audit_log.request_id == "req-123"
        assert audit_log.endpoint == "/api/v1/documents/doc-123"
        assert audit_log.method == "PATCH"
        assert audit_log.status_code == "200"
        assert audit_log.extra_data == {"source": "api"}

    def test_audit_log_without_user_id(self, db_session):
        """Test audit log for system actions (no user)."""
        audit_log = AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            user_id=None,  # System action
            action="system.maintenance",
            resource_type="system",
        )

        db_session.add(audit_log)
        db_session.commit()

        assert audit_log.user_id is None

    def test_audit_log_without_resource_id(self, db_session):
        """Test audit log without specific resource ID."""
        audit_log = AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            user_id="user-123",
            action="user.logged_in",
            resource_type="session",
            resource_id=None,
        )

        db_session.add(audit_log)
        db_session.commit()

        assert audit_log.resource_id is None

    def test_audit_log_to_dict(self, db_session):
        """Test to_dict method returns correct dictionary."""
        audit_log = AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            user_id="user-123",
            action="document.created",
            resource_type="document",
            resource_id="doc-123",
            ip_address="127.0.0.1",
            old_values={"key": "old"},
            new_values={"key": "new"},
        )

        db_session.add(audit_log)
        db_session.commit()

        result = audit_log.to_dict()

        assert result["id"] == audit_log.id
        assert result["org_id"] == "org-123"
        assert result["user_id"] == "user-123"
        assert result["action"] == "document.created"
        assert result["resource_type"] == "document"
        assert result["resource_id"] == "doc-123"
        assert result["ip_address"] == "127.0.0.1"
        assert result["old_values"] == {"key": "old"}
        assert result["new_values"] == {"key": "new"}
        assert "timestamp" in result

    def test_audit_log_to_csv_row(self, db_session):
        """Test to_csv_row method returns string values."""
        audit_log = AuditLog(
            id="log-123",
            org_id="org-123",
            user_id="user-123",
            action="document.created",
            resource_type="document",
            resource_id="doc-123",
            ip_address="127.0.0.1",
        )

        db_session.add(audit_log)
        db_session.commit()

        result = audit_log.to_csv_row()

        assert result["id"] == "log-123"
        assert result["org_id"] == "org-123"
        assert result["user_id"] == "user-123"
        assert result["action"] == "document.created"
        assert isinstance(result["timestamp"], str)

    def test_audit_log_to_csv_row_empty_optionals(self, db_session):
        """Test to_csv_row handles None values."""
        audit_log = AuditLog(
            id="log-123",
            org_id="org-123",
            user_id=None,
            action="system.action",
            resource_type="system",
            resource_id=None,
            ip_address=None,
        )

        db_session.add(audit_log)
        db_session.commit()

        result = audit_log.to_csv_row()

        assert result["user_id"] == ""
        assert result["resource_id"] == ""
        assert result["ip_address"] == ""

    def test_audit_log_repr(self, db_session):
        """Test __repr__ method returns expected string."""
        audit_log = AuditLog(
            id="log-123",
            org_id="org-123",
            action="document.created",
            resource_type="document",
            resource_id="doc-456",
        )

        result = repr(audit_log)

        assert "log-123" in result
        assert "org-123" in result
        assert "document.created" in result
        assert "document:doc-456" in result

    def test_audit_log_extra_data_default(self, db_session):
        """Test that extra_data defaults to empty dict."""
        audit_log = AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="test.action",
            resource_type="test",
        )

        db_session.add(audit_log)
        db_session.commit()

        # extra_data should be empty dict or None
        assert audit_log.extra_data is None or audit_log.extra_data == {}

    def test_audit_log_complex_values(self, db_session):
        """Test storing complex JSON values."""
        complex_old = {
            "permissions": ["read", "write"],
            "settings": {"theme": "dark"},
            "count": 42,
        }
        complex_new = {
            "permissions": ["read", "write", "delete"],
            "settings": {"theme": "light"},
            "count": 43,
        }

        audit_log = AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            user_id="user-123",
            action="user.permissions.updated",
            resource_type="user",
            resource_id="user-456",
            old_values=complex_old,
            new_values=complex_new,
        )

        db_session.add(audit_log)
        db_session.commit()

        # Reload from database
        db_session.refresh(audit_log)

        assert audit_log.old_values == complex_old
        assert audit_log.new_values == complex_new

    def test_audit_log_ipv6_address(self, db_session):
        """Test storing IPv6 addresses."""
        audit_log = AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="test.action",
            resource_type="test",
            ip_address="2001:0db8:85a3:0000:0000:8a2e:0370:7334",
        )

        db_session.add(audit_log)
        db_session.commit()

        assert audit_log.ip_address == "2001:0db8:85a3:0000:0000:8a2e:0370:7334"

    def test_audit_log_long_user_agent(self, db_session):
        """Test storing long user agent strings."""
        long_user_agent = (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/91.0.4472.114 Safari/537.36"
        )

        audit_log = AuditLog(
            id=str(uuid4()),
            org_id="org-123",
            action="test.action",
            resource_type="test",
            user_agent=long_user_agent,
        )

        db_session.add(audit_log)
        db_session.commit()

        assert audit_log.user_agent == long_user_agent
