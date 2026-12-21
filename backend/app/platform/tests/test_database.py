"""
Tests for database module.
"""

import pytest
from datetime import datetime
from unittest.mock import patch, MagicMock, AsyncMock


class TestDatabaseConnection:
    """Tests for database connection."""

    @pytest.mark.asyncio
    async def test_get_db_yields_session(self):
        """Test that get_db yields an async database session."""
        from app.platform.database.connection import get_db

        mock_session = AsyncMock()

        # AsyncSessionLocal() returns an async context manager
        mock_ctx = AsyncMock()
        mock_ctx.__aenter__ = AsyncMock(return_value=mock_session)
        mock_ctx.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "app.platform.database.connection.AsyncSessionLocal",
            return_value=mock_ctx,
        ):
            gen = get_db()
            session = await gen.__anext__()

            assert session is not None
            assert session is mock_session

            # Clean up — exhaust the generator
            try:
                await gen.__anext__()
            except StopAsyncIteration:
                pass

    def test_get_db_context_manager(self):
        """Test get_db_context context manager."""
        from app.platform.database.connection import get_db_context

        mock_session = MagicMock()

        with patch(
            "app.platform.database.connection.SessionLocal",
            return_value=mock_session,
        ):
            with get_db_context() as session:
                assert session is not None
                assert session is mock_session

    def test_sync_engine_uses_psycopg2_driver_explicitly(self):
        """Sync engine must name its driver, not inherit SQLAlchemy's default.

        SQLAlchemy's default postgresql:// driver moved to psycopg v3, but the
        images install psycopg2-binary, so a bare URL crashed the worker on
        import with ModuleNotFoundError: No module named 'psycopg'.
        """
        from app.platform.database.connection import engine

        assert engine.url.drivername == "postgresql+psycopg2"

    def test_async_engine_uses_asyncpg_driver_explicitly(self):
        """Async engine must name asyncpg for the same reason."""
        from app.platform.database.connection import async_engine

        assert async_engine.url.drivername == "postgresql+asyncpg"


class TestBaseModels:
    """Tests for base model mixins."""

    def test_timestamp_mixin(self):
        """Test TimestampMixin fields."""
        from app.platform.database.base_model import TimestampMixin

        assert hasattr(TimestampMixin, "created_at")
        assert hasattr(TimestampMixin, "updated_at")

    def test_soft_delete_mixin(self):
        """Test SoftDeleteMixin methods."""
        from app.platform.database.base_model import SoftDeleteMixin

        class TestModel(SoftDeleteMixin):
            is_deleted = False
            deleted_at = None
            deleted_by_id = None

        model = TestModel()

        # Test soft_delete
        model.soft_delete(user_id="user123")
        assert model.is_deleted is True
        assert model.deleted_at is not None
        assert model.deleted_by_id == "user123"

        # Test restore
        model.restore()
        assert model.is_deleted is False
        assert model.deleted_at is None
        assert model.deleted_by_id is None

    def test_audit_mixin(self):
        """Test AuditMixin methods."""
        from app.platform.database.base_model import AuditMixin

        class TestModel(AuditMixin):
            version = 1
            updated_by_id = None

        model = TestModel()

        # Test increment_version
        model.increment_version(user_id="user123")
        assert model.version == 2
        assert model.updated_by_id == "user123"

    def test_tenant_aware_mixin(self):
        """Test TenantAwareMixin fields."""
        from app.platform.database.base_model import TenantAwareMixin

        # Check that org_id is a declared attribute
        assert hasattr(TenantAwareMixin, "org_id")
        assert hasattr(TenantAwareMixin, "created_by_id")
