"""
Tests for health check module.
"""

import pytest
from unittest.mock import patch, AsyncMock, MagicMock


class TestHealthChecks:
    """Tests for individual health check functions."""

    @pytest.mark.asyncio
    async def test_check_database_healthy(self):
        """Test database health check when healthy."""
        from app.platform.health.checks import check_database, HealthStatus

        mock_session = AsyncMock()
        mock_session.execute = AsyncMock()

        # AsyncSessionLocal() returns an async context manager
        mock_ctx = AsyncMock()
        mock_ctx.__aenter__ = AsyncMock(return_value=mock_session)
        mock_ctx.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "app.platform.database.connection.AsyncSessionLocal",
            return_value=mock_ctx,
        ):
            result = await check_database()

            assert result.name == "database"
            assert result.status == HealthStatus.HEALTHY
            assert result.latency_ms is not None

    @pytest.mark.asyncio
    async def test_check_database_unhealthy(self):
        """Test database health check when unhealthy."""
        from app.platform.health.checks import check_database, HealthStatus

        # Patch to raise exception when AsyncSessionLocal is called
        with patch(
            "app.platform.database.connection.AsyncSessionLocal",
            side_effect=Exception("Connection failed"),
        ):
            result = await check_database()

            assert result.name == "database"
            assert result.status == HealthStatus.UNHEALTHY
            assert "Connection failed" in result.message

    @pytest.mark.asyncio
    async def test_check_redis_disabled(self):
        """Test Redis health check when disabled."""
        from app.platform.health.checks import check_redis, HealthStatus

        mock_settings = MagicMock()
        mock_settings.cache_enabled = False

        with patch(
            "app.platform.health.checks.get_settings",
            return_value=mock_settings,
        ):
            result = await check_redis()

            assert result.name == "redis"
            assert result.status == HealthStatus.HEALTHY
            assert result.message == "Cache disabled"

    @pytest.mark.asyncio
    async def test_check_vector_store_healthy(self):
        """Test vector store health check."""
        from app.platform.health.checks import check_vector_store, HealthStatus

        mock_store = AsyncMock()
        mock_store.health_check = AsyncMock(return_value=True)

        # Patch where the import happens (inside function)
        with patch(
            "app.platform.vector.get_vector_store",
            return_value=mock_store,
        ):
            result = await check_vector_store()

            assert result.name == "vector_store"
            assert result.status == HealthStatus.HEALTHY

    @pytest.mark.asyncio
    async def test_check_llm_provider_healthy(self):
        """Test LLM provider health check."""
        from app.platform.health.checks import check_llm_provider, HealthStatus

        mock_llm = AsyncMock()
        mock_llm.health_check = AsyncMock(return_value=True)

        mock_settings = MagicMock()
        mock_settings.llm_provider = "groq"

        # Patch where the imports happen (inside function)
        with patch(
            "app.platform.llm.get_llm_provider",
            return_value=mock_llm,
        ):
            with patch(
                "app.platform.health.checks.get_settings",
                return_value=mock_settings,
            ):
                result = await check_llm_provider()

                assert result.name == "llm_provider"
                assert result.status == HealthStatus.HEALTHY


class TestComponentHealth:
    """Tests for ComponentHealth class."""

    def test_to_dict(self):
        """Test converting to dictionary."""
        from app.platform.health.checks import ComponentHealth, HealthStatus

        health = ComponentHealth(
            name="test",
            status=HealthStatus.HEALTHY,
            latency_ms=10,
            message="All good",
        )

        data = health.to_dict()

        assert data["name"] == "test"
        assert data["status"] == "healthy"
        assert data["latency_ms"] == 10
        assert data["message"] == "All good"


class TestHealthRouter:
    """Tests for health router endpoints."""

    @pytest.mark.asyncio
    async def test_health_check_endpoint(self):
        """Test basic health check endpoint."""
        from app.platform.health.router import health_check

        result = await health_check()

        assert result["status"] == "healthy"
        assert "app" in result
        assert "timestamp" in result

    @pytest.mark.asyncio
    async def test_liveness_check_endpoint(self):
        """Test liveness probe endpoint."""
        from app.platform.health.router import liveness_check

        result = await liveness_check()

        assert result["status"] == "alive"
