"""
Health check functions for various components.

Individual health checks for each dependency.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional, Dict, Any

from app.platform.config import get_settings

logger = logging.getLogger(__name__)


class HealthStatus(str, Enum):
    """Health status values."""
    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"
    DEGRADED = "degraded"


@dataclass
class ComponentHealth:
    """Health status for a single component."""
    name: str
    status: HealthStatus
    latency_ms: Optional[int] = None
    message: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)
    checked_at: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "status": self.status.value,
            "latency_ms": self.latency_ms,
            "message": self.message,
            "details": self.details,
            "checked_at": self.checked_at.isoformat(),
        }


async def check_database() -> ComponentHealth:
    """Check database connectivity."""
    import time
    from sqlalchemy import text

    start = time.time()
    try:
        from app.platform.database.connection import AsyncSessionLocal
        from sqlalchemy import text

        async with AsyncSessionLocal() as db:
            await db.execute(text("SELECT 1"))
            # Also check if users table exists to ensure migrations/init ran
            try:
                await db.execute(text("SELECT count(*) FROM users LIMIT 1"))
            except Exception:
                raise Exception("Database connected but 'users' table missing. Initialization failed.")

            latency_ms = int((time.time() - start) * 1000)

            # Report pool metrics for connection debugging
            pool_details = {}
            try:
                from app.platform.database.connection import async_engine
                pool = async_engine.pool
                pool_details = {
                    "checked_out": pool.checkedout(),
                    "checked_in": pool.checkedin(),
                    "overflow": pool.overflow(),
                    "size": pool.size(),
                }
            except Exception:
                pass

            return ComponentHealth(
                name="database",
                status=HealthStatus.HEALTHY,
                latency_ms=latency_ms,
                details=pool_details,
            )
    except Exception as e:
        logger.error(f"Database health check failed: {e}")
        latency_ms = int((time.time() - start) * 1000)
        return ComponentHealth(
            name="database",
            status=HealthStatus.UNHEALTHY,
            latency_ms=latency_ms,
            message=str(e),
        )


async def check_redis() -> ComponentHealth:
    """Check Redis connectivity."""
    import time

    settings = get_settings()

    if not settings.cache_enabled:
        return ComponentHealth(
            name="redis",
            status=HealthStatus.HEALTHY,
            message="Cache disabled",
        )

    start = time.time()
    try:
        from app.platform.cache import get_cache

        cache = get_cache()
        # Try to ping if it's a Redis cache
        if hasattr(cache, "ping"):
            healthy = await cache.ping()
        else:
            # Memory cache is always healthy
            healthy = True

        latency_ms = int((time.time() - start) * 1000)

        return ComponentHealth(
            name="redis",
            status=HealthStatus.HEALTHY if healthy else HealthStatus.UNHEALTHY,
            latency_ms=latency_ms,
        )
    except Exception as e:
        logger.error(f"Redis health check failed: {e}")
        latency_ms = int((time.time() - start) * 1000)
        return ComponentHealth(
            name="redis",
            status=HealthStatus.UNHEALTHY,
            latency_ms=latency_ms,
            message=str(e),
        )


async def check_vector_store() -> ComponentHealth:
    """Check vector store connectivity."""
    import time

    start = time.time()
    try:
        from app.platform.vector import get_vector_store

        vector_store = get_vector_store()
        healthy = await vector_store.health_check()
        latency_ms = int((time.time() - start) * 1000)

        return ComponentHealth(
            name="vector_store",
            status=HealthStatus.HEALTHY if healthy else HealthStatus.UNHEALTHY,
            latency_ms=latency_ms,
        )
    except Exception as e:
        logger.error(f"Vector store health check failed: {e}")
        latency_ms = int((time.time() - start) * 1000)
        return ComponentHealth(
            name="vector_store",
            status=HealthStatus.UNHEALTHY,
            latency_ms=latency_ms,
            message=str(e),
        )


async def check_llm_provider() -> ComponentHealth:
    """Check LLM provider connectivity."""
    import time

    start = time.time()
    try:
        from app.platform.llm import get_llm_provider

        llm = get_llm_provider()
        healthy = await llm.health_check()
        latency_ms = int((time.time() - start) * 1000)

        settings = get_settings()

        # Report cached provider count for connection pool debugging
        provider_details: Dict[str, Any] = {"provider": settings.llm_provider}
        try:
            from app.platform.llm.factory import _provider_cache
            provider_details["cached_providers"] = len(_provider_cache)
            provider_details["cache_keys"] = list(_provider_cache.keys())
        except Exception:
            pass

        return ComponentHealth(
            name="llm_provider",
            status=HealthStatus.HEALTHY if healthy else HealthStatus.UNHEALTHY,
            latency_ms=latency_ms,
            details=provider_details,
        )
    except Exception as e:
        logger.error(f"LLM provider health check failed: {e}")
        latency_ms = int((time.time() - start) * 1000)
        return ComponentHealth(
            name="llm_provider",
            status=HealthStatus.UNHEALTHY,
            latency_ms=latency_ms,
            message=str(e),
        )


async def check_storage() -> ComponentHealth:
    """Check storage backend connectivity."""
    import time

    start = time.time()
    try:
        from app.platform.storage import get_storage_backend

        storage = get_storage_backend()
        # Simple check: list files (limited)
        await storage.list(max_results=1)
        latency_ms = int((time.time() - start) * 1000)

        settings = get_settings()
        return ComponentHealth(
            name="storage",
            status=HealthStatus.HEALTHY,
            latency_ms=latency_ms,
            details={"backend": settings.storage_backend},
        )
    except Exception as e:
        logger.error(f"Storage health check failed: {e}")
        latency_ms = int((time.time() - start) * 1000)
        return ComponentHealth(
            name="storage",
            status=HealthStatus.UNHEALTHY,
            latency_ms=latency_ms,
            message=str(e),
        )
