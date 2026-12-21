"""
Health check API endpoints.

Provides standard health check endpoints for monitoring.
"""

import asyncio
from datetime import datetime
from typing import Dict, Any, List

from fastapi import APIRouter, Depends, Response, status

from app.identity.auth.dependencies import get_current_user, CurrentUser

from app.platform.config import get_settings
from app.platform.health.checks import (
    check_database,
    check_redis,
    check_vector_store,
    check_llm_provider,
    check_storage,
    HealthStatus,
    ComponentHealth,
)

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check() -> Dict[str, Any]:
    """
    Basic health check endpoint.

    Returns OK if the application is running.
    """
    settings = get_settings()
    return {
        "status": "healthy",
        "app": settings.app_name,
        "environment": settings.environment,
        "timestamp": datetime.utcnow().isoformat(),
    }


@router.get("/health/live")
async def liveness_check() -> Dict[str, str]:
    """
    Kubernetes liveness probe.

    Returns 200 if the application process is running.
    Used to determine if the container needs to be restarted.
    """
    return {"status": "alive"}


_READINESS_CHECKS = [
    ("database", check_database),
    ("redis", check_redis),
    ("vector_store", check_vector_store),
    ("llm_provider", check_llm_provider),
]


@router.get("/health/ready")
async def readiness_check(response: Response) -> Dict[str, Any]:
    """
    Kubernetes readiness probe.

    Returns 200 if the application is ready to receive traffic.
    Checks all critical dependencies.
    """
    results = await asyncio.gather(
        *[fn() for _, fn in _READINESS_CHECKS],
        return_exceptions=True,
    )

    components = []
    all_healthy = True

    for (name, _), result in zip(_READINESS_CHECKS, results):
        if isinstance(result, Exception):
            components.append({
                "name": name,
                "status": "unhealthy",
                "error": str(result),
            })
            all_healthy = False
        else:
            components.append(result.to_dict())
            if result.status != HealthStatus.HEALTHY:
                all_healthy = False

    overall_status = HealthStatus.HEALTHY if all_healthy else HealthStatus.UNHEALTHY

    if not all_healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return {
        "status": overall_status.value,
        "timestamp": datetime.utcnow().isoformat(),
        "components": components,
    }


@router.get("/health/detailed")
async def detailed_health_check(response: Response) -> Dict[str, Any]:
    """
    Detailed health check with all component information.

    Returns comprehensive health information for debugging.
    """
    settings = get_settings()

    _detailed_checks = [
        *_READINESS_CHECKS,
        ("storage", check_storage),
    ]

    results = await asyncio.gather(
        *[fn() for _, fn in _detailed_checks],
        return_exceptions=True,
    )

    components = []
    healthy_count = 0
    unhealthy_count = 0

    for (name, _), result in zip(_detailed_checks, results):
        if isinstance(result, Exception):
            components.append({
                "name": name,
                "status": "unhealthy",
                "error": str(result),
            })
            unhealthy_count += 1
        else:
            components.append(result.to_dict())
            if result.status == HealthStatus.HEALTHY:
                healthy_count += 1
            else:
                unhealthy_count += 1

    # Determine overall status
    if unhealthy_count == 0:
        overall_status = HealthStatus.HEALTHY
    elif healthy_count > 0:
        overall_status = HealthStatus.DEGRADED
        response.status_code = status.HTTP_200_OK  # Still operational
    else:
        overall_status = HealthStatus.UNHEALTHY
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return {
        "status": overall_status.value,
        "app": settings.app_name,
        "version": "1.0.0",
        "timestamp": datetime.utcnow().isoformat(),
        "summary": {
            "total": len(components),
            "healthy": healthy_count,
            "unhealthy": unhealthy_count,
        },
        "components": components,
    }


@router.get("/health/dependencies")
async def check_dependencies(
    current_user: CurrentUser,
) -> Dict[str, Any]:
    """
    Check status of critical dependencies.

    Verifies if required libraries are installed and importable.
    Requires authentication.
    """
    results = {}

    # Check PyMuPDF
    try:
        import fitz
        results["pymupdf"] = {"status": "installed", "version": fitz.__version__}
    except ImportError:
        results["pymupdf"] = {"status": "missing"}
    except Exception:
        results["pymupdf"] = {"status": "error"}

    # Check pypdf
    try:
        import pypdf
        results["pypdf"] = {"status": "installed", "version": pypdf.__version__}
    except ImportError:
        results["pypdf"] = {"status": "missing"}
    except Exception:
        results["pypdf"] = {"status": "error"}

    # Check Pillow
    try:
        import PIL
        from PIL import Image
        results["pillow"] = {"status": "installed", "version": PIL.__version__}
    except ImportError:
        results["pillow"] = {"status": "missing"}
    except Exception:
        results["pillow"] = {"status": "error"}

    # Check OpenPyXL
    try:
        import openpyxl
        results["openpyxl"] = {"status": "installed", "version": openpyxl.__version__}
    except ImportError:
        results["openpyxl"] = {"status": "missing"}
    except Exception:
        results["openpyxl"] = {"status": "error"}

    return {
        "timestamp": datetime.utcnow().isoformat(),
        "dependencies": results
    }
