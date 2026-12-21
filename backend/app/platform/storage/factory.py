"""
Storage backend factory.

Creates the appropriate storage backend based on configuration.
"""

import logging
from functools import lru_cache
from typing import Optional

from app.platform.config import get_settings
from app.platform.storage.protocol import IStorageBackend
from app.platform.storage.local import LocalStorage
from app.platform.storage.s3 import S3Storage

logger = logging.getLogger(__name__)


def get_storage_backend(
    backend: Optional[str] = None,
    **kwargs,
) -> IStorageBackend:
    """
    Factory function to get the appropriate storage backend.

    Args:
        backend: Backend name override (local, s3)
        **kwargs: Additional backend-specific arguments

    Returns:
        Configured storage backend instance
    """
    settings = get_settings()
    backend_name = backend or settings.storage_backend

    logger.debug(f"Creating storage backend: {backend_name}")

    if backend_name == "local":
        return LocalStorage(
            base_path=kwargs.get("base_path", settings.storage_path),
        )

    elif backend_name == "s3":
        return S3Storage(
            bucket=kwargs.get("bucket", settings.s3_bucket),
            region=kwargs.get("region", settings.s3_region),
            access_key=kwargs.get("access_key", settings.s3_access_key),
            secret_key=kwargs.get("secret_key", settings.s3_secret_key),
            endpoint_url=kwargs.get("endpoint_url", settings.s3_endpoint_url),
        )

    else:
        raise ValueError(f"Unknown storage backend: {backend_name}")


@lru_cache
def get_default_storage_backend() -> IStorageBackend:
    """
    Get cached default storage backend.

    Use this for the most common case of needing a single
    storage backend instance throughout the application.
    """
    return get_storage_backend()
