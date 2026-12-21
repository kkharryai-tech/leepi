"""Storage module for Leepi.ai."""

from app.platform.storage.protocol import IStorageBackend, StorageFile
from app.platform.storage.local import LocalStorage
from app.platform.storage.s3 import S3Storage
from app.platform.storage.factory import get_storage_backend

__all__ = [
    "IStorageBackend",
    "StorageFile",
    "LocalStorage",
    "S3Storage",
    "get_storage_backend",
]
