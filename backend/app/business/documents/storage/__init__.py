"""
Storage management for documents module.

Provides high-level storage operations for document files,
abstracting the underlying storage backend.
"""

from app.business.documents.storage.manager import DocumentStorageManager

__all__ = ["DocumentStorageManager"]
