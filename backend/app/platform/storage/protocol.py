"""
Storage backend protocol definition.

Defines the interface for file storage implementations.
"""

from pathlib import Path
from typing import Protocol, Optional, BinaryIO, List, TYPE_CHECKING
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class StorageFile:
    """Metadata for a stored file."""
    path: str
    size: int
    content_type: Optional[str] = None
    created_at: Optional[datetime] = None
    modified_at: Optional[datetime] = None
    etag: Optional[str] = None
    metadata: dict = field(default_factory=dict)


class IStorageBackend(Protocol):
    """
    Interface for file storage implementations.

    All storage implementations must implement these methods.
    """

    async def save(
        self,
        path: str,
        content: BinaryIO,
        content_type: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> StorageFile:
        """
        Save a file to storage.

        Args:
            path: Storage path (e.g., "documents/user123/file.pdf")
            content: File content as binary stream
            content_type: MIME type
            metadata: Additional metadata

        Returns:
            StorageFile with file information
        """
        ...

    async def save_bytes(
        self,
        path: str,
        content: bytes,
        content_type: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> StorageFile:
        """
        Save bytes to storage.

        Args:
            path: Storage path
            content: File content as bytes
            content_type: MIME type
            metadata: Additional metadata

        Returns:
            StorageFile with file information
        """
        ...

    async def read(
        self,
        path: str,
    ) -> bytes:
        """
        Read a file from storage.

        Args:
            path: Storage path

        Returns:
            File content as bytes
        """
        ...

    async def read_stream(
        self,
        path: str,
    ) -> BinaryIO:
        """
        Read a file as a stream.

        Args:
            path: Storage path

        Returns:
            File content as binary stream
        """
        ...

    async def delete(
        self,
        path: str,
    ) -> bool:
        """
        Delete a file from storage.

        Args:
            path: Storage path

        Returns:
            True if file was deleted
        """
        ...

    async def exists(
        self,
        path: str,
    ) -> bool:
        """
        Check if a file exists.

        Args:
            path: Storage path

        Returns:
            True if file exists
        """
        ...

    async def get_info(
        self,
        path: str,
    ) -> Optional[StorageFile]:
        """
        Get file metadata.

        Args:
            path: Storage path

        Returns:
            StorageFile or None if not found
        """
        ...

    async def list(
        self,
        prefix: str = "",
        max_results: int = 1000,
    ) -> List[StorageFile]:
        """
        List files with prefix.

        Args:
            prefix: Path prefix to filter
            max_results: Maximum number of results

        Returns:
            List of StorageFile objects
        """
        ...

    async def get_url(
        self,
        path: str,
        expires_in: int = 3600,
    ) -> str:
        """
        Get a URL for accessing the file.

        Args:
            path: Storage path
            expires_in: URL expiration in seconds

        Returns:
            Accessible URL
        """
        ...

    async def copy(
        self,
        source_path: str,
        dest_path: str,
    ) -> StorageFile:
        """
        Copy a file within storage.

        Args:
            source_path: Source path
            dest_path: Destination path

        Returns:
            StorageFile for the copy
        """
        ...

    async def move(
        self,
        source_path: str,
        dest_path: str,
    ) -> StorageFile:
        """
        Move a file within storage.

        Args:
            source_path: Source path
            dest_path: Destination path

        Returns:
            StorageFile for the moved file
        """
        ...

    @property
    def supports_local_path(self) -> bool:
        """
        Whether this backend supports direct local file paths.

        Returns True if get_local_path() can return a direct filesystem path
        without copying. This is True for local storage, False for S3/cloud.
        """
        ...

    def get_local_path(self, path: str) -> Path:
        """
        Get the local filesystem path for a stored file.

        Only valid if supports_local_path is True.
        For local storage, returns the actual path without copying.
        For cloud storage, raises NotImplementedError.

        Args:
            path: Storage path

        Returns:
            Absolute Path to the file on disk

        Raises:
            NotImplementedError: If storage doesn't support local paths
            NotFoundError: If file doesn't exist
        """
        ...
