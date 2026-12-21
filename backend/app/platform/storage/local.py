"""
Local filesystem storage implementation.

Development storage backend using local filesystem.
"""

import aiofiles
import aiofiles.os
import asyncio
import logging
import mimetypes
import os
import shutil
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, List, Optional

from app.platform.storage.protocol import StorageFile
from app.platform.exceptions import NotFoundError

logger = logging.getLogger(__name__)


class LocalStorage:
    """
    Local filesystem storage implementation.

    Features:
    - Async file operations
    - Directory creation
    - File metadata
    """

    def __init__(
        self,
        base_path: str = "./uploads",
    ):
        """
        Initialize local storage.

        Args:
            base_path: Base directory for file storage
        """
        self._base_path = Path(base_path).resolve()
        self._ensure_base_path()

    def _ensure_base_path(self) -> None:
        """Ensure base directory exists."""
        self._base_path.mkdir(parents=True, exist_ok=True)

    def _get_full_path(self, path: str) -> Path:
        """Get full filesystem path."""
        # Normalize and sanitize path
        clean_path = path.lstrip("/").replace("..", "")
        full_path = (self._base_path / clean_path).resolve()

        # Security check: ensure path is within base directory
        if not str(full_path).startswith(str(self._base_path)):
            raise ValueError(f"Path {path} is outside storage directory")

        return full_path

    async def save(
        self,
        path: str,
        content: BinaryIO,
        content_type: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> StorageFile:
        """Save a file to storage."""
        full_path = self._get_full_path(path)
        full_path.parent.mkdir(parents=True, exist_ok=True)

        # Read content and save
        data = content.read()
        async with aiofiles.open(full_path, "wb") as f:
            await f.write(data)

        logger.debug(f"Saved file to {full_path}")

        return StorageFile(
            path=path,
            size=len(data),
            content_type=content_type or mimetypes.guess_type(path)[0],
            created_at=datetime.utcnow(),
            modified_at=datetime.utcnow(),
            metadata=metadata or {},
        )

    async def save_bytes(
        self,
        path: str,
        content: bytes,
        content_type: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> StorageFile:
        """Save bytes to storage."""
        return await self.save(
            path=path,
            content=BytesIO(content),
            content_type=content_type,
            metadata=metadata,
        )

    async def read(
        self,
        path: str,
    ) -> bytes:
        """Read a file from storage."""
        full_path = self._get_full_path(path)

        if not full_path.exists():
            raise NotFoundError("File", path)

        async with aiofiles.open(full_path, "rb") as f:
            return await f.read()

    async def read_stream(
        self,
        path: str,
    ) -> BinaryIO:
        """Read a file as a stream."""
        content = await self.read(path)
        return BytesIO(content)

    async def delete(
        self,
        path: str,
    ) -> bool:
        """Delete a file from storage."""
        full_path = self._get_full_path(path)

        if not full_path.exists():
            return False

        try:
            await aiofiles.os.remove(full_path)
            logger.debug(f"Deleted file {full_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete {full_path}: {e}")
            return False

    async def exists(
        self,
        path: str,
    ) -> bool:
        """Check if a file exists."""
        full_path = self._get_full_path(path)
        return full_path.exists() and full_path.is_file()

    async def get_info(
        self,
        path: str,
    ) -> Optional[StorageFile]:
        """Get file metadata."""
        full_path = self._get_full_path(path)

        if not full_path.exists():
            return None

        stat = full_path.stat()
        return StorageFile(
            path=path,
            size=stat.st_size,
            content_type=mimetypes.guess_type(path)[0],
            created_at=datetime.fromtimestamp(stat.st_ctime),
            modified_at=datetime.fromtimestamp(stat.st_mtime),
        )

    async def list(
        self,
        prefix: str = "",
        max_results: int = 1000,
    ) -> List[StorageFile]:
        """List files with prefix."""
        base = self._get_full_path(prefix) if prefix else self._base_path
        files = []

        if not base.exists():
            return files

        # If prefix points to a directory
        search_dir = base if base.is_dir() else base.parent

        for item in search_dir.rglob("*"):
            if item.is_file():
                rel_path = str(item.relative_to(self._base_path))

                # Filter by prefix if prefix was a file pattern
                if prefix and not base.is_dir() and not rel_path.startswith(prefix):
                    continue

                stat = item.stat()
                files.append(
                    StorageFile(
                        path=rel_path,
                        size=stat.st_size,
                        content_type=mimetypes.guess_type(rel_path)[0],
                        created_at=datetime.fromtimestamp(stat.st_ctime),
                        modified_at=datetime.fromtimestamp(stat.st_mtime),
                    )
                )

                if len(files) >= max_results:
                    break

        return files

    async def get_url(
        self,
        path: str,
        expires_in: int = 3600,
    ) -> str:
        """
        Get a URL for accessing the file.

        For local storage, returns a file:// URL.
        In production, this would be handled by a web server.
        """
        full_path = self._get_full_path(path)
        return f"file://{full_path}"

    async def copy(
        self,
        source_path: str,
        dest_path: str,
    ) -> StorageFile:
        """Copy a file within storage."""
        return await asyncio.to_thread(self._copy_sync, source_path, dest_path)

    def _copy_sync(self, source_path: str, dest_path: str) -> StorageFile:
        """Synchronous copy (runs in thread pool)."""
        source = self._get_full_path(source_path)
        dest = self._get_full_path(dest_path)

        if not source.exists():
            raise NotFoundError("File", source_path)

        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)

        stat = dest.stat()
        return StorageFile(
            path=dest_path,
            size=stat.st_size,
            content_type=mimetypes.guess_type(dest_path)[0],
            created_at=datetime.fromtimestamp(stat.st_ctime),
            modified_at=datetime.fromtimestamp(stat.st_mtime),
        )

    async def move(
        self,
        source_path: str,
        dest_path: str,
    ) -> StorageFile:
        """Move a file within storage."""
        return await asyncio.to_thread(self._move_sync, source_path, dest_path)

    def _move_sync(self, source_path: str, dest_path: str) -> StorageFile:
        """Synchronous move (runs in thread pool)."""
        source = self._get_full_path(source_path)
        dest = self._get_full_path(dest_path)

        if not source.exists():
            raise NotFoundError("File", source_path)

        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(dest))

        stat = dest.stat()
        return StorageFile(
            path=dest_path,
            size=stat.st_size,
            content_type=mimetypes.guess_type(dest_path)[0],
            created_at=datetime.fromtimestamp(stat.st_ctime),
            modified_at=datetime.fromtimestamp(stat.st_mtime),
        )

    @property
    def supports_local_path(self) -> bool:
        """
        LocalStorage supports direct file paths without copying.

        Returns:
            True - files are stored on local filesystem
        """
        return True

    def get_local_path(self, storage_path: str) -> Path:
        """
        Get the actual filesystem path for a stored file.

        For local storage, returns the real path without copying.
        This avoids the overhead of reading file content into memory
        and writing it to a temp file.

        Args:
            storage_path: Path in storage (e.g., "documents/org_id/2026/01/doc_id/file.pdf")

        Returns:
            Absolute Path to the file on disk

        Raises:
            NotFoundError: If file doesn't exist
        """
        full_path = self._get_full_path(storage_path)

        if not full_path.exists():
            raise NotFoundError("File", storage_path)

        return full_path
