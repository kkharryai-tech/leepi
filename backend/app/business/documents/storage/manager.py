"""
Document storage manager.

Provides high-level storage operations for document files,
including organization by tenant, file naming, and path management.
"""

from pathlib import Path
from typing import Optional, BinaryIO
from uuid import uuid4
from datetime import datetime
import hashlib
import mimetypes
import os

from app.platform.logging import get_logger
from app.platform.storage.protocol import IStorageBackend, StorageFile
from app.platform.exceptions import ProcessingError

logger = get_logger(__name__)


class DocumentStorageManager:
    """
    High-level storage manager for documents.

    Handles:
    - File path generation and organization
    - File upload with deduplication support
    - File retrieval and deletion
    - Temporary file management
    """

    def __init__(
        self,
        storage_backend: IStorageBackend,
        base_path: str = "documents",
    ):
        """
        Initialize storage manager.

        Args:
            storage_backend: Storage backend implementation (local, S3, etc.)
            base_path: Base path for all document storage
        """
        self.storage = storage_backend
        self.base_path = base_path

    def _generate_storage_path(
        self,
        org_id: str,
        filename: str,
        document_id: Optional[str] = None,
    ) -> str:
        """
        Generate a storage path for a document.

        Path format: {base_path}/{org_id}/{year}/{month}/{document_id}/{filename}

        Args:
            org_id: Organization ID
            filename: Original filename
            document_id: Optional document ID (generated if not provided)

        Returns:
            Full storage path
        """
        now = datetime.utcnow()
        doc_id = document_id or str(uuid4())

        # Sanitize filename
        safe_filename = self._sanitize_filename(filename)

        path = f"{self.base_path}/{org_id}/{now.year}/{now.month:02d}/{doc_id}/{safe_filename}"

        return path

    def _sanitize_filename(self, filename: str) -> str:
        """
        Sanitize a filename for safe storage.

        Args:
            filename: Original filename

        Returns:
            Sanitized filename safe for S3/R2 metadata headers (ASCII-only)
        """
        import re
        import unicodedata

        # Remove path components
        filename = Path(filename).name

        # Normalize Unicode (NFKD: decompose + compatibility, e.g. é → e + combining accent)
        filename = unicodedata.normalize("NFKD", filename)

        # Strip non-ASCII (handles en-dash, em-dash, smart quotes, accented chars)
        filename = filename.encode("ascii", "ignore").decode("ascii")

        # Replace problematic characters (keep only word chars, dots, hyphens)
        filename = re.sub(r'[^\w.\-]', '_', filename)

        # Collapse multiple underscores
        filename = re.sub(r'_+', '_', filename)

        # Strip leading/trailing underscores and dots
        filename = filename.strip('_.')

        # Fallback if empty after sanitization
        if not filename:
            filename = "untitled"

        # Limit length
        max_length = 255
        if len(filename) > max_length:
            name, ext = filename.rsplit('.', 1) if '.' in filename else (filename, '')
            name = name[:max_length - len(ext) - 1]
            filename = f"{name}.{ext}" if ext else name

        return filename

    async def save_file(
        self,
        file: BinaryIO,
        org_id: str,
        filename: str,
        document_id: Optional[str] = None,
        content_type: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> tuple[str, StorageFile]:
        """
        Save a file to storage.

        Args:
            file: File content as binary stream
            org_id: Organization ID
            filename: Original filename
            document_id: Optional document ID
            content_type: MIME type (detected if not provided)
            metadata: Additional metadata to store

        Returns:
            Tuple of (storage_path, StorageFile)
        """
        # Generate storage path
        storage_path = self._generate_storage_path(org_id, filename, document_id)

        # Detect content type if not provided
        if content_type is None:
            content_type, _ = mimetypes.guess_type(filename)
            content_type = content_type or "application/octet-stream"

        # Build metadata
        file_metadata = metadata or {}
        file_metadata.update({
            "org_id": org_id,
            "original_filename": filename,
            "upload_time": datetime.utcnow().isoformat(),
        })

        logger.info(
            "Saving document to storage",
            org_id=org_id,
            filename=filename,
            storage_path=storage_path,
            content_type=content_type,
        )

        try:
            storage_file = await self.storage.save(
                path=storage_path,
                content=file,
                content_type=content_type,
                metadata=file_metadata,
            )

            logger.info(
                "Document saved successfully",
                storage_path=storage_path,
                size=storage_file.size,
            )

            return storage_path, storage_file

        except Exception as e:
            logger.exception("Failed to save document", storage_path=storage_path)
            raise ProcessingError(
                f"Failed to save document: {e}",
                stage="storage",
            )

    async def save_bytes(
        self,
        content: bytes,
        org_id: str,
        filename: str,
        document_id: Optional[str] = None,
        content_type: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> tuple[str, StorageFile]:
        """
        Save bytes to storage.

        Args:
            content: File content as bytes
            org_id: Organization ID
            filename: Original filename
            document_id: Optional document ID
            content_type: MIME type
            metadata: Additional metadata

        Returns:
            Tuple of (storage_path, StorageFile)
        """
        storage_path = self._generate_storage_path(org_id, filename, document_id)

        if content_type is None:
            content_type, _ = mimetypes.guess_type(filename)
            content_type = content_type or "application/octet-stream"

        file_metadata = metadata or {}
        file_metadata.update({
            "org_id": org_id,
            "original_filename": filename,
            "upload_time": datetime.utcnow().isoformat(),
        })

        logger.info("Saving document bytes", storage_path=storage_path)

        try:
            storage_file = await self.storage.save_bytes(
                path=storage_path,
                content=content,
                content_type=content_type,
                metadata=file_metadata,
            )

            logger.info(
                "Document saved to storage successfully",
                storage_path=storage_path,
                file_size=storage_file.size,
            )
            return storage_path, storage_file

        except Exception as e:
            logger.exception("Failed to save document bytes")
            raise ProcessingError(
                f"Failed to save document: {e}",
                stage="storage",
            )

    async def read_file(self, storage_path: str) -> bytes:
        """
        Read a file from storage.

        Args:
            storage_path: Path to the file in storage

        Returns:
            File content as bytes
        """
        logger.debug("Reading document from storage", storage_path=storage_path)

        try:
            return await self.storage.read(storage_path)
        except Exception as e:
            logger.exception("Failed to read document")
            raise ProcessingError(
                f"Failed to read document: {e}",
                stage="storage",
            )

    async def read_file_stream(self, storage_path: str) -> BinaryIO:
        """
        Read a file from storage as a stream.

        Args:
            storage_path: Path to the file

        Returns:
            Binary stream
        """
        try:
            return await self.storage.read_stream(storage_path)
        except Exception as e:
            logger.exception("Failed to read document stream")
            raise ProcessingError(
                f"Failed to read document: {e}",
                stage="storage",
            )

    async def delete_file(self, storage_path: str) -> bool:
        """
        Delete a file from storage.

        Args:
            storage_path: Path to the file

        Returns:
            True if deleted successfully
        """
        logger.info("Deleting document from storage", storage_path=storage_path)

        try:
            return await self.storage.delete(storage_path)
        except Exception as e:
            logger.exception("Failed to delete document")
            raise ProcessingError(
                f"Failed to delete document: {e}",
                stage="storage",
            )

    async def file_exists(self, storage_path: str) -> bool:
        """
        Check if a file exists in storage.

        Args:
            storage_path: Path to check

        Returns:
            True if file exists
        """
        try:
            return await self.storage.exists(storage_path)
        except Exception:
            return False

    async def get_file_info(self, storage_path: str) -> Optional[StorageFile]:
        """
        Get file metadata.

        Args:
            storage_path: Path to the file

        Returns:
            StorageFile with metadata or None if not found
        """
        try:
            return await self.storage.get_info(storage_path)
        except Exception:
            return None

    async def get_download_url(
        self,
        storage_path: str,
        expires_in: int = 3600,
    ) -> str:
        """
        Get a temporary download URL for a file.

        Args:
            storage_path: Path to the file
            expires_in: URL expiration in seconds

        Returns:
            Download URL
        """
        try:
            return await self.storage.get_url(storage_path, expires_in)
        except Exception as e:
            logger.exception("Failed to generate download URL")
            raise ProcessingError(
                f"Failed to generate download URL: {e}",
                stage="storage",
            )

    async def copy_file(
        self,
        source_path: str,
        dest_org_id: str,
        dest_filename: str,
        dest_document_id: Optional[str] = None,
    ) -> tuple[str, StorageFile]:
        """
        Copy a file to a new location.

        Args:
            source_path: Source file path
            dest_org_id: Destination organization ID
            dest_filename: Destination filename
            dest_document_id: Optional destination document ID

        Returns:
            Tuple of (new_storage_path, StorageFile)
        """
        dest_path = self._generate_storage_path(
            dest_org_id, dest_filename, dest_document_id
        )

        try:
            storage_file = await self.storage.copy(source_path, dest_path)
            return dest_path, storage_file
        except Exception as e:
            logger.exception("Failed to copy document")
            raise ProcessingError(
                f"Failed to copy document: {e}",
                stage="storage",
            )

    @staticmethod
    def compute_file_hash(content: bytes) -> str:
        """
        Compute SHA256 hash of file content.

        Args:
            content: File content

        Returns:
            Hex-encoded hash string
        """
        return hashlib.sha256(content).hexdigest()

    async def get_temp_path(
        self,
        storage_path: str,
        temp_dir: Optional[Path] = None,
    ) -> tuple[Path, bool]:
        """
        Get a local file path for processing.

        For local storage: returns the actual file path (no copy needed).
        For cloud storage: downloads to temp file.

        Args:
            storage_path: Path in storage
            temp_dir: Optional temp directory (only used for cloud storage)

        Returns:
            Tuple of (path, is_temp_copy):
            - path: Path to file on local disk
            - is_temp_copy: True if a temp file was created (needs cleanup),
                           False if returning direct path (no cleanup needed)
        """
        # Optimization: For local storage, return direct path (no copy needed)
        # This avoids reading the entire file into memory and writing it again
        if hasattr(self.storage, 'supports_local_path') and self.storage.supports_local_path:
            return self.storage.get_local_path(storage_path), False

        # Cloud storage: must download to temp file
        import tempfile

        # Read content from cloud storage
        content = await self.read_file(storage_path)

        # Get filename from path
        filename = Path(storage_path).name

        # Create temp file
        if temp_dir:
            temp_path = temp_dir / filename
            temp_path.write_bytes(content)
        else:
            fd, temp_path_str = tempfile.mkstemp(suffix=Path(filename).suffix)
            os.close(fd)  # Close fd immediately — write_bytes opens its own handle
            temp_path = Path(temp_path_str)
            temp_path.write_bytes(content)

        return temp_path, True
