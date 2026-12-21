"""
Tests for document storage manager.

Tests storage operations with mocked backend.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from pathlib import Path
from datetime import datetime
from io import BytesIO

from app.business.documents.storage.manager import DocumentStorageManager
from app.platform.storage.protocol import IStorageBackend, StorageFile
from app.platform.exceptions import ProcessingError


class TestDocumentStorageManager:
    """Tests for DocumentStorageManager."""

    @pytest.fixture
    def mock_storage_backend(self):
        """Create mock storage backend."""
        backend = AsyncMock(spec=IStorageBackend)
        # Simulate cloud storage (no local path optimization)
        backend.supports_local_path = False
        return backend

    @pytest.fixture
    def storage_manager(self, mock_storage_backend):
        """Create storage manager with mock backend."""
        return DocumentStorageManager(
            storage_backend=mock_storage_backend,
            base_path="documents",
        )

    def test_init(self, mock_storage_backend):
        """Test storage manager initialization."""
        manager = DocumentStorageManager(
            storage_backend=mock_storage_backend,
            base_path="custom/path",
        )

        assert manager.storage == mock_storage_backend
        assert manager.base_path == "custom/path"

    def test_generate_storage_path(self, storage_manager):
        """Test storage path generation."""
        path = storage_manager._generate_storage_path(
            org_id="org-123",
            filename="test.pdf",
        )

        assert "documents" in path
        assert "org-123" in path
        assert "test.pdf" in path

    def test_generate_storage_path_with_document_id(self, storage_manager):
        """Test storage path generation with document ID."""
        path = storage_manager._generate_storage_path(
            org_id="org-123",
            filename="test.pdf",
            document_id="doc-456",
        )

        assert "doc-456" in path
        assert "test.pdf" in path

    def test_sanitize_filename_removes_path(self, storage_manager):
        """Test that path components are removed from filename."""
        filename = storage_manager._sanitize_filename("/path/to/file.txt")
        assert "/" not in filename
        assert filename == "file.txt"

    def test_sanitize_filename_removes_special_chars(self, storage_manager):
        """Test that special characters are replaced."""
        filename = storage_manager._sanitize_filename("file:name?.txt")
        assert ":" not in filename
        assert "?" not in filename

    def test_sanitize_filename_limits_length(self, storage_manager):
        """Test that filename length is limited."""
        long_name = "a" * 300 + ".txt"
        filename = storage_manager._sanitize_filename(long_name)

        assert len(filename) <= 255

    def test_sanitize_filename_preserves_extension(self, storage_manager):
        """Test that file extension is preserved during length limiting."""
        long_name = "a" * 300 + ".pdf"
        filename = storage_manager._sanitize_filename(long_name)

        assert filename.endswith(".pdf")

    @pytest.mark.asyncio
    async def test_save_file(self, storage_manager, mock_storage_backend):
        """Test saving a file."""
        mock_file = BytesIO(b"test content")
        storage_file = StorageFile(
            path="documents/test.pdf",
            size=12,
            content_type="application/pdf",
            metadata={},
            created_at=datetime.utcnow(),
        )
        mock_storage_backend.save = AsyncMock(return_value=storage_file)

        path, result = await storage_manager.save_file(
            file=mock_file,
            org_id="org-123",
            filename="test.pdf",
        )

        assert path is not None
        assert result.size == 12
        mock_storage_backend.save.assert_called_once()

    @pytest.mark.asyncio
    async def test_save_file_with_content_type(
        self, storage_manager, mock_storage_backend
    ):
        """Test saving a file with explicit content type."""
        mock_file = BytesIO(b"test content")
        storage_file = StorageFile(
            path="documents/test.pdf",
            size=12,
            content_type="application/pdf",
            metadata={},
            created_at=datetime.utcnow(),
        )
        mock_storage_backend.save = AsyncMock(return_value=storage_file)

        await storage_manager.save_file(
            file=mock_file,
            org_id="org-123",
            filename="test.pdf",
            content_type="application/pdf",
        )

        mock_storage_backend.save.assert_called_once()

    @pytest.mark.asyncio
    async def test_save_file_error(self, storage_manager, mock_storage_backend):
        """Test save file handles errors."""
        mock_file = BytesIO(b"test content")
        mock_storage_backend.save = AsyncMock(side_effect=Exception("Save failed"))

        with pytest.raises(ProcessingError) as exc_info:
            await storage_manager.save_file(
                file=mock_file,
                org_id="org-123",
                filename="test.pdf",
            )

        assert "Failed to save" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_save_bytes(self, storage_manager, mock_storage_backend):
        """Test saving bytes directly."""
        content = b"test content"
        storage_file = StorageFile(
            path="documents/test.txt",
            size=len(content),
            content_type="text/plain",
            metadata={},
            created_at=datetime.utcnow(),
        )
        mock_storage_backend.save_bytes = AsyncMock(return_value=storage_file)

        path, result = await storage_manager.save_bytes(
            content=content,
            org_id="org-123",
            filename="test.txt",
        )

        assert path is not None
        assert result.size == len(content)

    @pytest.mark.asyncio
    async def test_save_bytes_error(self, storage_manager, mock_storage_backend):
        """Test save bytes handles errors."""
        mock_storage_backend.save_bytes = AsyncMock(
            side_effect=Exception("Save failed")
        )

        with pytest.raises(ProcessingError):
            await storage_manager.save_bytes(
                content=b"test",
                org_id="org-123",
                filename="test.txt",
            )

    @pytest.mark.asyncio
    async def test_read_file(self, storage_manager, mock_storage_backend):
        """Test reading a file."""
        content = b"file content"
        mock_storage_backend.read = AsyncMock(return_value=content)

        result = await storage_manager.read_file("documents/test.txt")

        assert result == content
        mock_storage_backend.read.assert_called_once_with("documents/test.txt")

    @pytest.mark.asyncio
    async def test_read_file_error(self, storage_manager, mock_storage_backend):
        """Test read file handles errors."""
        mock_storage_backend.read = AsyncMock(side_effect=Exception("Read failed"))

        with pytest.raises(ProcessingError):
            await storage_manager.read_file("documents/test.txt")

    @pytest.mark.asyncio
    async def test_read_file_stream(self, storage_manager, mock_storage_backend):
        """Test reading a file as stream."""
        mock_stream = BytesIO(b"content")
        mock_storage_backend.read_stream = AsyncMock(return_value=mock_stream)

        result = await storage_manager.read_file_stream("documents/test.txt")

        assert result == mock_stream

    @pytest.mark.asyncio
    async def test_read_file_stream_error(self, storage_manager, mock_storage_backend):
        """Test read stream handles errors."""
        mock_storage_backend.read_stream = AsyncMock(
            side_effect=Exception("Read failed")
        )

        with pytest.raises(ProcessingError):
            await storage_manager.read_file_stream("documents/test.txt")

    @pytest.mark.asyncio
    async def test_delete_file(self, storage_manager, mock_storage_backend):
        """Test deleting a file."""
        mock_storage_backend.delete = AsyncMock(return_value=True)

        result = await storage_manager.delete_file("documents/test.txt")

        assert result is True
        mock_storage_backend.delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_file_error(self, storage_manager, mock_storage_backend):
        """Test delete file handles errors."""
        mock_storage_backend.delete = AsyncMock(side_effect=Exception("Delete failed"))

        with pytest.raises(ProcessingError):
            await storage_manager.delete_file("documents/test.txt")

    @pytest.mark.asyncio
    async def test_file_exists(self, storage_manager, mock_storage_backend):
        """Test checking if file exists."""
        mock_storage_backend.exists = AsyncMock(return_value=True)

        result = await storage_manager.file_exists("documents/test.txt")

        assert result is True

    @pytest.mark.asyncio
    async def test_file_exists_handles_error(
        self, storage_manager, mock_storage_backend
    ):
        """Test file_exists handles errors gracefully."""
        mock_storage_backend.exists = AsyncMock(side_effect=Exception("Error"))

        result = await storage_manager.file_exists("documents/test.txt")

        assert result is False

    @pytest.mark.asyncio
    async def test_get_file_info(self, storage_manager, mock_storage_backend):
        """Test getting file info."""
        storage_file = StorageFile(
            path="documents/test.txt",
            size=100,
            content_type="text/plain",
            metadata={},
            created_at=datetime.utcnow(),
        )
        mock_storage_backend.get_info = AsyncMock(return_value=storage_file)

        result = await storage_manager.get_file_info("documents/test.txt")

        assert result.size == 100

    @pytest.mark.asyncio
    async def test_get_file_info_not_found(
        self, storage_manager, mock_storage_backend
    ):
        """Test getting info for nonexistent file."""
        mock_storage_backend.get_info = AsyncMock(side_effect=Exception("Not found"))

        result = await storage_manager.get_file_info("documents/nonexistent.txt")

        assert result is None

    @pytest.mark.asyncio
    async def test_get_download_url(self, storage_manager, mock_storage_backend):
        """Test getting download URL."""
        mock_storage_backend.get_url = AsyncMock(
            return_value="https://example.com/download"
        )

        result = await storage_manager.get_download_url("documents/test.txt")

        assert result == "https://example.com/download"

    @pytest.mark.asyncio
    async def test_get_download_url_with_expiry(
        self, storage_manager, mock_storage_backend
    ):
        """Test getting download URL with custom expiry."""
        mock_storage_backend.get_url = AsyncMock(
            return_value="https://example.com/download"
        )

        await storage_manager.get_download_url(
            "documents/test.txt", expires_in=7200
        )

        mock_storage_backend.get_url.assert_called_once_with(
            "documents/test.txt", 7200
        )

    @pytest.mark.asyncio
    async def test_get_download_url_error(
        self, storage_manager, mock_storage_backend
    ):
        """Test get_download_url handles errors."""
        mock_storage_backend.get_url = AsyncMock(side_effect=Exception("Error"))

        with pytest.raises(ProcessingError):
            await storage_manager.get_download_url("documents/test.txt")

    @pytest.mark.asyncio
    async def test_copy_file(self, storage_manager, mock_storage_backend):
        """Test copying a file."""
        storage_file = StorageFile(
            path="documents/copy.txt",
            size=100,
            content_type="text/plain",
            metadata={},
            created_at=datetime.utcnow(),
        )
        mock_storage_backend.copy = AsyncMock(return_value=storage_file)

        path, result = await storage_manager.copy_file(
            source_path="documents/source.txt",
            dest_org_id="org-456",
            dest_filename="copy.txt",
        )

        assert path is not None
        assert result.size == 100

    @pytest.mark.asyncio
    async def test_copy_file_error(self, storage_manager, mock_storage_backend):
        """Test copy file handles errors."""
        mock_storage_backend.copy = AsyncMock(side_effect=Exception("Copy failed"))

        with pytest.raises(ProcessingError):
            await storage_manager.copy_file(
                source_path="documents/source.txt",
                dest_org_id="org-456",
                dest_filename="copy.txt",
            )

    def test_compute_file_hash(self):
        """Test computing file hash."""
        content = b"test content"
        hash1 = DocumentStorageManager.compute_file_hash(content)

        assert len(hash1) == 64  # SHA256 produces 64 hex characters

        # Same content should produce same hash
        hash2 = DocumentStorageManager.compute_file_hash(content)
        assert hash1 == hash2

        # Different content should produce different hash
        hash3 = DocumentStorageManager.compute_file_hash(b"different")
        assert hash1 != hash3

    @pytest.mark.asyncio
    async def test_get_temp_path(self, storage_manager, mock_storage_backend, tmp_path):
        """Test getting temporary file path."""
        content = b"temp content"
        mock_storage_backend.read = AsyncMock(return_value=content)

        temp_file, is_temp = await storage_manager.get_temp_path(
            storage_path="documents/test.txt",
            temp_dir=tmp_path,
        )

        assert temp_file.exists()
        assert temp_file.read_bytes() == content
        assert is_temp is True

    @pytest.mark.asyncio
    async def test_get_temp_path_without_dir(
        self, storage_manager, mock_storage_backend
    ):
        """Test getting temporary file path without specifying directory."""
        content = b"temp content"
        mock_storage_backend.read = AsyncMock(return_value=content)

        temp_file, is_temp = await storage_manager.get_temp_path(
            storage_path="documents/test.txt"
        )

        try:
            assert temp_file.exists()
            assert temp_file.read_bytes() == content
            assert is_temp is True
        finally:
            # Cleanup
            if temp_file.exists():
                temp_file.unlink()


class TestStorageManagerMetadata:
    """Tests for metadata handling."""

    @pytest.fixture
    def mock_storage_backend(self):
        """Create mock storage backend."""
        return AsyncMock(spec=IStorageBackend)

    @pytest.fixture
    def storage_manager(self, mock_storage_backend):
        """Create storage manager."""
        return DocumentStorageManager(mock_storage_backend)

    @pytest.mark.asyncio
    async def test_save_file_includes_metadata(
        self, storage_manager, mock_storage_backend
    ):
        """Test that save includes org_id and upload time in metadata."""
        mock_file = BytesIO(b"test")
        storage_file = StorageFile(
            path="test.txt",
            size=4,
            content_type="text/plain",
            metadata={},
            created_at=datetime.utcnow(),
        )
        mock_storage_backend.save = AsyncMock(return_value=storage_file)

        await storage_manager.save_file(
            file=mock_file,
            org_id="org-123",
            filename="test.txt",
        )

        # Check metadata was passed
        call_kwargs = mock_storage_backend.save.call_args.kwargs
        metadata = call_kwargs.get("metadata", {})
        assert metadata["org_id"] == "org-123"
        assert "upload_time" in metadata

    @pytest.mark.asyncio
    async def test_save_file_merges_custom_metadata(
        self, storage_manager, mock_storage_backend
    ):
        """Test that custom metadata is merged with default."""
        mock_file = BytesIO(b"test")
        storage_file = StorageFile(
            path="test.txt",
            size=4,
            content_type="text/plain",
            metadata={},
            created_at=datetime.utcnow(),
        )
        mock_storage_backend.save = AsyncMock(return_value=storage_file)

        await storage_manager.save_file(
            file=mock_file,
            org_id="org-123",
            filename="test.txt",
            metadata={"custom_key": "custom_value"},
        )

        call_kwargs = mock_storage_backend.save.call_args.kwargs
        metadata = call_kwargs.get("metadata", {})
        assert metadata["custom_key"] == "custom_value"
        assert metadata["org_id"] == "org-123"


class TestSanitizeFilename:
    """Tests for _sanitize_filename with Unicode and special characters."""

    @pytest.fixture
    def storage_manager(self):
        backend = AsyncMock(spec=IStorageBackend)
        return DocumentStorageManager(storage_backend=backend)

    def test_en_dash(self, storage_manager):
        result = storage_manager._sanitize_filename("Japan\u2013Peru.pdf")
        assert result == "JapanPeru.pdf"

    def test_em_dash(self, storage_manager):
        result = storage_manager._sanitize_filename("report\u2014draft.pdf")
        assert result == "reportdraft.pdf"

    def test_at_hash_dollar(self, storage_manager):
        result = storage_manager._sanitize_filename("file@2024#v1$.pdf")
        assert result == "file_2024_v1_.pdf"

    def test_spaces(self, storage_manager):
        result = storage_manager._sanitize_filename("my file name.pdf")
        assert result == "my_file_name.pdf"

    def test_accented_chars(self, storage_manager):
        result = storage_manager._sanitize_filename("r\u00e9sum\u00e9.pdf")
        assert result == "resume.pdf"

    def test_path_traversal(self, storage_manager):
        result = storage_manager._sanitize_filename("../../etc/passwd")
        assert result == "passwd"

    def test_all_unicode_with_extension(self, storage_manager):
        """All-Unicode name with extension: name stripped, extension survives."""
        result = storage_manager._sanitize_filename("\u2013\u2013\u2013.pdf")
        assert result == "pdf"

    def test_all_unicode_no_extension(self, storage_manager):
        """Fully non-ASCII filename with no extension falls back to 'untitled'."""
        result = storage_manager._sanitize_filename("\u2013\u2013\u2013")
        assert result == "untitled"

    def test_normal_ascii_unchanged(self, storage_manager):
        result = storage_manager._sanitize_filename("normal_file.pdf")
        assert result == "normal_file.pdf"

    def test_smart_quotes(self, storage_manager):
        result = storage_manager._sanitize_filename("\u201cfile\u201d.pdf")
        assert result == "file.pdf"

    def test_multiple_underscores_collapsed(self, storage_manager):
        result = storage_manager._sanitize_filename("a   b___c.pdf")
        assert result == "a_b_c.pdf"

    def test_length_limit(self, storage_manager):
        long_name = "a" * 300 + ".pdf"
        result = storage_manager._sanitize_filename(long_name)
        assert len(result) <= 255
        assert result.endswith(".pdf")

    def test_hyphen_preserved(self, storage_manager):
        result = storage_manager._sanitize_filename("my-file-name.pdf")
        assert result == "my-file-name.pdf"

    def test_dots_in_middle_preserved(self, storage_manager):
        result = storage_manager._sanitize_filename("v1.2.3.tar.gz")
        assert result == "v1.2.3.tar.gz"
