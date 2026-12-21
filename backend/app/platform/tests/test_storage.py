"""
Tests for storage module.
"""

import pytest
import tempfile


class TestStorageFile:
    """Tests for StorageFile class."""

    def test_file_creation(self):
        """Test creating a storage file."""
        from app.platform.storage.protocol import StorageFile

        file = StorageFile(
            path="/uploads/test.pdf",
            size=1024,
            content_type="application/pdf",
        )

        assert file.path == "/uploads/test.pdf"
        assert file.content_type == "application/pdf"
        assert file.size == 1024

    def test_file_with_metadata(self):
        """Test file with metadata."""
        from app.platform.storage.protocol import StorageFile

        file = StorageFile(
            path="/uploads/test.pdf",
            size=1024,
            metadata={"uploaded_by": "user123"},
        )

        assert file.metadata["uploaded_by"] == "user123"


class TestLocalStorage:
    """Tests for LocalStorage."""

    @pytest.fixture
    def storage(self):
        """Create a local storage instance with temp directory."""
        from app.platform.storage.local import LocalStorage

        with tempfile.TemporaryDirectory() as tmpdir:
            yield LocalStorage(base_path=tmpdir)

    @pytest.mark.asyncio
    async def test_save_bytes(self, storage):
        """Test saving bytes."""
        content = b"Hello, World!"

        result = await storage.save_bytes(
            path="test.txt",
            content=content,
            content_type="text/plain",
        )

        assert result.path == "test.txt"
        assert result.size == len(content)

    @pytest.mark.asyncio
    async def test_save_and_read(self, storage):
        """Test saving and reading a file."""
        original_content = b"Test content for reading"

        saved = await storage.save_bytes(
            path="read_test.txt",
            content=original_content,
        )

        read_content = await storage.read(saved.path)

        assert read_content == original_content

    @pytest.mark.asyncio
    async def test_exists(self, storage):
        """Test checking file existence."""
        content = b"Existence test"

        saved = await storage.save_bytes(
            path="exists_test.txt",
            content=content,
        )

        assert await storage.exists(saved.path) is True
        assert await storage.exists("nonexistent/file.txt") is False

    @pytest.mark.asyncio
    async def test_delete(self, storage):
        """Test deleting a file."""
        content = b"Delete test"

        saved = await storage.save_bytes(
            path="delete_test.txt",
            content=content,
        )

        # Verify file exists
        assert await storage.exists(saved.path) is True

        # Delete file
        deleted = await storage.delete(saved.path)
        assert deleted is True

        # Verify file no longer exists
        assert await storage.exists(saved.path) is False

    @pytest.mark.asyncio
    async def test_delete_nonexistent(self, storage):
        """Test deleting a nonexistent file."""
        deleted = await storage.delete("nonexistent/file.txt")
        assert deleted is False

    @pytest.mark.asyncio
    async def test_get_url(self, storage):
        """Test getting file URL."""
        content = b"URL test"

        saved = await storage.save_bytes(
            path="url_test.txt",
            content=content,
        )

        url = await storage.get_url(saved.path)

        # For local storage, URL should be a file:// URL
        assert "file://" in url

    @pytest.mark.asyncio
    async def test_list_files(self, storage):
        """Test listing files."""
        # Save some files
        await storage.save_bytes(path="list_test_1.txt", content=b"File 1")
        await storage.save_bytes(path="list_test_2.txt", content=b"File 2")

        files = await storage.list()

        assert len(files) >= 2
        paths = [f.path for f in files]
        assert "list_test_1.txt" in paths
        assert "list_test_2.txt" in paths

    @pytest.mark.asyncio
    async def test_save_with_directory(self, storage):
        """Test saving file in subdirectory."""
        content = b"Subdirectory test"

        result = await storage.save_bytes(
            path="subdir/nested/test.txt",
            content=content,
        )

        assert "subdir" in result.path
        assert await storage.exists(result.path) is True

    @pytest.mark.asyncio
    async def test_get_info(self, storage):
        """Test getting file info."""
        content = b"Info test"

        saved = await storage.save_bytes(
            path="info_test.txt",
            content=content,
        )

        info = await storage.get_info(saved.path)

        assert info is not None
        assert info.path == saved.path
        assert info.size == len(content)

    @pytest.mark.asyncio
    async def test_get_info_nonexistent(self, storage):
        """Test getting info for nonexistent file."""
        info = await storage.get_info("nonexistent.txt")
        assert info is None

    @pytest.mark.asyncio
    async def test_copy(self, storage):
        """Test copying a file."""
        content = b"Copy test"

        await storage.save_bytes(path="source.txt", content=content)

        copied = await storage.copy("source.txt", "dest.txt")

        assert copied.path == "dest.txt"
        assert await storage.exists("source.txt") is True
        assert await storage.exists("dest.txt") is True

    @pytest.mark.asyncio
    async def test_move(self, storage):
        """Test moving a file."""
        content = b"Move test"

        await storage.save_bytes(path="to_move.txt", content=content)

        moved = await storage.move("to_move.txt", "moved.txt")

        assert moved.path == "moved.txt"
        assert await storage.exists("to_move.txt") is False
        assert await storage.exists("moved.txt") is True

    @pytest.mark.asyncio
    async def test_read_stream(self, storage):
        """Test reading as stream."""
        content = b"Stream test"

        await storage.save_bytes(path="stream.txt", content=content)

        stream = await storage.read_stream("stream.txt")
        read_content = stream.read()

        assert read_content == content

    @pytest.mark.asyncio
    async def test_path_traversal_protection(self, storage):
        """Test that path traversal is blocked."""
        with pytest.raises(ValueError):
            await storage.save_bytes(path="../../../etc/passwd", content=b"hack")


class TestStorageFactory:
    """Tests for storage factory."""

    def test_get_local_storage(self):
        """Test getting local storage."""
        from app.platform.storage.factory import get_storage_backend
        from app.platform.storage.local import LocalStorage

        storage = get_storage_backend(backend="local")

        assert isinstance(storage, LocalStorage)

    def test_get_s3_storage(self):
        """Test getting S3 storage."""
        from app.platform.storage.factory import get_storage_backend
        from app.platform.storage.s3 import S3Storage

        storage = get_storage_backend(backend="s3")

        assert isinstance(storage, S3Storage)

    def test_invalid_backend(self):
        """Test getting invalid backend."""
        from app.platform.storage.factory import get_storage_backend

        with pytest.raises(ValueError, match="Unknown storage backend"):
            get_storage_backend(backend="invalid")
