"""
Reliability regression tests for snapshot storage.

R9: LocalSnapshotStorage must not use blocking I/O in async methods.
    All file operations must be wrapped in asyncio.to_thread().
"""

import inspect
import pytest


class TestLocalStorageAsyncIORegression:
    """R9 regression: LocalSnapshotStorage must not block the event loop."""

    def test_store_wraps_open_in_to_thread(self):
        """store() must not call open() outside asyncio.to_thread()."""
        from app.features.timeline.snapshot.storage import LocalSnapshotStorage
        source = inspect.getsource(LocalSnapshotStorage.store)
        # open() should only appear inside an inner function called via to_thread
        assert "to_thread" in source, \
            "store() must wrap file I/O in asyncio.to_thread()"
        # If open() is used, it must be inside a nested def (not at method scope)
        lines = source.split("\n")
        for i, line in enumerate(lines):
            stripped = line.lstrip()
            if stripped.startswith("with open("):
                # Verify this is inside a nested function, not at method level
                indent = len(line) - len(stripped)
                assert indent >= 12, \
                    f"open() at line {i} appears at method scope — must be inside inner function"

    def test_retrieve_wraps_open_in_to_thread(self):
        """retrieve() must not call open() outside asyncio.to_thread()."""
        from app.features.timeline.snapshot.storage import LocalSnapshotStorage
        source = inspect.getsource(LocalSnapshotStorage.retrieve)
        assert "to_thread" in source, \
            "retrieve() must wrap file I/O in asyncio.to_thread()"

    def test_delete_wraps_remove_in_to_thread(self):
        """delete() must not call os.remove() outside asyncio.to_thread()."""
        from app.features.timeline.snapshot.storage import LocalSnapshotStorage
        source = inspect.getsource(LocalSnapshotStorage.delete)
        assert "to_thread" in source, \
            "delete() must wrap os.remove() in asyncio.to_thread()"

    def test_store_uses_to_thread(self):
        """store() must use asyncio.to_thread for file I/O."""
        from app.features.timeline.snapshot.storage import LocalSnapshotStorage
        source = inspect.getsource(LocalSnapshotStorage.store)
        assert "to_thread" in source, \
            "store() must use asyncio.to_thread() for non-blocking I/O"

    def test_retrieve_uses_to_thread(self):
        """retrieve() must use asyncio.to_thread for file I/O."""
        from app.features.timeline.snapshot.storage import LocalSnapshotStorage
        source = inspect.getsource(LocalSnapshotStorage.retrieve)
        assert "to_thread" in source, \
            "retrieve() must use asyncio.to_thread() for non-blocking I/O"

    @pytest.mark.asyncio
    async def test_store_and_retrieve_roundtrip(self):
        """Functional test: store → retrieve returns same content."""
        import tempfile
        from app.features.timeline.snapshot.storage import LocalSnapshotStorage

        with tempfile.TemporaryDirectory() as tmpdir:
            storage = LocalSnapshotStorage(base_path=tmpdir)
            path = await storage.store("test-1", "hello world", {"key": "val"})
            content = await storage.retrieve(path)
            assert content == "hello world"

    @pytest.mark.asyncio
    async def test_delete_removes_file(self):
        """Functional test: delete removes stored file."""
        import tempfile
        from app.features.timeline.snapshot.storage import LocalSnapshotStorage

        with tempfile.TemporaryDirectory() as tmpdir:
            storage = LocalSnapshotStorage(base_path=tmpdir)
            path = await storage.store("test-2", "to delete", {})
            assert await storage.delete(path) is True
            assert await storage.retrieve(path) is None
